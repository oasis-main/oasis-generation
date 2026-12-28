"""Organization spend pools with a monthly cap (OX_AI_PROD_BETA_PLAN phase 3 step 6).

The gateway adds the provider cost of every metered call to one NAMED pool:

  free     /v1/chat/stream, capability token with tier "free"
  paid     /v1/chat/stream, any other tier (a paid user is limited by the per-user
           cap in auth, `spend_cap_reached`, not by the free pool; the paid pool cap
           is a second limit above the per-user caps)
  service  /v1/chat/completions, service token (agent clients, internal callers)

Each pool has its own cap. When a pool is at its cap, the route answers HTTP 429
`org_spend_cap_reached` with `Retry-After` = the seconds to the next 00:00 UTC (daily
cap) or to the first day of the next month, 00:00 UTC (monthly cap).
When a call takes a pool over its cap, the gateway logs one error line that holds
the code "<pool>_pool_cap_reached" (for example "paid_pool_cap_reached"), for an alarm.

Caps (Settings, USD; 0 = no cap):
  ORG_SPEND_CAP_MONTHLY_USD  monthly cap of the "free" pool. Default 100.
  ORG_SPEND_CAP_DAILY_USD    optional daily cap of the "free" pool. Default 0 (off).
  ORG_SPEND_CAP_PAID_MONTHLY_USD  monthly cap of the "paid" pool. Default 2500.
  ORG_SPEND_POOL_CAPS        caps of other pools: "name:monthly[:daily],...", for
                             example "service:0,paid:500:50". A pool that is not named
                             has no cap. An entry for "free" or "paid" replaces the values above.
  ORG_SPEND_STATE_FILE       optional JSON file; keeps the day and month totals of each
                             pool over a restart.

Limits (stated, not hidden):
  - The check runs before the call; the cost is added after the call. One call that
    starts under the cap can end above it (at most one call per running stream).
  - Each gateway task counts its own pools. With N tasks the real limit is up to N x cap.
    The beta runs ONE gateway task. Before a second task runs, the counters must move to
    a shared store (for example a DynamoDB item per pool and month, with an atomic add).
  - The cost is the PROVIDER cost (what AWS bills us), not the price to the user.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping

logger = logging.getLogger("oasis_generation.org_spend")

TOKEN_TYPES = ("input", "output", "cache_write", "cache_read")


def _row(i: float, o: float, cw: float, cr: float) -> dict[str, float]:
    return {"input": i, "output": o, "cache_write": cw, "cache_read": cr}


# Provider cost in USD per 1M tokens, by public model id. Copied from oasis-cloud
# src/auth/utils/price_table.py INFERENCE_PROVIDER_COST_PER_1M, PRICE_TABLE_VERSION
# 2026-12-04.1 (Bedrock us. profiles = Anthropic list + 10%). A model that is not in
# this table is counted at the highest known cost of each token type, so the pool
# never counts a call lower than the most expensive model we know.
PROVIDER_COST_SOURCE = "oasis-cloud price_table 2026-12-04.1"
PROVIDER_COST_PER_1M: dict[str, dict[str, float]] = {
    "claude-opus-5-5": _row(4.40, 22.00, 5.50, 0.22),
    "claude-opus-5": _row(5.50, 27.50, 6.875, 0.55),
    "claude-opus-4-8": _row(5.50, 27.50, 6.875, 0.55),
    "claude-opus-4-7": _row(5.50, 27.50, 6.875, 0.55),
    "claude-opus-4-6": _row(5.50, 27.50, 6.875, 0.55),
    "claude-sonnet-5-5": _row(2.20, 11.00, 2.75, 0.11),
    "claude-sonnet-5-6": _row(2.20, 11.00, 2.75, 0.11),  # Bedrock offer 2026-12-22, same as 5.5
    "claude-sonnet-5": _row(2.20, 11.00, 2.75, 0.22),
    "claude-sonnet-4-6": _row(3.30, 16.50, 4.125, 0.33),
    "claude-sonnet-4-5": _row(3.30, 16.50, 4.125, 0.33),
    "claude-haiku-5-5": _row(0.11, 0.55, 0.1375, 0.0055),
    "claude-haiku-4-5": _row(1.10, 5.50, 1.375, 0.11),
}
# Gemini on Vertex AI, global endpoint, standard (pay-as-you-go) list price, read
# 2026-12-10 from https://cloud.google.com/model-garden/pricing ("Gemini platform
# pricing"). NOT yet in the oasis-cloud price_table: add the same rows there.
#   - gemini-3.8-flash: the list price. Until 2026-12-31 Google gives 50% back as
#     a credit (0.75 / 3.75); the pool counts the price before the credit.
#   - cache_write: Vertex implicit caching has no write charge today and the
#     gateway reports 0 write tokens. Gemini 4 Hydrogen and Neon get a write
#     price (1.25 x input) on 2027-01-12; that value is used now.
#   - No long-context tier: the price above 200K input tokens is the same.
VERTEX_COST_SOURCE = "cloud.google.com/model-garden/pricing 2026-12-10"
PROVIDER_COST_PER_1M.update({
    "gemini-3.8-flash": _row(1.50, 7.50, 1.50, 0.15),
    "gemini-3.5-flash-lite": _row(0.30, 2.50, 0.30, 0.03),
    "gemini-4-hydrogen": _row(1.50, 7.50, 1.875, 0.075),
    # Read 2026-12-28: the same rates as Hydrogen (cache write from 2027-01-12).
    "gemini-helium": _row(1.50, 7.50, 1.875, 0.075),
    "gemini-4-neon": _row(3.00, 15.00, 3.75, 0.15),
    # Cache write: no price on the Google page (2026-12-10); 1.25 x input like
    # the other Gemini 4 rows. Implicit caching has no write charge.
    "gemini-4-carbon": _row(4.00, 20.00, 5.00, 0.20),
    # Gemma 4 26B hosted by Google (gemma-4-26b-a4b-it-maas): implicit cache
    # read at 10% of input, no write charge.
    "gemma-4-26b-vertex": _row(0.15, 0.60, 0.15, 0.015),
})
# Bedrock models added 2026-12-18, us-east-1, standard tier. NOT yet in the
# oasis-cloud price_table: add the same rows there.
#   - Claude Fable 5.2 and GPT-6.x: the Bedrock Marketplace offer rate card (us.
#     in-region rates; cache write = the 5-minute rate for Fable, the 30-minute
#     rate for GPT-6.x). GPT-6.x offers also have long-context rates; their
#     threshold is not on the rate card, so only the standard rate is used.
#   - The others: AWS Price List API. A model with no cache price takes its
#     input rate for cache_write and cache_read (the gateway sends no cache
#     points to these models, so both counts are 0 in practice).
#   - kimi-k3.1: the Price List has no Kimi K3.1 entry (only Kimi K3, 3.30 /
#     16.50). Its row is the AWS pricing page, "Kimi K3.1 Pro - Highspeed", US
#     cross-Region profile, read 2026-12-28. The page gives no cache price.
#   - The Qwen3 rows added 2026-12-28 (qwen3-32b, qwen3-coder-30b, qwen3-235b,
#     qwen3-coder-480b): AWS Price List API, standard tier, 2026-12-28
#     (us-east-1; us-east-2 for the two models that are only there).
BEDROCK_COST_SOURCE = "Bedrock offers + AWS Price List API, us-east-1, 2026-12-18"
PROVIDER_COST_PER_1M.update({
    "claude-fable-5-2": _row(8.80, 44.00, 11.00, 0.22),
    "gpt-6.3-astra": _row(8.80, 44.00, 11.00, 0.44),
    "gpt-6.2-sol": _row(2.20, 11.00, 2.75, 0.11),
    "gpt-6.1-terra": _row(1.10, 5.50, 1.375, 0.055),
    "gpt-6-luna": _row(0.11, 0.55, 0.1375, 0.011),
    # GPT models that were in the catalogue before 2026-12-18 but had no row.
    # Without a row, gpt-6-astra (11 / 55) was counted at the fallback, which is
    # lower than its own cost. The GPT-5.6 offers list two cache-read rates
    # ("cached_input" and "cache_read"); the higher one is used.
    "gpt-6-astra": _row(11.00, 55.00, 13.75, 1.10),
    "gpt-6.1-sol": _row(2.20, 11.00, 2.75, 0.11),
    "gpt-5.6-sol": _row(5.50, 33.00, 6.875, 0.55),
    "gpt-5.6-luna": _row(0.22, 1.32, 0.275, 0.11),
    "gpt-5.6-terra": _row(2.20, 13.20, 2.75, 0.275),
    "grok-4.7": _row(2.20, 6.60, 2.20, 0.55),
    "nova-2-lite": _row(0.33, 2.75, 0.33, 0.0825),
    "glm-5": _row(1.00, 3.20, 1.00, 1.00),
    "deepseek-v3.2": _row(0.62, 1.85, 0.62, 0.62),
    "minimax-m2.5": _row(0.30, 1.20, 0.30, 0.30),
    "mistral-large-3": _row(0.50, 1.50, 0.50, 0.50),
    "devstral-2": _row(0.40, 2.00, 0.40, 0.40),
    "qwen3-next-80b": _row(0.14, 1.20, 0.14, 0.14),
    "qwen3-coder-next": _row(0.50, 1.20, 0.50, 0.50),
    "qwen3-vl-235b": _row(0.53, 2.66, 0.53, 0.53),
    "qwen3-32b": _row(0.15, 0.60, 0.15, 0.15),
    "qwen3-coder-30b": _row(0.15, 0.60, 0.15, 0.15),
    "qwen3-235b": _row(0.22, 0.88, 0.22, 0.22),
    "qwen3-coder-480b": _row(0.45, 1.80, 0.45, 0.45),
    "kimi-k3.1": _row(4.40, 22.00, 4.40, 4.40),
    "nemotron-super-3": _row(0.15, 0.65, 0.15, 0.15),
    "gemma-3-27b": _row(0.23, 0.38, 0.23, 0.23),
    "gpt-oss-120b": _row(0.15, 0.60, 0.15, 0.15),
})
# Haiku 5.5 costs more above a prompt size (price_table LONG_CONTEXT).
LONG_CONTEXT: dict[str, tuple[int, dict[str, float]]] = {
    "claude-haiku-5-5": (100_000, _row(0.55, 2.75, 0.6875, 0.0275)),
}


def fallback_cost_per_1m() -> dict[str, float]:
    known = list(PROVIDER_COST_PER_1M.values()) + [c for _, c in LONG_CONTEXT.values()]
    return {t: max(c[t] for c in known) for t in TOKEN_TYPES}


def call_cost_usd(model: str, tokens_in: int, tokens_out: int,
                  cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    """Provider cost of one call. tokens_in = uncached input (split_usage)."""
    cost = PROVIDER_COST_PER_1M.get(model) or fallback_cost_per_1m()
    lc = LONG_CONTEXT.get(model)
    if lc and tokens_in + cache_read_tokens + cache_write_tokens > lc[0]:
        cost = lc[1]
    total = (tokens_in * cost["input"] + tokens_out * cost["output"]
             + cache_write_tokens * cost["cache_write"] + cache_read_tokens * cost["cache_read"])
    return total / 1_000_000


def _day(now: float) -> _dt.date:
    return _dt.datetime.fromtimestamp(now, _dt.timezone.utc).date()


def seconds_to_next_utc_day(now: float) -> int:
    d = _dt.datetime.fromtimestamp(now, _dt.timezone.utc)
    nxt = (d + _dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, math.ceil(nxt.timestamp() - now))


def _days_in_month(day: _dt.date) -> int:
    nxt = (day.replace(day=1) + _dt.timedelta(days=32)).replace(day=1)
    return (nxt - day.replace(day=1)).days


FREE_POOL = "free"
PAID_POOL = "paid"
SERVICE_POOL = "service"
_POOL_NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789_-")


def _month(d: _dt.date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def seconds_to_next_utc_month(now: float) -> int:
    d = _dt.datetime.fromtimestamp(now, _dt.timezone.utc)
    nxt = (d.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
           + _dt.timedelta(days=32)).replace(day=1)
    return max(1, int(nxt.timestamp() - now))


def parse_pool_caps(spec: str) -> dict[str, tuple[float, float]]:
    """"name:monthly[:daily],..." -> {name: (monthly, daily)}. Bad entries are logged
    and skipped (a typo must not stop the gateway; the pool then has no cap)."""
    out: dict[str, tuple[float, float]] = {}
    for raw in (spec or "").split(","):
        item = raw.strip()
        if not item:
            continue
        parts = [x.strip() for x in item.split(":")]
        name = parts[0].lower()
        try:
            if not name or not set(name) <= _POOL_NAME_OK or len(parts) not in (2, 3):
                raise ValueError(item)
            monthly = float(parts[1] or 0)
            daily = float(parts[2] or 0) if len(parts) == 3 else 0.0
            if monthly < 0 or daily < 0 or math.isnan(monthly) or math.isnan(daily):
                raise ValueError(item)
        except ValueError:
            logger.error("ORG_SPEND_POOL_CAPS: entry ignored: %r", item)
            continue
        out[name] = (monthly, daily)
    return out


def pool_for_claims(claims: Mapping) -> str:
    """Pool of a capability-token call on /v1/chat/stream."""
    return FREE_POOL if claims.get("tier") == FREE_POOL else PAID_POOL


class OrgSpendPool:
    """One named pool: month-to-date and day totals, a monthly cap and a daily cap."""

    def __init__(self, name: str = FREE_POOL, monthly_usd: float = 0.0, daily_usd: float = 0.0,
                 clock: Callable[[], float] = time.time, on_change: Callable[[], None] | None = None):
        self.name = name
        self.monthly_usd = max(0.0, float(monthly_usd or 0.0))
        self.daily_usd = max(0.0, float(daily_usd or 0.0))
        self.clock = clock
        self._on_change = on_change
        self._lock = threading.Lock()
        today = _day(clock())
        self._day, self._month = today, _month(today)
        self._day_spent = self._month_spent = 0.0
        self._day_calls = self._month_calls = 0

    @property
    def enabled(self) -> bool:
        return self.daily_usd > 0 or self.monthly_usd > 0

    # ---- state ----
    def _roll(self, now: float) -> None:
        today = _day(now)
        if _month(today) != self._month:
            self._month, self._month_spent, self._month_calls = _month(today), 0.0, 0
        if today != self._day:
            self._day, self._day_spent, self._day_calls = today, 0.0, 0

    def to_state(self) -> dict:
        return {"day": self._day.isoformat(), "day_spent_usd": self._day_spent,
                "day_calls": self._day_calls, "month": self._month,
                "month_spent_usd": self._month_spent, "month_calls": self._month_calls}

    def load_state(self, d: Mapping) -> None:
        with self._lock:
            self._roll(self.clock())
            if d.get("month") == self._month:
                self._month_spent = float(d.get("month_spent_usd", 0.0))
                self._month_calls = int(d.get("month_calls", 0))
            if d.get("day") == self._day.isoformat():
                self._day_spent = float(d.get("day_spent_usd", 0.0))
                self._day_calls = int(d.get("day_calls", 0))

    # ---- API ----
    def limit_hit(self) -> str | None:
        """"monthly", "daily" or None. Monthly first: it lasts longer."""
        if not self.enabled:
            return None
        with self._lock:
            self._roll(self.clock())
            if self.monthly_usd > 0 and self._month_spent >= self.monthly_usd:
                return "monthly"
            if self.daily_usd > 0 and self._day_spent >= self.daily_usd:
                return "daily"
            return None

    def blocked(self) -> bool:
        return self.limit_hit() is not None

    def retry_after(self) -> int:
        now = self.clock()
        if self.limit_hit() == "monthly":
            return seconds_to_next_utc_month(now)
        return seconds_to_next_utc_day(now)

    def add(self, usd: float) -> None:
        """Add the cost of one finished call. Never raises."""
        try:
            usd = float(usd)
            if not usd > 0 or math.isinf(usd):
                return
            with self._lock:
                self._roll(self.clock())
                m_before, d_before = self._month_spent, self._day_spent
                self._month_spent += usd
                self._day_spent += usd
                self._month_calls += 1
                self._day_calls += 1
                for cap, before, after, window in (
                        (self.monthly_usd, m_before, self._month_spent, self._month),
                        (self.daily_usd, d_before, self._day_spent, self._day.isoformat())):
                    if cap > 0 and before < cap <= after:
                        # One distinct code per pool ("paid_pool_cap_reached", ...), so a
                        # CloudWatch metric filter can alarm on one pool.
                        logger.error("%s_pool_cap_reached: spend pool %r reached its cap: "
                                     "%.4f USD of %.2f USD for %s; "
                                     "calls in this pool answer 429 until the window ends",
                                     self.name, self.name, after, cap, window)
            if self._on_change:
                self._on_change()
        except Exception:  # noqa: BLE001
            logger.exception("spend pool add failed")

    def add_usage(self, model: str, usage: Mapping[str, int]) -> float:
        usd = call_cost_usd(model, usage.get("tokens_in", 0), usage.get("tokens_out", 0),
                            usage.get("cache_read_tokens", 0), usage.get("cache_write_tokens", 0))
        self.add(usd)
        return usd

    def health(self) -> dict:
        with self._lock:
            self._roll(self.clock())
            return {"enabled": self.enabled,
                    "month": self._month, "month_spent_usd": round(self._month_spent, 4),
                    "monthly_cap_usd": round(self.monthly_usd, 4), "month_calls": self._month_calls,
                    "day": self._day.isoformat(), "day_spent_usd": round(self._day_spent, 4),
                    "daily_cap_usd": round(self.daily_usd, 4), "day_calls": self._day_calls}


class SpendPools:
    """All named pools of this gateway task. A pool that has no cap still counts."""

    def __init__(self, caps: Mapping[str, tuple[float, float]] | None = None, state_file: str = "",
                 clock: Callable[[], float] = time.time):
        self.caps = dict(caps or {})
        self.state_file = state_file
        self.clock = clock
        self._lock = threading.Lock()
        self._pools: dict[str, OrgSpendPool] = {}
        self._saved: dict = {}
        if state_file and os.path.exists(state_file):
            try:
                with open(state_file, encoding="utf-8") as fh:
                    d = json.load(fh)
                self._saved = d.get("pools", {}) if isinstance(d, dict) else {}
            except Exception:  # noqa: BLE001 - a bad file must not stop the gateway
                logger.exception("spend pool state file unreadable: %s", state_file)
        for name in self.caps:
            self.pool(name)

    @classmethod
    def from_settings(cls, settings, clock: Callable[[], float] = time.time) -> SpendPools:
        caps = {FREE_POOL: (settings.org_spend_cap_monthly_usd, settings.org_spend_cap_daily_usd),
                PAID_POOL: (settings.org_spend_cap_paid_monthly_usd, 0.0)}
        caps.update(parse_pool_caps(settings.org_spend_pool_caps))
        return cls(caps, settings.org_spend_state_file, clock=clock)

    def pool(self, name: str) -> OrgSpendPool:
        with self._lock:
            p = self._pools.get(name)
            if p is None:
                monthly, daily = self.caps.get(name, (0.0, 0.0))
                p = OrgSpendPool(name, monthly, daily, clock=self.clock, on_change=self._save)
                if isinstance(self._saved.get(name), dict):
                    p.load_state(self._saved[name])
                self._pools[name] = p
            return p

    def _save(self) -> None:
        if not self.state_file:
            return
        try:
            with self._lock:
                data = {"pools": {n: p.to_state() for n, p in self._pools.items()}}
            tmp = self.state_file + ".tmp"
            os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, self.state_file)
        except Exception:  # noqa: BLE001
            logger.exception("spend pool state file not written: %s", self.state_file)

    def health(self) -> dict:
        with self._lock:
            names = sorted(self._pools)
        return {"cost_source": PROVIDER_COST_SOURCE, "scope": "this gateway task",
                "pools": {n: self.pool(n).health() for n in names}}


# The pools of this process. The capability runtime builds them (with its clock);
# the service-token route uses the same object, or builds one if no runtime exists.
_active: SpendPools | None = None


def set_active(pools: SpendPools | None) -> None:
    global _active
    _active = pools


def active(settings) -> SpendPools:
    global _active
    if _active is None:
        _active = SpendPools.from_settings(settings)
    return _active


def usage_from_openai(usage: Mapping | None) -> dict[str, int]:
    """OpenAI-style usage block (the service route) -> the four token counts.
    prompt_tokens includes cache reads and cache writes; they are split out here."""
    u = usage or {}

    def num(*keys) -> int:
        for k in keys:
            v = u.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return int(v)
        return 0

    prompt = num("prompt_tokens", "input_tokens")
    read = num("cache_read_input_tokens") or int(
        (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    write = num("cache_write_input_tokens", "cache_creation_input_tokens")
    return {"tokens_in": max(0, prompt - read - write), "tokens_out": num("completion_tokens", "output_tokens"),
            "cache_read_tokens": read, "cache_write_tokens": write}
