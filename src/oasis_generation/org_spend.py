"""Organization pool spend cap with a daily reset (ZMC_FREE_TIER_PLAN.md section 7 step 2).

One pool for the whole organization, not one per user. The gateway adds the provider
cost of every metered call on /v1/chat/stream to the pool for the current UTC day.
When the pool total reaches the cap, the route answers HTTP 429 `org_spend_cap_reached`
with `Retry-After` = the seconds to the next 00:00 UTC. The pool resets at 00:00 UTC.

Why: the per-user cap in auth (`spend_cap_reached`) needs the state snapshot and the
usage path from auth. With the MQTT broker off in prod (plan A), that path can lag or
stop. This pool is a local guard that does not depend on auth or the broker.

Cap (Settings):
  ORG_SPEND_CAP_DAILY_USD    the daily cap in USD. 0 = no daily value given.
  ORG_SPEND_CAP_MONTHLY_USD  if no daily value: daily cap = monthly / days in the
                             current month (ZMC section 2: B_day = B_month / days).
  Both 0 = the guard is off.
  ORG_SPEND_STATE_FILE       optional JSON file; keeps the day's total over a restart.

Limits (stated, not hidden):
  - The check runs before the call; the cost is added after the call. One call that
    starts under the cap can end above it (at most one call per running stream).
  - Each gateway task counts its own pool. With N tasks the real limit is up to N x cap.
    The beta runs one task.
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
    "claude-sonnet-5": _row(2.20, 11.00, 2.75, 0.22),
    "claude-sonnet-4-6": _row(3.30, 16.50, 4.125, 0.33),
    "claude-sonnet-4-5": _row(3.30, 16.50, 4.125, 0.33),
    "claude-haiku-5-5": _row(0.11, 0.55, 0.1375, 0.0055),
    "claude-haiku-4-5": _row(1.10, 5.50, 1.375, 0.11),
}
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


class OrgSpendPool:
    def __init__(self, daily_usd: float = 0.0, monthly_usd: float = 0.0, state_file: str = "",
                 clock: Callable[[], float] = time.time):
        self.daily_usd = max(0.0, float(daily_usd or 0.0))
        self.monthly_usd = max(0.0, float(monthly_usd or 0.0))
        self.state_file = state_file
        self.clock = clock
        self._lock = threading.Lock()
        self._day = _day(clock())
        self._spent = 0.0
        self._calls = 0
        self._load()

    # ---- cap ----
    @property
    def enabled(self) -> bool:
        return self.daily_usd > 0 or self.monthly_usd > 0

    def cap_usd(self, now: float | None = None) -> float:
        if self.daily_usd > 0:
            return self.daily_usd
        if self.monthly_usd > 0:
            return self.monthly_usd / _days_in_month(_day(self.clock() if now is None else now))
        return 0.0

    # ---- state ----
    def _roll(self, now: float) -> None:
        today = _day(now)
        if today != self._day:
            self._day, self._spent, self._calls = today, 0.0, 0

    def _load(self) -> None:
        if not self.state_file or not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("day") == self._day.isoformat():
                self._spent = float(d.get("spent_usd", 0.0))
                self._calls = int(d.get("calls", 0))
        except Exception:  # noqa: BLE001 - a bad file must not stop the gateway
            logger.exception("org spend state file unreadable: %s", self.state_file)

    def _save(self) -> None:
        if not self.state_file:
            return
        try:
            tmp = self.state_file + ".tmp"
            os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"day": self._day.isoformat(), "spent_usd": self._spent,
                           "calls": self._calls}, fh)
            os.replace(tmp, self.state_file)
        except Exception:  # noqa: BLE001
            logger.exception("org spend state file not written: %s", self.state_file)

    # ---- API ----
    def blocked(self) -> bool:
        """True when the pool for today is at or above the cap."""
        if not self.enabled:
            return False
        with self._lock:
            now = self.clock()
            self._roll(now)
            return self._spent >= self.cap_usd(now)

    def retry_after(self) -> int:
        return seconds_to_next_utc_day(self.clock())

    def add(self, usd: float) -> None:
        """Add the cost of one finished call. Never raises."""
        try:
            usd = float(usd)
            if usd <= 0:
                return
            with self._lock:
                now = self.clock()
                self._roll(now)
                before = self._spent
                self._spent += usd
                self._calls += 1
                cap = self.cap_usd(now)
                if self.enabled and before < cap <= self._spent:
                    logger.error("organization spend cap reached: %.4f USD of %.2f USD for %s; "
                                 "/v1/chat/stream answers 429 until 00:00 UTC",
                                 self._spent, cap, self._day.isoformat())
                self._save()
        except Exception:  # noqa: BLE001
            logger.exception("org spend add failed")

    def add_usage(self, model: str, usage: Mapping[str, int]) -> float:
        usd = call_cost_usd(model, usage.get("tokens_in", 0), usage.get("tokens_out", 0),
                            usage.get("cache_read_tokens", 0), usage.get("cache_write_tokens", 0))
        self.add(usd)
        return usd

    def health(self) -> dict:
        with self._lock:
            now = self.clock()
            self._roll(now)
            return {"enabled": self.enabled, "day": self._day.isoformat(),
                    "spent_usd": round(self._spent, 4), "cap_usd": round(self.cap_usd(now), 4),
                    "calls": self._calls, "cost_source": PROVIDER_COST_SOURCE}
