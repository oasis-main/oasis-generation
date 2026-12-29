"""Organization spend pools (OX_AI_PROD_BETA_PLAN phase 3 step 6).

Named pools (free / paid / service), a real monthly cap (free pool USD 100 by default),
an optional daily cap, and the same check on the service-token route.

Negative control: on origin/dev (no org_spend module, no check in the routes) every
test here fails (import error, and no 429 on the routes).
"""
import datetime as dt
import json

import pytest

from oasis_generation import bedrock, main, org_spend
from oasis_generation.config import Settings, get_settings
from oasis_generation.org_spend import (OrgSpendPool, SpendPools, call_cost_usd, parse_pool_caps,
                                        seconds_to_next_utc_day, seconds_to_next_utc_month)

from tests.test_browser_stream import BEDROCK_EVENTS, FakeBedrock, auth, body, cap, client, frames  # noqa: F401
from conftest import StreamFromConverse  # noqa: E402


def ts(y, m, d, hh=0, mm=0, ss=0):
    return dt.datetime(y, m, d, hh, mm, ss, tzinfo=dt.timezone.utc).timestamp()


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


# ---- cost --------------------------------------------------------------------------

def test_cost_uses_each_token_type_rate():
    # Opus 5.5: 4.40 in, 22.00 out, 5.50 cache write, 0.22 cache read per 1M.
    usd = call_cost_usd("claude-opus-5-5", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert usd == pytest.approx(4.40 + 22.00 + 5.50 + 0.22)
    # A cache read is not priced at the input rate.
    assert call_cost_usd("claude-opus-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.22)


def test_unknown_model_counts_at_the_highest_known_cost():
    hi = org_spend.fallback_cost_per_1m()
    assert hi["output"] == max(c["output"] for c in org_spend.PROVIDER_COST_PER_1M.values())
    assert call_cost_usd("model-with-no-row", 0, 1_000_000) == pytest.approx(hi["output"])
    assert call_cost_usd("model-with-no-row", 0, 1_000_000) >= call_cost_usd("gpt-6-astra", 0, 1_000_000)


def test_haiku_long_prompt_rate():
    short = call_cost_usd("claude-haiku-5-5", 100_000, 0)
    long_ = call_cost_usd("claude-haiku-5-5", 100_001, 0)
    assert short == pytest.approx(0.011)
    assert long_ == pytest.approx(100_001 * 0.55 / 1e6)


# ---- pool --------------------------------------------------------------------------

def test_monthly_cap_blocks_until_the_first_of_next_month():
    clk = Clock(ts(2026, 12, 30, 12, 0))
    p = OrgSpendPool("free", monthly_usd=100.0, clock=clk)
    p.add(60)
    clk.t = ts(2026, 12, 31, 8, 0)      # a new day does not reset the month
    assert not p.blocked()
    p.add(40)
    assert p.limit_hit() == "monthly"
    assert p.retry_after() == seconds_to_next_utc_month(clk.t) == 16 * 3600
    clk.t = ts(2027, 1, 1, 0, 0, 1)
    assert not p.blocked()
    h = p.health()
    assert h["month"] == "2027-01" and h["month_spent_usd"] == 0.0


def test_optional_daily_cap_resets_at_utc_midnight():
    clk = Clock(ts(2026, 12, 4, 23, 0))
    p = OrgSpendPool("free", monthly_usd=100.0, daily_usd=1.0, clock=clk)
    p.add(0.6)
    assert not p.blocked()
    p.add(0.4)
    assert p.limit_hit() == "daily"
    assert p.retry_after() == 3600
    clk.t = ts(2026, 12, 5, 0, 0, 1)
    assert not p.blocked()
    assert p.health()["month_spent_usd"] == 1.0   # the month still counts it


def test_zero_cap_is_off_but_still_counts():
    p = OrgSpendPool("service", 0, 0, clock=Clock(ts(2026, 12, 4)))
    p.add(1e6)
    assert not p.enabled and not p.blocked()
    assert p.health()["month_spent_usd"] == 1e6


def test_negative_or_bad_amounts_are_ignored():
    p = OrgSpendPool("free", monthly_usd=1.0, clock=Clock(ts(2026, 12, 4)))
    p.add(-5)
    p.add("x")  # never raises
    p.add(float("inf"))
    assert p.health()["month_spent_usd"] == 0.0


def test_pool_caps_spec():
    assert parse_pool_caps("service:0, paid:500:50 ,free:100") == {
        "service": (0.0, 0.0), "paid": (500.0, 50.0), "free": (100.0, 0.0)}
    # Bad entries are skipped, not fatal.
    assert parse_pool_caps("bad, x:-1, Y Z:5, ok:2") == {"ok": (2.0, 0.0)}


def test_pools_are_separate_and_named():
    clk = Clock(ts(2026, 12, 4))
    pools = SpendPools({"free": (1.0, 0.0)}, clock=clk)
    pools.pool("free").add(1.0)
    assert pools.pool("free").blocked()
    assert not pools.pool("paid").blocked() and not pools.pool("service").blocked()
    assert org_spend.pool_for_claims({"tier": "free"}) == "free"
    assert org_spend.pool_for_claims({"tier": "personal"}) == "paid"
    assert set(pools.health()["pools"]) == {"free", "paid", "service"}


def test_state_file_keeps_each_pool_for_the_same_month(tmp_path):
    f = str(tmp_path / "state" / "org_spend.json")
    clk = Clock(ts(2026, 12, 4, 10))
    caps = {"free": (1.0, 0.0), "service": (0.0, 0.0)}
    pools = SpendPools(caps, state_file=f, clock=clk)
    pools.pool("free").add(1.5)
    pools.pool("service").add(2.0)
    saved = json.load(open(f))["pools"]
    assert saved["free"]["month"] == "2026-12" and saved["service"]["month_spent_usd"] == 2.0
    again = SpendPools(caps, state_file=f, clock=Clock(ts(2026, 12, 20)))
    assert again.pool("free").blocked()
    assert again.pool("service").health()["month_spent_usd"] == 2.0
    assert not SpendPools(caps, state_file=f, clock=Clock(ts(2027, 1, 1, 1))).pool("free").blocked()


def test_seconds_to_next_utc_day_and_month():
    assert seconds_to_next_utc_day(ts(2026, 12, 31, 23, 59, 59)) == 1
    assert seconds_to_next_utc_day(ts(2026, 12, 4, 0, 0, 0)) == 86400
    assert seconds_to_next_utc_month(ts(2026, 12, 31, 23, 59, 59)) == 1
    assert seconds_to_next_utc_month(ts(2026, 2, 1)) == 28 * 86400


def test_settings_default_and_env(monkeypatch):
    for k in ("ORG_SPEND_CAP_DAILY_USD", "ORG_SPEND_CAP_MONTHLY_USD", "ORG_SPEND_POOL_CAPS",
              "ORG_SPEND_CAP_PAID_MONTHLY_USD"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    # Free pool: USD 100 a month from the start, no daily cap. Paid pool: USD 2,500 a month.
    assert (s.org_spend_cap_monthly_usd, s.org_spend_cap_daily_usd, s.org_spend_pool_caps) == (100.0, 0.0, "")
    pools = SpendPools.from_settings(s)
    assert pools.pool("free").monthly_usd == 100.0
    assert (pools.pool("paid").monthly_usd, pools.pool("paid").daily_usd) == (2500.0, 0.0)
    assert not pools.pool("service").enabled
    monkeypatch.setenv("ORG_SPEND_CAP_DAILY_USD", "5")
    monkeypatch.setenv("ORG_SPEND_POOL_CAPS", "service:300,free:50")
    pools = SpendPools.from_settings(Settings())
    assert (pools.pool("free").monthly_usd, pools.pool("free").daily_usd) == (50.0, 0.0)
    assert pools.pool("service").monthly_usd == 300.0


# ---- stream route ------------------------------------------------------------------

def _caps(rt, caps):
    rt.org_spend = SpendPools(caps, clock=rt.clock)
    org_spend.set_active(rt.org_spend)


def test_stream_counts_cost_in_paid_pool_then_answers_429(cap, monkeypatch):
    rt, pub = cap
    _caps(rt, {"paid": (1e-5, 0.0)})
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    r = client.post("/v1/chat/stream", json=body(model="claude-sonnet-5"), headers=auth())
    assert r.status_code == 200 and [e for e, _ in frames(r.text)][-1] == "done"
    # 7 in, 3 out, 20 cache read on Sonnet 5 (2.20 / 11.00 / 0.22 per 1M).
    want = (7 * 2.20 + 3 * 11.00 + 20 * 0.22) / 1e6
    assert rt.org_spend.pool("paid").health()["month_spent_usd"] == pytest.approx(round(want, 4))
    assert rt.org_spend.pool("free").health()["month_spent_usd"] == 0.0
    n_events = len(pub.events)
    fake = FakeBedrock(BEDROCK_EVENTS)
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    r = client.post("/v1/chat/stream", json=body(), headers=auth())
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "org_spend_cap_reached"
    assert int(r.headers["retry-after"]) == seconds_to_next_utc_month(rt.clock())
    # No upstream call and no usage event for the refused request.
    assert fake.seen is None and len(pub.events) == n_events


def test_paid_user_is_not_stopped_by_a_full_free_pool(cap, monkeypatch):
    rt, _ = cap
    _caps(rt, {"free": (1.0, 0.0)})
    rt.org_spend.pool("free").add(5)
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    assert client.post("/v1/chat/stream", json=body(), headers=auth()).status_code == 200


def test_health_shows_pools(cap):
    h = client.get("/health").json()["org_spend"]
    assert h["pools"]["free"]["monthly_cap_usd"] == 100.0 and h["pools"]["free"]["enabled"] is True
    assert h["scope"] == "this gateway task"


# ---- service-token route (/v1/chat/completions) ------------------------------------

class _FakeConverse(StreamFromConverse):
    calls = 0

    def converse(self, **kw):
        type(self).calls += 1
        return {"output": {"message": {"content": [{"text": "ok"}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 1000, "outputTokens": 100, "totalTokens": 1100}}


@pytest.fixture
def svc(monkeypatch, tmp_path):
    monkeypatch.setenv("OASIS_GENERATION_AUTH_MODE", "service")
    monkeypatch.setenv("OASIS_GENERATION_SERVICE_TOKENS", "alpha:tok-alpha,charlie:tok-charlie")
    monkeypatch.setenv("OASIS_GENERATION_USAGE_LOG", str(tmp_path / "usage.jsonl"))
    monkeypatch.delenv("OASIS_GENERATION_ROUTES_FILE", raising=False)
    monkeypatch.delenv("ORG_SPEND_POOL_CAPS", raising=False)
    monkeypatch.setattr(main, "USAGE_LOG", str(tmp_path / "usage.jsonl"))
    _FakeConverse.calls = 0
    monkeypatch.setattr(bedrock, "_client", lambda region: _FakeConverse())
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _svc_call(tok="tok-alpha"):
    return client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {tok}"},
                       json={"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "x"}]})


def test_existing_service_token_call_still_passes_and_is_counted(svc):
    # Default: the service pool has no cap. Today's callers keep working.
    for _ in range(3):
        r = _svc_call()
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "ok"
    pool = org_spend.active(get_settings()).pool("service")
    assert not pool.enabled
    assert pool.health()["month_calls"] == 3
    assert pool.health()["month_spent_usd"] == pytest.approx(round(3 * (1000 * 2.20 + 100 * 11.00) / 1e6, 4))
    # The free pool is not touched by service calls.
    assert org_spend.active(get_settings()).pool("free").health()["month_calls"] == 0


def test_streamed_service_call_still_passes_and_is_counted(svc, monkeypatch):
    # Agent clients stream (openai-completions with usage on the last chunk).
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    r = client.post("/v1/chat/completions", headers={"Authorization": "Bearer tok-alpha"},
                    json={"model": "claude-sonnet-5", "stream": True,
                          "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and "data:" in r.text
    assert org_spend.active(get_settings()).pool("service").health()["month_calls"] == 1


def test_service_pool_cap_answers_429_without_upstream_call(svc, monkeypatch):
    monkeypatch.setenv("ORG_SPEND_POOL_CAPS", "service:0.001")
    get_settings.cache_clear()
    assert _svc_call().status_code == 200                  # 0.0033 USD, over the cap after the call
    r = _svc_call("tok-charlie")
    assert r.status_code == 429
    assert r.json()["detail"]["code"] == "org_spend_cap_reached"
    assert r.json()["detail"]["pool"] == "service" and r.json()["detail"]["window"] == "monthly"
    assert 0 < int(r.headers["retry-after"]) <= 31 * 86400
    assert _FakeConverse.calls == 1                         # no upstream call for the refused one


# ---- paid pool backstop (a second limit above the per-user caps) -------------------
# Negative control: on the code before this change the paid pool has no cap, so the
# 429 and the log-line tests fail.

def test_paid_pool_default_cap_and_overrides(monkeypatch):
    for k in ("ORG_SPEND_POOL_CAPS", "ORG_SPEND_CAP_PAID_MONTHLY_USD"):
        monkeypatch.delenv(k, raising=False)
    assert SpendPools.from_settings(Settings()).pool("paid").monthly_usd == 2500.0
    monkeypatch.setenv("ORG_SPEND_CAP_PAID_MONTHLY_USD", "250")
    assert SpendPools.from_settings(Settings()).pool("paid").monthly_usd == 250.0
    # ORG_SPEND_POOL_CAPS wins: "paid:0" turns the paid cap off.
    monkeypatch.setenv("ORG_SPEND_POOL_CAPS", "paid:0")
    assert not SpendPools.from_settings(Settings()).pool("paid").enabled


def _settings_pools(rt):
    rt.org_spend = SpendPools.from_settings(get_settings(), clock=rt.clock)
    org_spend.set_active(rt.org_spend)
    return rt.org_spend


def test_paid_call_under_the_default_cap_passes(cap, monkeypatch):
    rt, _ = cap
    pools = _settings_pools(rt)
    pools.pool("paid").add(2499.0)
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    r = client.post("/v1/chat/stream", json=body(), headers=auth())
    assert r.status_code == 200 and [e for e, _ in frames(r.text)][-1] == "done"


def test_paid_call_over_the_default_cap_gets_429_until_next_month(cap, monkeypatch, caplog):
    rt, pub = cap
    pools = _settings_pools(rt)
    with caplog.at_level("ERROR", logger=org_spend.logger.name):
        pools.pool("paid").add(2500.5)
    # One distinct line for an alarm (CloudWatch metric filter).
    lines = [r.getMessage() for r in caplog.records if "paid_pool_cap_reached" in r.getMessage()]
    assert len(lines) == 1 and "'paid'" in lines[0] and "2500.00 USD" in lines[0]
    n_events = len(pub.events)
    fake = FakeBedrock(BEDROCK_EVENTS)
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    r = client.post("/v1/chat/stream", json=body(), headers=auth())
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "org_spend_cap_reached"
    assert int(r.headers["retry-after"]) == seconds_to_next_utc_month(rt.clock())
    assert fake.seen is None and len(pub.events) == n_events
    # The line is written once per window, not once per refused call.
    pools.pool("paid").add(1.0)
    assert len([r for r in caplog.records if "paid_pool_cap_reached" in r.getMessage()]) == 1


def test_full_paid_pool_does_not_touch_free_or_service_pools(svc):
    pools = org_spend.active(get_settings())
    pools.pool("paid").add(2600.0)
    assert pools.pool("paid").blocked()
    assert not pools.pool("free").blocked() and pools.pool("free").monthly_usd == 100.0
    # Service-token callers keep working.
    assert _svc_call().status_code == 200
    assert pools.pool("service").health()["month_calls"] == 1


def test_free_pool_cap_line_has_its_own_code(caplog):
    pool = OrgSpendPool("free", 1.0, 0.0, clock=Clock(ts(2026, 12, 9)))
    with caplog.at_level("ERROR", logger=org_spend.logger.name):
        pool.add(2.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("free_pool_cap_reached" in m for m in msgs)
    assert not any("paid_pool_cap_reached" in m for m in msgs)


def test_bedrock_rows_added_2026_12_18():
    rows = org_spend.PROVIDER_COST_PER_1M
    assert rows["claude-fable-5-2"] == {"input": 8.80, "output": 44.00, "cache_write": 11.00, "cache_read": 0.22}
    assert rows["gpt-6.3-astra"]["output"] == 44.00 and rows["gpt-6-luna"]["input"] == 0.11
    assert rows["grok-4.7"]["cache_read"] == 0.55 and rows["nova-2-lite"]["cache_read"] == 0.0825
    assert call_cost_usd("glm-5", 1_000_000, 1_000_000) == pytest.approx(1.00 + 3.20)
    assert rows["gpt-6-astra"] == {"input": 11.00, "output": 55.00, "cache_write": 13.75, "cache_read": 1.10}
    # Every enabled Bedrock model has a row, except nova-micro (no price in the
    # 2026-12-18 data).
    from oasis_generation import catalog
    unpriced = {m.public_id for m in catalog.CATALOG
                if m.enabled and m.backend in ("bedrock", "bedrock_mantle") and m.public_id not in rows}
    assert unpriced == {"nova-micro"}


def test_no_priced_model_costs_more_than_the_fallback():
    hi = org_spend.fallback_cost_per_1m()
    for model, row in org_spend.PROVIDER_COST_PER_1M.items():
        for t in org_spend.TOKEN_TYPES:
            assert row[t] <= hi[t], (model, t)


def test_a_model_with_no_row_counts_at_the_highest_known_cost():
    hi = org_spend.fallback_cost_per_1m()
    assert "nova-micro" not in org_spend.PROVIDER_COST_PER_1M
    assert hi["input"] == 11.00 and hi["output"] == 55.00              # GPT-6 Astra
    assert call_cost_usd("nova-micro", 1_000_000, 1_000_000) == pytest.approx(hi["input"] + hi["output"])


def test_rows_added_2026_12_28():
    # kimi-k3.1: AWS pricing page ("Kimi K3.1 Pro - Highspeed", US profile). Qwen3: AWS Price List.
    assert call_cost_usd("kimi-k3.1", 1_000_000, 1_000_000) == pytest.approx(4.40 + 22.00)
    assert call_cost_usd("qwen3-32b", 1_000_000, 1_000_000) == pytest.approx(0.15 + 0.60)
    assert call_cost_usd("qwen3-coder-30b", 1_000_000, 1_000_000) == pytest.approx(0.15 + 0.60)
    assert call_cost_usd("qwen3-235b", 1_000_000, 1_000_000) == pytest.approx(0.22 + 0.88)
    assert call_cost_usd("qwen3-coder-480b", 1_000_000, 1_000_000) == pytest.approx(0.45 + 1.80)
