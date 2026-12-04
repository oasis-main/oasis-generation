"""Organization pool spend cap with a daily reset (OX_AI_PROD_BETA_PLAN phase 3 step 6).

Negative control: on origin/dev (no org_spend module, no check in chat_stream) every
test here fails (import error, and no 429 on the route).
"""
import datetime as dt
import json

import pytest

from oasis_generation import bedrock, org_spend
from oasis_generation.config import Settings
from oasis_generation.org_spend import OrgSpendPool, call_cost_usd, seconds_to_next_utc_day

from tests.test_browser_stream import BEDROCK_EVENTS, FakeBedrock, auth, body, cap, client, frames  # noqa: F401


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
    assert call_cost_usd("gpt-5.6-sol", 0, 1_000_000) == pytest.approx(hi["output"])
    assert call_cost_usd("gpt-5.6-sol", 0, 1_000_000) >= call_cost_usd("claude-opus-5-5", 0, 1_000_000)


def test_haiku_long_prompt_rate():
    short = call_cost_usd("claude-haiku-5-5", 100_000, 0)
    long_ = call_cost_usd("claude-haiku-5-5", 100_001, 0)
    assert short == pytest.approx(0.011)
    assert long_ == pytest.approx(100_001 * 0.55 / 1e6)


# ---- pool --------------------------------------------------------------------------

def test_pool_blocks_at_cap_and_resets_at_utc_midnight():
    clk = Clock(ts(2026, 12, 4, 23, 0))
    p = OrgSpendPool(daily_usd=1.0, clock=clk)
    assert not p.blocked()
    p.add(0.6)
    assert not p.blocked()
    p.add(0.4)
    assert p.blocked()
    assert p.retry_after() == 3600
    clk.t = ts(2026, 12, 5, 0, 0, 1)
    assert not p.blocked()
    assert p.health()["spent_usd"] == 0.0 and p.health()["day"] == "2026-12-05"


def test_monthly_cap_is_split_by_days_in_month():
    p = OrgSpendPool(monthly_usd=100.0, clock=Clock(ts(2026, 2, 10)))
    assert p.cap_usd() == pytest.approx(100 / 28)
    p = OrgSpendPool(monthly_usd=100.0, clock=Clock(ts(2026, 12, 10)))
    assert p.cap_usd() == pytest.approx(100 / 31)
    # A daily value wins over a monthly one.
    assert OrgSpendPool(daily_usd=5, monthly_usd=100, clock=Clock(ts(2026, 12, 10))).cap_usd() == 5


def test_zero_cap_is_off():
    p = OrgSpendPool(0, 0, clock=Clock(ts(2026, 12, 4)))
    p.add(1e6)
    assert not p.enabled and not p.blocked()


def test_negative_or_bad_amounts_are_ignored():
    p = OrgSpendPool(daily_usd=1.0, clock=Clock(ts(2026, 12, 4)))
    p.add(-5)
    p.add("x")  # never raises
    assert p.health()["spent_usd"] == 0.0


def test_state_file_survives_restart_same_day_only(tmp_path):
    f = str(tmp_path / "state" / "org_spend.json")
    clk = Clock(ts(2026, 12, 4, 10))
    p = OrgSpendPool(daily_usd=1.0, state_file=f, clock=clk)
    p.add(1.5)
    assert json.load(open(f))["day"] == "2026-12-04"
    assert OrgSpendPool(daily_usd=1.0, state_file=f, clock=clk).blocked()
    assert not OrgSpendPool(daily_usd=1.0, state_file=f, clock=Clock(ts(2026, 12, 5, 1))).blocked()


def test_seconds_to_next_utc_day():
    assert seconds_to_next_utc_day(ts(2026, 12, 31, 23, 59, 59)) == 1
    assert seconds_to_next_utc_day(ts(2026, 12, 4, 0, 0, 0)) == 86400


def test_settings_default_and_env(monkeypatch):
    s = Settings()
    assert s.org_spend_cap_daily_usd == 20.0 and s.org_spend_cap_monthly_usd == 0.0
    monkeypatch.setenv("ORG_SPEND_CAP_DAILY_USD", "0")
    monkeypatch.setenv("ORG_SPEND_CAP_MONTHLY_USD", "100")
    s = Settings()
    assert (s.org_spend_cap_daily_usd, s.org_spend_cap_monthly_usd) == (0.0, 100.0)


# ---- route -------------------------------------------------------------------------

def test_stream_counts_cost_then_answers_429_with_retry_after(cap, monkeypatch):
    rt, pub = cap
    rt.org_spend = OrgSpendPool(daily_usd=1e-5, clock=rt.clock)
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    r = client.post("/v1/chat/stream", json=body(model="claude-sonnet-5"), headers=auth())
    assert r.status_code == 200 and [e for e, _ in frames(r.text)][-1] == "done"
    # 7 in, 3 out, 20 cache read on Sonnet 5 (2.20 / 11.00 / 0.22 per 1M).
    want = (7 * 2.20 + 3 * 11.00 + 20 * 0.22) / 1e6
    assert rt.org_spend.health()["spent_usd"] == pytest.approx(round(want, 4))
    assert rt.org_spend.blocked()
    n_events = len(pub.events)
    fake = FakeBedrock(BEDROCK_EVENTS)
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    r = client.post("/v1/chat/stream", json=body(), headers=auth())
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "org_spend_cap_reached"
    assert 0 < int(r.headers["retry-after"]) <= 86400
    # No upstream call and no usage event for the refused request.
    assert fake.seen is None and len(pub.events) == n_events


def test_stream_off_when_cap_zero(cap, monkeypatch):
    rt, _ = cap
    rt.org_spend = OrgSpendPool(0, 0, clock=rt.clock)
    rt.org_spend.add(1e9)
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    assert client.post("/v1/chat/stream", json=body(), headers=auth()).status_code == 200


def test_health_shows_pool(cap):
    h = client.get("/health").json()
    assert h["org_spend"]["enabled"] is True and h["org_spend"]["cap_usd"] == 20.0


# ---- usage log line (phase 6 item 1 input) ----------------------------------------

def test_each_metered_call_prints_one_usage_line(cap, monkeypatch, capsys):
    monkeypatch.setattr(bedrock, "_client", lambda region: FakeBedrock(BEDROCK_EVENTS))
    r = client.post("/v1/chat/stream", json=body(model="claude-sonnet-5"), headers=auth())
    assert r.status_code == 200
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("OASIS_USAGE ")]
    assert len(lines) == 1
    rec = json.loads(lines[0][len("OASIS_USAGE "):])
    assert rec["sub"] == "user_1" and rec["status"] == "ok" and rec["model"] == "claude-sonnet-5"
    assert (rec["tokens_in"], rec["tokens_out"], rec["cache_read_tokens"]) == (7, 3, 20)
    assert rec["provider_cost_usd"] > 0 and rec["usage_estimated"] is False
    # No message text in the line.
    assert "content" not in rec and "messages" not in rec


def test_refused_call_prints_no_usage_line(cap, monkeypatch, capsys):
    rt, _ = cap
    rt.org_spend = OrgSpendPool(daily_usd=1e-9, clock=rt.clock)
    rt.org_spend.add(1)
    client.post("/v1/chat/stream", json=body(), headers=auth())
    assert "OASIS_USAGE " not in capsys.readouterr().out
