"""Model panel: POST /v1/chat/panel (panel.py).

The cap itself is checked by oasis-auth (POST /capability/panel_token); here the
gateway must refuse any panel that the auth grant does not cover, BEFORE any
upstream call, and must bill one usage event for each model.
"""
import asyncio
import threading

import pytest

from botocore.exceptions import ClientError

from oasis_generation import bedrock, catalog, panel, token_count
from oasis_generation import browser_stream as bs
from oasis_generation.config import get_settings

from test_browser_stream import BEDROCK_EVENTS, FakeBedrock, auth, cap, client, frames, token  # noqa: F401

SONNET, OPUS, HAIKU = "claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"
MSGS = [{"role": "user", "content": "Compare two plans."}]


def limits(models):
    return {m: catalog.resolve(m).default_max_tokens() if catalog.resolve(m) else 4096 for m in models}


def grant(models=(SONNET, OPUS), input_tokens=10_000, max_tokens=None):
    it = {m: input_tokens for m in models} if isinstance(input_tokens, int) else input_tokens
    return {"models": list(models), "input_tokens": it,
            "max_tokens": limits(models) if max_tokens is None else max_tokens, "estimate_credits": "0.2"}


def ptoken(**over):
    over.setdefault("panel", grant())
    return token(**over)


def pbody(models=(SONNET, OPUS), **over):
    b = {"models": list(models), "messages": MSGS, "client_request_id": "crid-1"}
    b.update(over)
    return b


class ByModel:
    """A Bedrock client that answers each model id with its own fake.
    fail: models that always raise; fail_once: models that raise on the first call only."""

    def __init__(self, fail=(), fail_once=()):
        self.fail = set(fail)
        self.fail_once = set(fail_once)
        self.calls = []
        self.seen = []

    def converse_stream(self, **kw):
        self.calls.append(kw["modelId"])
        self.seen.append(kw)
        public = kw["modelId"].removeprefix("us.anthropic.")
        bad = public in self.fail or public in self.fail_once
        self.fail_once.discard(public)
        f = FakeBedrock(exc=RuntimeError("ThrottlingException: slow down")) if bad else FakeBedrock(BEDROCK_EVENTS)
        return f.converse_stream(**kw)


class FakeCounter:
    """Stub of the two AWS count calls. runtime: bedrock-runtime CountTokens
    (raises `runtime_exc` when set); mantle: the bedrock-mantle count route."""

    def __init__(self, runtime_exc=None, mantle_exc=None, n=42):
        self.runtime_exc, self.mantle_exc, self.n = runtime_exc, mantle_exc, n
        self.runtime_calls, self.mantle_calls = [], []

    def runtime(self, region, model_id, conv):
        self.runtime_calls.append((region, model_id, conv))
        if self.runtime_exc:
            raise self.runtime_exc
        return self.n

    def mantle(self, region, body):
        self.mantle_calls.append((region, body))
        if self.mantle_exc:
            raise self.mantle_exc
        return self.n + 1


@pytest.fixture(autouse=True)
def counter(monkeypatch):
    fake = FakeCounter()
    monkeypatch.setattr(token_count, "_runtime_count", lambda *a: fake.runtime(*a))
    monkeypatch.setattr(token_count, "_mantle_count", lambda *a: fake.mantle(*a))
    return fake


def unsupported():
    return ClientError({"Error": {"Code": "ValidationException",
                                  "Message": "The provided model doesn't support counting tokens."}}, "CountTokens")


@pytest.fixture
def up(monkeypatch):
    fake = ByModel()
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    return fake


def by_index(fr):
    out = {}
    for e, d in fr:
        if "panel_index" in d:
            out.setdefault(d["panel_index"], []).append((e, d))
    return out


# ---- the happy path ---------------------------------------------------------------

def test_two_models_one_stream_one_usage_event_each(cap, up):
    rt, pub = cap
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken()))
    assert r.status_code == 200, r.text
    fr = frames(r.text)
    assert fr[0][0] == "panel_start" and fr[-1][0] == "panel_done"
    start = fr[0][1]
    pid = start["panel_id"]
    assert pid.startswith("pnl_") and r.headers["x-panel-id"] == pid
    assert [(x["panel_index"], x["model"], x["provider"], x["served_by"], x["max_tokens"])
            for x in start["responses"]] == [
        (0, SONNET, "anthropic", "bedrock", 16000), (1, OPUS, "anthropic", "bedrock", 16000)]
    assert fr[-1][1] == {"panel_id": pid, "ok": 2, "failed": 0}
    per = by_index(fr)
    for i in (0, 1):
        kinds = [e for e, _ in per[i]]
        assert kinds == ["start", "thinking", "text", "text", "usage", "done"]
        assert [d["seq"] for _, d in per[i]] == list(range(6))  # own seq from 0
        assert {d["request_id"] for _, d in per[i]} == {start["responses"][i]["request_id"]}
        assert all(d["panel_id"] == pid for _, d in per[i])
    assert start["responses"][0]["request_id"] != start["responses"][1]["request_id"]
    assert sorted(up.calls) == sorted(["us.anthropic." + SONNET, "us.anthropic." + OPUS])
    # One usage event for each model, each at its own model.
    assert sorted((e["model"], e["panel_index"], e["status"]) for e in pub.events) == [
        (OPUS, 1, "ok"), (SONNET, 0, "ok")]
    assert all(e["panel_id"] == pid and e["panel_size"] == 2 for e in pub.events)
    assert rt.claim("user_1", "crid-1")  # released


def test_one_model_fails_after_one_retry_the_other_goes_on_and_all_calls_are_billed(cap, monkeypatch):
    rt, pub = cap
    up = ByModel(fail={OPUS})
    monkeypatch.setattr(bedrock, "_client", lambda region: up)
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken()))
    fr = frames(r.text)
    per = by_index(fr)
    assert [e for e, _ in per[0]][-1] == "done"
    # Attempt 1 (start + error) is held back; the client sees attempt 2 only.
    assert [e for e, _ in per[1]] == ["start", "error"]
    assert all(d["attempt"] == 2 and d["retried_after"] == "rate_limited" for _, d in per[1])
    assert fr[-1][1]["ok"] == 1 and fr[-1][1]["failed"] == 1
    assert up.calls.count("us.anthropic." + OPUS) == 2
    # One usage event for each upstream call; the failed calls bill zero tokens.
    assert sorted((e["model"], e["status"], e.get("attempt", 1)) for e in pub.events) == [
        (OPUS, "error", 1), (OPUS, "error", 2), (SONNET, "ok", 1)]
    assert all(e["tokens_in"] == 0 and e["tokens_out"] == 0 for e in pub.events if e["model"] == OPUS)


def test_a_failed_model_is_retried_once_and_can_succeed(cap, monkeypatch):
    rt, pub = cap
    up = ByModel(fail_once={OPUS})
    monkeypatch.setattr(bedrock, "_client", lambda region: up)
    fr = frames(client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken())).text)
    per = by_index(fr)
    assert [e for e, _ in per[1]][-1] == "done"
    assert per[1][0][1]["attempt"] == 2 and per[1][0][1]["seq"] == 0
    start = fr[0][1]
    assert per[1][0][1]["request_id"] != start["responses"][1]["request_id"]  # a new id for the retry
    assert fr[-1][1] == {"panel_id": start["panel_id"], "ok": 2, "failed": 0}


def test_no_retry_after_content(cap, monkeypatch):
    """A model that already sent text is not called again (the text would repeat)."""
    rt, pub = cap
    calls = []

    class Cut:
        def converse_stream(self, **kw):
            calls.append(kw["modelId"])
            f = FakeBedrock(BEDROCK_EVENTS[:2] + [{"internalServerException": {"message": "boom"}}])
            return f.converse_stream(**kw)

    monkeypatch.setattr(bedrock, "_client", lambda region: Cut())
    fr = frames(client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken())).text)
    assert len(calls) == 2  # one call for each model, no retry
    assert all("attempt" not in d for _, d in fr if "panel_index" in d)


def test_each_model_gets_exactly_the_priced_output_limit(cap, up):
    tok = ptoken(panel=grant(max_tokens={SONNET: 1234, OPUS: 999}))
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(tok))
    assert r.status_code == 200
    sent = {kw["modelId"].removeprefix("us.anthropic."): kw["inferenceConfig"]["maxTokens"] for kw in up.seen}
    assert sent == {SONNET: 1234, OPUS: 999}


def test_max_tier_ten_models(cap, up):
    models = [m.public_id for m in catalog.enabled_models() if m.backend == "bedrock" and m.public_id.startswith("claude")]
    models = (models * 2)[:10]
    models = list(dict.fromkeys(models))
    assert len(models) >= 9  # the catalog has 9 Claude ids today
    tok = ptoken(tier="max", panel=grant(models))
    r = client.post("/v1/chat/panel", json=pbody(models), headers=auth(tok))
    assert r.status_code == 200
    assert frames(r.text)[-1][1]["ok"] == len(models)


# ---- refusals before any upstream call ------------------------------------------------

@pytest.mark.parametrize("tok_over,body_over,status,code", [
    ({"panel": None}, {}, 403, "panel_grant_required"),
    ({"panel": grant((SONNET, HAIKU))}, {}, 403, "panel_grant_mismatch"),
    ({"panel": grant((SONNET, OPUS, HAIKU, "claude-opus-5", "claude-sonnet-5"))}, {"models": list((SONNET, OPUS, HAIKU, "claude-opus-5", "claude-sonnet-5"))}, 400, "panel_size"),  # 5 > personal limit 4
    ({}, {"models": [SONNET]}, 400, "panel_size"),
    ({}, {"models": [SONNET, SONNET]}, 400, "panel_size"),
    ({"panel": grant(input_tokens=41)}, {}, 403, "panel_grant_mismatch"),  # counted 42 > priced 41
    ({"panel": {**grant(), "input_tokens": None}}, {}, 403, "panel_grant_mismatch"),
    ({"panel": grant(input_tokens={SONNET: 100})}, {}, 403, "panel_grant_mismatch"),  # no count for Opus
    ({}, {"tools": [{"name": "t"}]}, 400, "bad_request"),
    ({"panel": {**grant(), "max_tokens": None}}, {}, 403, "panel_grant_mismatch"),
    ({"panel": grant(max_tokens={SONNET: 16000})}, {}, 403, "panel_grant_mismatch"),  # no limit for Opus
    ({"panel": grant(max_tokens={SONNET: 16001, OPUS: 16000})}, {}, 403, "panel_grant_mismatch"),  # above catalog
    ({"panel": grant(max_tokens={SONNET: 0, OPUS: 16000})}, {}, 403, "panel_grant_mismatch"),
    ({"tier": "free", "scopes": ["gen:models"]}, {}, 402, "payment_required"),
])
def test_refused_before_any_call(cap, up, tok_over, body_over, status, code):
    over = dict(tok_over)
    if over.get("panel", 0) is None:
        over.pop("panel")
        tok = token(**over)
    else:
        tok = ptoken(**over)
    rt, pub = cap
    r = client.post("/v1/chat/panel", json=pbody(**body_over), headers=auth(tok))
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert up.calls == [] and pub.events == []


def test_panel_token_is_used_one_time(cap, up):
    tok = ptoken()
    assert client.post("/v1/chat/panel", json=pbody(), headers=auth(tok)).status_code == 200
    r = client.post("/v1/chat/panel", json=pbody(client_request_id="crid-2"), headers=auth(tok))
    assert r.status_code == 409 and r.json()["error"]["code"] == "panel_grant_used"
    assert len(up.calls) == 2  # only the first panel ran


def test_blocked_user_is_429(cap, up):
    rt, _ = cap
    rt.state.apply_billing({"sub": "user_1", "state": "blocked"})
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken()))
    assert r.status_code == 429 and r.json()["error"]["code"] == "spend_cap_reached"
    assert up.calls == []


def test_a_full_spend_pool_refuses_both_panel_routes_before_any_call(cap, up, counter):
    # oasis-generation#20 (org spend cap): the pool check is in _metered_caller, so the
    # panel routes get it as /v1/chat/stream does.
    from oasis_generation import org_spend
    from oasis_generation.org_spend import SpendPools

    rt, _ = cap
    rt.org_spend = SpendPools({"paid": (1.0, 0.0)}, clock=rt.clock)
    org_spend.set_active(rt.org_spend)
    rt.org_spend.pool("paid").add(5)
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": MSGS}, headers=auth())
    assert r.status_code == 429 and r.json()["error"]["code"] == "org_spend_cap_reached"
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken()))
    assert r.status_code == 429 and r.json()["error"]["code"] == "org_spend_cap_reached"
    assert up.calls == [] and counter.runtime_calls == []


def test_each_panel_call_counts_against_the_callers_pool(cap, up):
    # oasis-generation#20: every upstream call of a panel adds its provider cost to the
    # pool of the token (pool_for_claims), here "paid"; the free pool does not change.
    from oasis_generation import org_spend
    from oasis_generation.org_spend import SpendPools

    rt, pub = cap
    rt.org_spend = SpendPools({"paid": (100.0, 0.0), "free": (100.0, 0.0)}, clock=rt.clock)
    org_spend.set_active(rt.org_spend)
    tok = ptoken()
    assert org_spend.pool_for_claims({"tier": "personal"}) == "paid"
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(tok))
    assert r.status_code == 200
    events = [e for e in pub.events if e.get("panel_id")]
    assert len(events) == 2
    want = sum(org_spend.call_cost_usd(e["model"], e.get("tokens_in", 0), e.get("tokens_out", 0),
                                       e.get("cache_read_tokens", 0), e.get("cache_write_tokens", 0))
               for e in events)
    assert want > 0
    assert rt.org_spend.pool("paid").health()["month_spent_usd"] == pytest.approx(round(want, 4))
    assert rt.org_spend.pool("free").health()["month_spent_usd"] == 0.0


def test_unknown_model_404(cap, up):
    tok = ptoken(panel=grant((SONNET, "no-such-model")))
    r = client.post("/v1/chat/panel", json=pbody((SONNET, "no-such-model")), headers=auth(tok))
    assert r.status_code == 404 and up.calls == []


def test_grant_order_does_not_matter(cap, up):
    r = client.post("/v1/chat/panel", json=pbody((OPUS, SONNET)), headers=auth(ptoken()))
    assert r.status_code == 200


# ---- stop -------------------------------------------------------------------------

def test_stop_cancels_every_model_and_bills_each_as_stopped(cap, monkeypatch):
    rt, pub = cap
    gate = threading.Event()
    fakes = []

    def make(region):
        class C:
            def converse_stream(self, **kw):
                f = FakeBedrock(BEDROCK_EVENTS, gate=gate)
                fakes.append(f)
                return f.converse_stream(**kw)
        return C()

    monkeypatch.setattr(bedrock, "_client", make)
    settings = get_settings()
    preq = panel.parse_body(pbody(), bs.ApiError)
    assert rt.claim("user_1", preq.client_request_id)
    claims = {"sub": "user_1", "jti": "j", "allowance_ref": "a"}
    entries = [catalog.resolve(SONNET), catalog.resolve(OPUS)]

    async def scenario():
        gen = panel.panel_session(rt=rt, settings=settings, entries=entries, req=preq, claims=claims,
                                  panel_id="pnl_t", stream_session=bs.stream_session,
                                  new_request_id=bs.new_request_id, served_by=lambda e: "bedrock",
                                  max_tokens=limits([SONNET, OPUS]))
        got = [await gen.__anext__() for _ in range(5)]  # panel_start + start/thinking of both
        await gen.aclose()  # Stop
        gate.set()
        await asyncio.sleep(0.3)
        return got

    got = asyncio.run(scenario())
    assert got[0].startswith(b"event: panel_start")
    assert sorted(e["status"] for e in pub.events) == ["stopped", "stopped"]
    assert all(f.stream.closed for f in fakes)
    assert rt.claim("user_1", preq.client_request_id)  # released


# ---- helpers ------------------------------------------------------------------------

def test_every_catalog_model_names_its_lab_and_models_list_shows_it(cap):
    labs = {"anthropic", "openai", "google", "deepseek", "zhipu", "amazon", "meta",
            "xai", "moonshotai", "minimax", "mistral", "qwen", "nvidia"}
    assert {e.provider for e in catalog.CATALOG} <= labs
    assert catalog.resolve("gpt-6-astra").provider == "openai"  # served by Bedrock, made by OpenAI
    r = client.get("/v1/models", headers=auth(token()))
    for m in r.json()["data"]:
        assert m["provider"] in labs
        assert m["capabilities"]["provider"] == m["provider"]
        assert isinstance(m["capabilities"]["default_max_tokens"], int)


def test_default_max_tokens_follows_the_catalog():
    assert catalog.resolve(SONNET).default_max_tokens() == 16000  # balanced profile
    no_profile = next(e for e in catalog.CATALOG if e.inference is None)
    assert no_profile.default_max_tokens() == catalog.FLAT_DEFAULT_MAX_TOKENS == bedrock._DEFAULT_MAX_TOKENS


@pytest.mark.parametrize("tier,limit", [("free", 0), ("personal", 4), ("pro", 4), ("payg", 4), ("max", 10)])
def test_panel_limit(tier, limit):
    assert panel.panel_limit(tier) == limit


def test_grants_expire():
    now = [1000.0]
    g = panel.PanelGrants(clock=lambda: now[0])
    assert g.use("a", 1100) and not g.use("a", 1100)
    now[0] = 1100 + 121
    assert g.use("a", 1400)


# ---- input-token counts (token_count.py; decided 2026-12-09) ----------------------------------

COUNT_MSGS = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Compare two plans."}]


def test_count_route_gives_a_real_count_for_claude_and_a_labeled_estimate_for_other_models(cap, counter, monkeypatch):
    other = "gpt-6-astra"  # Bedrock Converse, provider openai: no CountTokens path
    # A model with no local tokenizer gets the labeled estimate (local counts: test_local_tokens.py).
    monkeypatch.setattr(catalog.resolve(other), "local_tokenizer", None)
    r = client.post("/v1/chat/panel/count", json={"models": [OPUS, other], "messages": COUNT_MSGS}, headers=auth())
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"
    body = r.json()
    assert body["method"] == {OPUS: "bedrock_count_tokens", other: "estimate"}
    assert body["input_tokens"][OPUS] == 42
    assert body["input_tokens"][other] == token_count.estimate_tokens(COUNT_MSGS)
    # One CountTokens call: the foundation model id, the same Converse messages and system as the real call.
    [(region, model_id, conv)] = counter.runtime_calls
    assert region == get_settings().bedrock_region and model_id == "anthropic." + OPUS
    assert conv == {"messages": [{"role": "user", "content": [{"text": "Compare two plans."}]}],
                    "system": [{"text": "Be brief."}]}
    assert counter.mantle_calls == []


def test_count_falls_back_to_the_mantle_count_route_only_when_the_model_is_unsupported(cap, counter):
    counter.runtime_exc = unsupported()
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": COUNT_MSGS}, headers=auth())
    assert r.status_code == 200, r.text
    assert r.json()["method"] == {SONNET: "bedrock_mantle_count_tokens_via_opus_5_5", OPUS: "bedrock_mantle_count_tokens"}
    assert r.json()["input_tokens"] == {SONNET: 43, OPUS: 43}
    bodies = sorted((b["model"], b["messages"], b["system"]) for _, b in counter.mantle_calls)
    assert bodies[0] == ("anthropic." + OPUS, [{"role": "user", "content": [{"type": "text", "text": "Compare two plans."}]}],
                         "Be brief.")


@pytest.mark.parametrize("runtime_exc,mantle_exc", [
    (ClientError({"Error": {"Code": "AccessDeniedException", "Message": "not authorized: bedrock:CountTokens"}},
                 "CountTokens"), None),
    (ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "CountTokens"), None),
    (RuntimeError("network down"), None),
    (unsupported(), RuntimeError("mantle down")),
])
def test_a_failed_count_refuses_the_panel_fail_closed(cap, up, counter, runtime_exc, mantle_exc):
    rt, pub = cap
    counter.runtime_exc, counter.mantle_exc = runtime_exc, mantle_exc
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": MSGS}, headers=auth())
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable"
    assert r.headers["retry-after"] == "5"
    tok = ptoken()
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(tok))
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable"
    assert up.calls == [] and pub.events == []
    # The refusal did not use the panel token: it runs once the count works again.
    counter.runtime_exc = counter.mantle_exc = None
    assert client.post("/v1/chat/panel", json=pbody(), headers=auth(tok)).status_code == 200


def test_the_panel_route_counts_again_and_uses_the_recent_count(cap, up, counter):
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": MSGS}, headers=auth())
    assert r.status_code == 200 and len(counter.runtime_calls) == 2
    r = client.post("/v1/chat/panel", json=pbody(), headers=auth(ptoken(panel=grant(input_tokens=r.json()["input_tokens"]))))
    assert r.status_code == 200, r.text
    assert len(counter.runtime_calls) == 2  # the cached counts, no second AWS call


def test_a_larger_prompt_than_counted_is_refused(cap, up, counter):
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": MSGS}, headers=auth())
    priced = r.json()["input_tokens"]
    counter.n = 500  # the browser sends a longer prompt than it counted
    longer = [{"role": "user", "content": "Compare two plans. " + "x" * 2000}]
    r = client.post("/v1/chat/panel", json=pbody(messages=longer), headers=auth(ptoken(panel=grant(input_tokens=priced))))
    assert r.status_code == 403 and r.json()["error"]["code"] == "panel_grant_mismatch"
    assert up.calls == []


@pytest.mark.parametrize("tok_over,body,status,code", [
    ({"tier": "free", "scopes": ["gen:models"]}, {"models": [SONNET, OPUS], "messages": MSGS}, 402, "payment_required"),
    ({}, {"models": [SONNET], "messages": MSGS}, 400, "panel_size"),
    ({}, {"models": [SONNET, "no-such-model"], "messages": MSGS}, 404, "unknown_model"),
    ({}, {"models": [SONNET, OPUS], "messages": []}, 400, "bad_request"),
])
def test_count_route_refusals(cap, counter, tok_over, body, status, code):
    r = client.post("/v1/chat/panel/count", json=body, headers=auth(token(**tok_over)))
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert counter.runtime_calls == []


# ---- count through a sister model (catalog count_with; probe 2026-12-09) -------------------

class DevAws(FakeCounter):
    """The dev us-east-1 answers seen on 2026-12-09 (oasis-generation#21 comment 7564887579):
    bedrock-runtime CountTokens refuses every 5.5 model as unsupported; bedrock-mantle
    counts Opus 5.5 and answers 404 for Sonnet 5.5 and Haiku 5.5."""

    def runtime(self, region, model_id, conv):
        self.runtime_calls.append((region, model_id, conv))
        raise unsupported()

    def mantle(self, region, body):
        self.mantle_calls.append((region, body))
        if self.mantle_exc:
            raise self.mantle_exc
        if body["model"] != "anthropic." + OPUS:
            raise token_count.CountUnavailable("bedrock-mantle count_tokens answered HTTP 404")
        return 23


@pytest.fixture
def dev_aws(monkeypatch):
    fake = DevAws()
    monkeypatch.setattr(token_count, "_runtime_count", lambda *a: fake.runtime(*a))
    monkeypatch.setattr(token_count, "_mantle_count", lambda *a: fake.mantle(*a))
    return fake


def test_sonnet_and_haiku_5_5_are_counted_through_opus_5_5(cap, dev_aws):
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, HAIKU, OPUS], "messages": COUNT_MSGS},
                    headers=auth())
    assert r.status_code == 200, r.text
    assert r.json()["input_tokens"] == {SONNET: 23, HAIKU: 23, OPUS: 23}
    assert r.json()["method"] == {SONNET: "bedrock_mantle_count_tokens_via_opus_5_5",
                                  HAIKU: "bedrock_mantle_count_tokens_via_opus_5_5",
                                  OPUS: "bedrock_mantle_count_tokens"}
    # Every AWS call names Opus 5.5 (runtime first, then mantle), never the sister-counted model.
    assert sorted(m for _, m, _ in dev_aws.runtime_calls) == ["anthropic." + OPUS] * 3
    assert [b["model"] for _, b in dev_aws.mantle_calls] == ["anthropic." + OPUS] * 3
    assert all(b["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Compare two plans."}]}]
               and b["system"] == "Be brief." for _, b in dev_aws.mantle_calls)


def test_a_sister_count_on_the_runtime_route_has_the_runtime_label(cap, counter):
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, HAIKU], "messages": COUNT_MSGS}, headers=auth())
    assert r.status_code == 200, r.text
    assert r.json()["method"] == {SONNET: "bedrock_count_tokens_via_opus_5_5",
                                  HAIKU: "bedrock_count_tokens_via_opus_5_5"}
    assert [m for _, m, _ in counter.runtime_calls] == ["anthropic." + OPUS] * 2 and counter.mantle_calls == []


@pytest.mark.parametrize("mantle_exc", [
    RuntimeError("mantle down"),
    token_count.CountUnavailable("bedrock-mantle count_tokens answered HTTP 403"),
])
def test_a_failed_opus_5_5_count_makes_both_sister_models_fail_closed(cap, up, dev_aws, mantle_exc):
    rt, pub = cap
    dev_aws.mantle_exc = mantle_exc
    for models in ([SONNET, HAIKU], [SONNET, "gpt-6-astra"], [HAIKU, "gpt-6-astra"]):
        r = client.post("/v1/chat/panel/count", json={"models": models, "messages": COUNT_MSGS}, headers=auth())
        assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable", models
    tok = ptoken(panel=grant(models=[SONNET, HAIKU]))
    r = client.post("/v1/chat/panel", json=pbody(models=[SONNET, HAIKU]), headers=auth(tok))
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable"
    assert up.calls == [] and pub.events == []


def test_without_count_with_a_model_with_no_count_route_still_fails_closed(cap, dev_aws, monkeypatch):
    monkeypatch.setattr(catalog.resolve(SONNET), "count_with", None)
    r = client.post("/v1/chat/panel/count", json={"models": [SONNET, OPUS], "messages": COUNT_MSGS}, headers=auth())
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable"


@pytest.mark.parametrize("sister", ["no-such-model", "gpt-6-astra", HAIKU, SONNET])
def test_a_bad_sister_is_refused(monkeypatch, sister):
    # missing; not Claude on Bedrock; itself counted through a sister; the model itself
    monkeypatch.setattr(catalog.resolve(SONNET), "count_with", sister)
    with pytest.raises(token_count.CountUnavailable):
        token_count.count_one(catalog.resolve(SONNET), COUNT_MSGS, "us-east-1",
                              runtime_count=lambda *a: 1, mantle_count=lambda *a: 1)


def test_every_count_with_names_a_directly_countable_claude_model():
    sisters = {e.public_id: e.count_with for e in catalog.CATALOG if e.count_with}
    assert sisters == {SONNET: OPUS, HAIKU: OPUS, "claude-sonnet-5-6": OPUS}
    for model, sister in sisters.items():
        assert token_count.has_real_count(catalog.resolve(model))
        assert token_count.count_route(catalog.resolve(model)).public_id == sister


def test_foundation_id_and_estimate():
    assert token_count.foundation_id("us.anthropic.claude-sonnet-5-5") == "anthropic.claude-sonnet-5-5"
    assert token_count.foundation_id("global.anthropic.x") == "anthropic.x"
    assert token_count.foundation_id("anthropic.claude-haiku-4-5-20251001-v1:0") == "anthropic.claude-haiku-4-5-20251001-v1:0"
    msgs = [{"role": "user", "content": "abcd" * 100}]
    chars = len('[{"role":"user","content":"' + "abcd" * 100 + '"}]')
    assert token_count.estimate_tokens(msgs) == -(-(-(-chars // 4)) * 5 // 4) + 1000


def test_real_count_models_are_claude_on_bedrock_and_gemini_on_vertex():
    real = [e for e in catalog.CATALOG if token_count.has_real_count(e)]
    claude = [e for e in real if e.backend == "bedrock"]
    assert claude and all(e.public_id.startswith("claude-") for e in claude)
    # Gemini on Vertex AI has its own count route (tests/test_vertex.py).
    assert {e.backend for e in real} == {"bedrock", "vertex"}
    assert all(e.public_id.startswith("gemini-") for e in real if e.backend == "vertex")


def test_the_anthropic_route_takes_text_only():
    with pytest.raises(token_count.CountUnavailable):
        token_count.anthropic_count_body("m", {"messages": [{"role": "user", "content": [{"image": {}}]}]})


def test_count_cache_expires():
    now = [0.0]
    c = token_count.CountCache(ttl=10, clock=lambda: now[0])
    c.put(token_count.TokenCount("m", 5, "estimate"), MSGS)
    assert c.get("m", MSGS).input_tokens == 5 and c.get("m", [{"role": "user", "content": "other"}]) is None
    now[0] = 11
    assert c.get("m", MSGS) is None


# ---- reasoning_effort (the thinking level that the user sets) -------------------------

def effort_of(up, public):
    (kw,) = [k for k in up.seen if k["modelId"].endswith(public)]
    return (kw.get("additionalModelRequestFields") or {}).get("output_config", {}).get("effort")


def test_a_panel_takes_one_level_for_each_model(cap, up):
    r = client.post("/v1/chat/panel", json=pbody(reasoning_effort={SONNET: "low"}), headers=auth(ptoken()))
    assert r.status_code == 200, r.text
    assert effort_of(up, SONNET) == "low"
    assert effort_of(up, OPUS) == "high"            # not named: the balanced profile


def test_a_panel_takes_one_level_for_all_models(cap, up):
    r = client.post("/v1/chat/panel", json=pbody(reasoning_effort="low"), headers=auth(ptoken()))
    assert r.status_code == 200, r.text
    assert effort_of(up, SONNET) == "low" and effort_of(up, OPUS) == "low"


@pytest.mark.parametrize("value,code", [
    ({SONNET: "bogus"}, "unsupported_reasoning_effort"),
    ("bogus", "unsupported_reasoning_effort"),
    ({HAIKU: "low"}, "bad_request"),               # not a model of this panel
    ({SONNET: 3}, "bad_request"),
    (["low"], "bad_request"),
])
def test_a_bad_panel_level_is_refused_before_the_token_is_used(cap, up, value, code):
    tok = ptoken()
    r = client.post("/v1/chat/panel", json=pbody(reasoning_effort=value), headers=auth(tok))
    assert r.status_code == 400 and r.json()["error"]["code"] == code, r.text
    assert up.calls == []
    # The panel token is still good.
    assert client.post("/v1/chat/panel", json=pbody(), headers=auth(tok)).status_code == 200
