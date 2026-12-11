"""GEN-016: retention-class routing (retention.py; design GEN-014 sections 3 and 5).

Classes zero < delinked < contribute. With RETENTION_CLASS_ENFORCE on, a call to
a model above the caller's class is refused before any upstream call, and
/v1/models lists only the allowed models. With it off, nothing changes.
No network: Bedrock is a fake boto client, mantle.complete is patched.
"""
import json
import time
import uuid

import pytest
from botocore.credentials import Credentials
from fastapi.testclient import TestClient

from oasis_generation import bedrock, capability, catalog, main, mantle, retention, token_count
from oasis_generation.config import Settings, get_settings

from test_browser_stream import (BEDROCK_EVENTS, ISS, FakeBedrock, auth, body, cap, client,  # noqa: F401
                                 frames, token)
from test_panel import FakeCounter, ByModel, pbody, ptoken, grant  # noqa: F401

PROJECTS = {"delinked": {"us-east-1": "proj_delinked"}, "contribute": {"us-east-1": "proj_contribute"}}


def _err(r):
    return r.status_code, r.json()["error"]["code"]


def _detail(r):
    return r.status_code, r.json()["detail"]["code"]


@pytest.fixture
def enforce(monkeypatch):
    """Turn enforcement on (prod shape). Mantle projects configured for us-east-1."""
    monkeypatch.setenv("RETENTION_CLASS_ENFORCE", "true")
    monkeypatch.setenv("BEDROCK_ACCOUNT_MODE", "none")
    monkeypatch.setenv("MANTLE_PROJECTS_JSON", json.dumps(PROJECTS))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def mantle_calls(monkeypatch):
    """Patch mantle.complete; record the project of each call."""
    calls = []

    async def fake_complete(model_id, body, region, public_id, defaults=None, project=None):
        calls.append({"model_id": model_id, "region": region, "project": project})
        return {"id": "c", "object": "chat.completion", "created": 0, "model": public_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"},
                             "finish_reason": "stop", "upstream_stop_reason": "completed"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
                          "prompt_tokens_details": {"cached_tokens": 0}}}

    monkeypatch.setattr(mantle, "complete", fake_complete)
    return calls


@pytest.fixture
def fake_bedrock(monkeypatch):
    fake = FakeBedrock(BEDROCK_EVENTS)
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    return fake


# ---- the `rc` claim ---------------------------------------------------------------

@pytest.mark.parametrize("claims, want", [
    ({}, "zero"),
    (None, "zero"),
    ({"rc": "zero"}, "zero"),
    ({"rc": "delinked"}, "delinked"),
    ({"rc": "contribute"}, "contribute"),
    ({"rc": "Contribute"}, "zero"),
    ({"rc": "linked"}, "zero"),
    ({"rc": 2}, "zero"),
    ({"rc": ["contribute"]}, "zero"),
    ({"rc": None}, "zero"),
])
def test_rc_claim_absent_or_unknown_is_zero(claims, want):
    assert capability.retention_class(claims) == want
    assert retention.claim_class(claims) == want


def test_rc_is_optional_and_never_refuses_a_token():
    assert "rc" not in capability.REQUIRED
    from test_browser_stream import JWKS
    now = int(time.time())
    for rc in (None, "contribute", "bogus", 7):
        over = {} if rc is None else {"rc": rc}
        r = capability.verify(token(**over), JWKS, now, issuer=ISS)
        assert r.ok, (rc, r.reason)


# ---- service-token classes -----------------------------------------------------------

def test_service_token_classes_by_caller_name():
    s = Settings(service_token_classes="svc-a:delinked, svc-c:contribute,bad:linked,:zero,noclass")
    assert retention.service_class(s, "svc-a") == "delinked"
    assert retention.service_class(s, "svc-c") == "contribute"
    assert retention.service_class(s, "bad") == "zero"         # unknown class dropped
    assert retention.service_class(s, "other") == "zero"       # not named = zero
    assert retention.service_class(s, None) == "zero"
    assert retention.service_class(Settings(), "svc-a") == "zero"


# ---- routes and the Mantle project ------------------------------------------------------

def _e(pid):
    return next(m for m in catalog.CATALOG if m.public_id == pid)


def test_converse_route_follows_the_account_mode():
    none = Settings(bedrock_account_mode="none")
    default = Settings(bedrock_account_mode="default")
    assert retention.route(_e("claude-opus-5-5"), none).ok
    assert not retention.route(_e("gpt-6-astra"), none).ok          # delinked on Converse
    assert retention.route(_e("gpt-6-astra"), default).ok
    contribute = _e("claude-opus-5-5").model_copy(update={"min_class": "contribute"})
    assert not retention.route(contribute, default).ok              # no Converse route at all
    assert Settings().bedrock_account_mode == "none"                 # default fails closed


def test_mantle_project_is_chosen_by_the_model_class():
    s = Settings(mantle_projects_json=json.dumps(PROJECTS))
    sol = _e("gpt-5.6-sol")
    assert retention.mantle_project(sol, s) == "proj_delinked"
    assert retention.mantle_project(sol, s, "us-west-2") is None     # no project for the region
    assert not retention.route(sol, s, "us-west-2").ok
    zero = sol.model_copy(update={"min_class": "zero"})
    assert retention.mantle_project(zero, s) is None                 # zero sends no project
    assert retention.route(zero, Settings()).ok
    assert not retention.route(sol, Settings()).ok                   # default {} = no route
    assert retention.mantle_project(_e("claude-opus-5-5"), s) is None  # not a Mantle model


@pytest.mark.parametrize("raw", ["not json", "[1,2]", '{"delinked": "proj"}', '{"delinked": {"us-east-1": 5}}'])
def test_bad_mantle_projects_json_gives_no_project(raw):
    assert retention.parse_mantle_projects(raw) == {}
    assert not retention.route(_e("gpt-5.6-sol"), Settings(mantle_projects_json=raw)).ok


def test_zero_entry_in_mantle_projects_is_ignored():
    assert retention.parse_mantle_projects('{"zero": {"us-east-1": "p"}}') == {}


def test_signed_mantle_request_carries_the_project_header(monkeypatch):
    class _S:
        def get_credentials(self):
            return Credentials("AKIDEXAMPLE", "secret")

    monkeypatch.setattr(mantle, "_session", lambda: _S())
    h = mantle._sign(mantle._endpoint("us-east-1"), "{}", "us-east-1", "proj_delinked")
    assert h["OpenAI-Project"] == "proj_delinked"
    assert "openai-project" in h["Authorization"]                     # signed, not added after
    h0 = mantle._sign(mantle._endpoint("us-east-1"), "{}", "us-east-1")
    assert "OpenAI-Project" not in h0


def test_complete_sends_the_project_header(monkeypatch):
    import asyncio

    import httpx

    seen = {}

    class _S:
        def get_credentials(self):
            return Credentials("AKIDEXAMPLE", "secret")

    def handler(req):
        seen["project"] = req.headers.get("openai-project")
        return httpx.Response(200, json={"output": [], "status": "completed", "usage": {}})

    monkeypatch.setattr(mantle, "_session", lambda: _S())
    real = httpx.AsyncClient
    monkeypatch.setattr(mantle.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    asyncio.run(mantle.complete("openai.gpt-5.6-sol", {"messages": []}, "us-east-1", "gpt-5.6-sol",
                                project="proj_delinked"))
    assert seen["project"] == "proj_delinked"
    asyncio.run(mantle.complete("openai.gpt-5.6-sol", {"messages": []}, "us-east-1", "gpt-5.6-sol"))
    assert seen["project"] is None


# ---- capability routes: /v1/chat/stream ------------------------------------------------------

def test_stream_class_not_allowed(cap, enforce, mantle_calls):
    r = client.post("/v1/chat/stream", json=body("gpt-5.6-sol"), headers=auth())
    assert _err(r) == (403, "class_not_allowed")
    err = r.json()["error"]
    assert err["required_class"] == "delinked" and err["class"] == "zero"
    assert mantle_calls == []


def test_stream_class_unknown(cap, enforce, fake_bedrock):
    r = client.post("/v1/chat/stream", json=body("glm-5"), headers=auth(token(rc="contribute")))
    assert _err(r) == (403, "class_unknown")
    assert fake_bedrock.seen is None


def test_stream_route_unconfigured_converse_gpt(cap, enforce, fake_bedrock):
    # gpt-6-astra is delinked on Converse; account mode none -> no route.
    r = client.post("/v1/chat/stream", json=body("gpt-6-astra"), headers=auth(token(rc="delinked")))
    assert _err(r) == (503, "class_route_unconfigured")
    assert r.json()["error"]["required_class"] == "delinked"
    assert fake_bedrock.seen is None


def test_stream_route_unconfigured_missing_mantle_project(cap, enforce, monkeypatch, mantle_calls):
    monkeypatch.setenv("MANTLE_PROJECTS_JSON", "{}")
    get_settings.cache_clear()
    r = client.post("/v1/chat/stream", json=body("gpt-5.6-sol"), headers=auth(token(rc="delinked")))
    assert _err(r) == (503, "class_route_unconfigured")
    assert mantle_calls == []


def test_stream_delinked_user_gets_gpt_through_the_delinked_project(cap, enforce, mantle_calls):
    r = client.post("/v1/chat/stream", json=body("gpt-5.6-sol"), headers=auth(token(rc="delinked")))
    assert r.status_code == 200, r.text
    assert [c["project"] for c in mantle_calls] == ["proj_delinked"]


def test_stream_contribute_user_still_uses_the_model_class_project(cap, enforce, mantle_calls):
    # The project follows the MODEL's class, never the looser class of the user.
    r = client.post("/v1/chat/stream", json=body("gpt-5.6-sol"), headers=auth(token(rc="contribute")))
    assert r.status_code == 200, r.text
    assert [c["project"] for c in mantle_calls] == ["proj_delinked"]


def test_stream_zero_user_gets_zero_claude(cap, enforce, fake_bedrock):
    r = client.post("/v1/chat/stream", json=body("claude-opus-5-5"), headers=auth())
    assert r.status_code == 200, r.text
    assert fake_bedrock.seen["modelId"] == "us.anthropic.claude-opus-5-5"


def test_usage_log_line_carries_rc(cap, enforce, fake_bedrock, capsys):
    r = client.post("/v1/chat/stream", json=body("claude-opus-5-5"), headers=auth(token(rc="delinked")))
    assert r.status_code == 200
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("OASIS_USAGE ")]
    (rec,) = [json.loads(ln[len("OASIS_USAGE "):]) for ln in lines]
    assert rec["rc"] == "delinked"
    assert "hi" not in json.dumps(rec)                                   # still no prompt text


# ---- capability routes: /v1/models -----------------------------------------------------------

def _ids(r):
    return {m["id"]: m for m in r.json()["data"]}


def test_models_lists_only_allowed_for_the_class(cap, enforce):
    zero = _ids(client.get("/v1/models", headers=auth()))
    assert "claude-opus-5-5" in zero and "gemma-4-12b-coder" in zero
    for locked in ("gpt-5.6-sol", "gpt-6-astra", "glm-5", "nova-micro", "claude-sonnet-5-5"):
        assert locked not in zero
    assert not any("locked" in m for m in zero.values())
    assert zero["claude-opus-5-5"]["min_class"] == "zero"
    assert zero["claude-opus-5-5"]["capabilities"]["min_class"] == "zero"   # existing field kept

    delinked = _ids(client.get("/v1/models", headers=auth(token(rc="delinked"))))
    assert "gpt-5.6-sol" in delinked and "gpt-6-astra" not in delinked     # no Converse route


def test_models_include_locked(cap, enforce):
    r = client.get("/v1/models?include_locked=true", headers=auth())
    data = _ids(r)
    assert data["gpt-5.6-sol"]["locked"] is True
    assert data["gpt-5.6-sol"]["locked_reason"] == "class"
    assert data["gpt-5.6-sol"]["min_class"] == "delinked"
    assert data["glm-5"]["locked_reason"] == "class_unknown" and data["glm-5"]["min_class"] is None
    assert "locked" not in data["claude-opus-5-5"]
    d2 = _ids(client.get("/v1/models?include_locked=true", headers=auth(token(rc="delinked"))))
    assert d2["gpt-6-astra"]["locked_reason"] == "route_unconfigured"
    assert "locked" not in d2["gpt-5.6-sol"]


# ---- the model panel: every model checked before any call ------------------------------------

@pytest.fixture
def counter(monkeypatch):
    fake = FakeCounter()
    monkeypatch.setattr(token_count, "_runtime_count", lambda *a: fake.runtime(*a))
    monkeypatch.setattr(token_count, "_mantle_count", lambda *a: fake.mantle(*a))
    return fake


@pytest.fixture
def up(monkeypatch):
    fake = ByModel()
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    return fake


def test_panel_refuses_before_any_call(cap, enforce, up, counter, mantle_calls):
    models = ("claude-opus-5-5", "gpt-5.6-sol")
    r = client.post("/v1/chat/panel", json=pbody(models), headers=auth(ptoken(panel=grant(models))))
    assert _err(r) == (403, "class_not_allowed")
    assert r.json()["error"]["model"] == "gpt-5.6-sol"
    assert up.calls == [] and mantle_calls == []
    assert counter.runtime_calls == [] and counter.mantle_calls == []


def test_panel_count_refuses_an_unclassified_model(cap, enforce, counter):
    r = client.post("/v1/chat/panel/count", json={"models": ["claude-opus-5-5", "glm-5"],
                                                  "messages": [{"role": "user", "content": "x"}]},
                    headers=auth())
    assert _err(r) == (403, "class_unknown")
    assert counter.runtime_calls == [] and counter.mantle_calls == []


# ---- service routes: /v1/chat/completions and /v1/models ----------------------------------------

svc = TestClient(main.app)


@pytest.fixture
def service(monkeypatch, tmp_path, enforce):
    monkeypatch.setenv("OASIS_GENERATION_SERVICE_TOKENS", "svc-a:tok-a,svc-b:tok-b")
    monkeypatch.setenv("SERVICE_TOKEN_CLASSES", "svc-a:delinked")
    monkeypatch.setattr(main, "USAGE_LOG", str(tmp_path / "usage.jsonl"))
    get_settings.cache_clear()
    yield tmp_path / "usage.jsonl"
    get_settings.cache_clear()


def _post(model, tok):
    return svc.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "x"}]},
                    headers={"Authorization": f"Bearer {tok}"})


def test_service_refusal_codes(service, mantle_calls, fake_bedrock):
    assert _detail(_post("gpt-5.6-sol", "tok-b")) == (403, "class_not_allowed")
    assert _detail(_post("nova-micro", "tok-a")) == (403, "class_unknown")
    assert _detail(_post("gpt-6.1-sol", "tok-a")) == (503, "class_route_unconfigured")
    assert mantle_calls == [] and fake_bedrock.seen is None
    r = _post("gpt-5.6-sol", "tok-a")
    assert r.status_code == 200, r.text
    assert [c["project"] for c in mantle_calls] == ["proj_delinked"]


def test_service_ledger_row_carries_rc(service, mantle_calls):
    assert _post("gpt-5.6-sol", "tok-a").status_code == 200
    rows = [json.loads(ln) for ln in service.read_text().splitlines()]
    assert rows[-1]["rc"] == "delinked" and rows[-1]["client"] == "svc-a"


def test_service_models_filtered(service):
    h = {"Authorization": "Bearer tok-b"}
    ids = {m["id"] for m in svc.get("/v1/models", headers=h).json()["data"]}
    assert "gpt-5.6-sol" not in ids and "claude-opus-5-5" in ids
    ids = {m["id"] for m in svc.get("/v1/models", headers={"Authorization": "Bearer tok-a"}).json()["data"]}
    assert "gpt-5.6-sol" in ids


# ---- enforcement off: behaviour unchanged ----------------------------------------------------

def test_enforce_off_by_default():
    s = Settings()
    assert s.retention_class_enforce is False
    assert retention.check(_e("glm-5"), "zero", s) is None
    assert retention.check(_e("gpt-6-astra"), "zero", s) is None


def test_enforce_off_serves_every_model_and_lists_all(cap, mantle_calls, fake_bedrock):
    r = client.post("/v1/chat/stream", json=body("gpt-5.6-sol"), headers=auth())
    assert r.status_code == 200, r.text
    assert [c["project"] for c in mantle_calls] == [None]      # no projects configured: no header
    r = client.post("/v1/chat/stream", json=body("gpt-6-astra"), headers=auth())
    assert r.status_code == 200
    data = _ids(client.get("/v1/models?include_locked=true", headers=auth()))
    assert {"gpt-5.6-sol", "gpt-6-astra", "glm-5", "nova-micro"} <= set(data)
    assert not any("locked" in m for m in data.values())


def test_enforce_off_service_path_unchanged(monkeypatch, mantle_calls):
    class _Converse:
        def converse(self, **kw):
            return {"output": {"message": {"role": "assistant", "content": [{"text": "pong"}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}

    monkeypatch.setattr(bedrock, "_client", lambda region: _Converse())
    monkeypatch.delenv("RETENTION_CLASS_ENFORCE", raising=False)
    get_settings.cache_clear()
    assert _post("gpt-5.6-sol", "any").status_code == 200       # no tokens set: auth disabled
    assert _post("nova-micro", "any").status_code == 200
    get_settings.cache_clear()


# ---- catalog classes ------------------------------------------------------------------------

EXPECTED = {
    # Mantle list of models that allow `none` (GEN-014 section 2).
    "claude-opus-4-7": "zero", "claude-opus-4-8": "zero", "claude-opus-5": "zero",
    "claude-opus-5-5": "zero", "claude-sonnet-5": "zero", "claude-haiku-4-5": "zero",
    # No source that they allow `none`: unclassified until a prod probe.
    "claude-sonnet-5-5": None, "claude-haiku-5-5": None, "claude-sonnet-4-6": None,
    # GPT-5.6 / 6 / 6.1: lowest mode `default`.
    "gpt-5.6-sol": "delinked", "gpt-5.6-luna": "delinked", "gpt-5.6-terra": "delinked",
    "gpt-6-astra": "delinked", "gpt-6.1-sol": "delinked",
    # Not on the Mantle list.
    "glm-5": None, "nova-2-lite": None, "nova-micro": None,
    # Gemini on Vertex (GEN-014 section 7.3, no Cloud Master Agreement).
    "gemini-3.8-flash": "delinked", "gemini-3.5-flash-lite": "delinked", "gemini-4-hydrogen": "delinked",
    "gemini-4-neon": "delinked", "gemini-4-carbon": "delinked",
    # Own runner (GEN-014 section 3).
    "gemma-4-12b-coder": "zero", "gemma-4-12b-agentic": "zero",
}


def test_every_enabled_entry_has_the_reviewed_class():
    enabled = {m.public_id: m.min_class for m in catalog.CATALOG if m.enabled}
    assert enabled == EXPECTED


def test_gpt_6_stays_on_converse():
    assert _e("gpt-6-astra").backend == "bedrock" and _e("gpt-6.1-sol").backend == "bedrock"
