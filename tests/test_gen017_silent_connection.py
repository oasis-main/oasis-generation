"""GEN-017: no silent connection on the path to an OpenAI-compatible upstream.

- a heartbeat (SSE comment line) on each streamed /v1/chat/completions answer;
- the gateway opens a stream to a runner also for a call that is not streamed;
- the upstream status is read before the caller gets a 200;
- a failed call gets a ledger row, for each backend.
"""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from oasis_generation import bedrock, browser_stream, main, mantle
from oasis_generation.config import get_settings

client = TestClient(main.app)
RUNNER_MODEL = "gemma-4-12b-agentic"
MSGS = [{"role": "user", "content": "hi"}]


def setup_function() -> None:
    get_settings.cache_clear()


@pytest.fixture
def ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "USAGE_LOG", str(tmp_path / "usage" / "requests.jsonl"))
    return lambda: [json.loads(line) for line in (tmp_path / "usage" / "requests.jsonl").read_text().splitlines()]


def _upstream(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(main.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def _chunk(delta, finish=None, **extra):
    return {"id": "u1", "object": "chat.completion.chunk", "created": 9, "model": "upstream-name",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


def _sse(*objs) -> bytes:
    return b"".join(b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs) + b"data: [DONE]\n\n"


TOOL_STREAM = b": ping\n\n" + _sse(
    _chunk({"role": "assistant"}),
    _chunk({"reasoning_content": "Think."}),
    _chunk({"content": "Hel"}), _chunk({"content": "lo"}),
    _chunk({"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "f", "arguments": ""}}]}),
    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}),
    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": " 1}"}}]}),
    _chunk({}, "tool_calls"),
    {"id": "u1", "object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4}},
)


# ---- heartbeat -------------------------------------------------------------------------------

def _run_keepalive(frame_safe):
    async def gen():
        yield b"data: {\"a\":"          # one event, cut in the middle
        await asyncio.sleep(0.08)
        yield b" 1}\n\n"               # the event ends here
        await asyncio.sleep(0.08)
        yield b"data: [DONE]\n\n"

    async def go():
        return [c async for c in browser_stream.with_keepalive(gen(), interval=0.03, frame_safe=frame_safe)]
    return asyncio.run(go())


def test_frame_safe_heartbeat_never_splits_an_event():
    out = _run_keepalive(True)
    first, second = out.index(b"data: {\"a\":"), out.index(b" 1}\n\n")
    assert second == first + 1                                   # no comment line inside the event
    assert browser_stream.KEEPALIVE_FRAME in out[second + 1:]    # a comment line after the event
    # The joined bytes are still valid SSE with the same two events.
    events = [e for e in b"".join(out).split(b"\n\n") if e and not e.startswith(b":")]
    assert events == [b'data: {"a": 1}', b"data: [DONE]"]


def test_default_heartbeat_is_unchanged():
    out = _run_keepalive(False)
    assert out[out.index(b"data: {\"a\":") + 1] == browser_stream.KEEPALIVE_FRAME


def test_streamed_completions_answer_has_the_heartbeat_wrapper(monkeypatch, ledger):
    seen = {}
    real = browser_stream.with_keepalive

    def spy(gen, *a, **kw):
        seen.update(kw)
        return real(gen, *a, **kw)

    monkeypatch.setattr(browser_stream, "with_keepalive", spy)
    _upstream(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/event-stream"},
                                                      content=TOOL_STREAM))
    resp = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "stream": True, "messages": MSGS})
    assert resp.status_code == 200 and seen == {"frame_safe": True}
    assert resp.headers["cache-control"] == "no-cache" and resp.headers["x-accel-buffering"] == "no"
    assert b'"content": "Hel"' in resp.content and resp.content.endswith(b"data: [DONE]\n\n")
    assert ledger()[-1]["status"] == 200 and ledger()[-1]["streamed"] is True


# ---- the gateway opens a stream to the runner ------------------------------------------------

def test_call_not_streamed_is_collected_from_an_upstream_stream(monkeypatch, ledger):
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=TOOL_STREAM)

    _upstream(monkeypatch, handler)
    resp = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "messages": MSGS})
    assert resp.status_code == 200
    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}
    out = resp.json()
    assert out["object"] == "chat.completion" and out["id"] == "u1" and out["created"] == 9
    assert out["model"] == RUNNER_MODEL                      # the public id, not the upstream name
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello" and msg["reasoning_content"] == "Think."
    assert msg["tool_calls"] == [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["usage"] == {"prompt_tokens": 11, "completion_tokens": 4}
    row = ledger()[-1]
    assert row["streamed"] is False and row["status"] == 200 and row["prompt_tokens"] == 11


def test_an_engine_that_answers_with_json_still_works(monkeypatch, ledger):
    _upstream(monkeypatch, lambda req: httpx.Response(200, json={
        "id": "j1", "object": "chat.completion", "model": "upstream-name",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "plain"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1}}))
    out = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "messages": MSGS}).json()
    assert out["choices"][0]["message"]["content"] == "plain" and out["model"] == RUNNER_MODEL


def test_a_request_with_two_choices_is_not_collected(monkeypatch, ledger):
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={"id": "j2", "choices": [], "usage": {}})

    _upstream(monkeypatch, handler)
    client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "messages": MSGS, "n": 2})
    assert "stream" not in sent[0]


# ---- upstream status and ledger rows for failed calls ----------------------------------------

@pytest.mark.parametrize("stream", [True, False])
def test_upstream_error_status_reaches_the_caller_and_the_ledger(monkeypatch, ledger, stream):
    _upstream(monkeypatch, lambda req: httpx.Response(503, json={"error": {"message": "model is loading"}}))
    resp = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "stream": stream, "messages": MSGS})
    assert resp.status_code == 503 and resp.json()["error"]["message"] == "model is loading"
    row = ledger()[-1]
    assert row["status"] == 503 and row["finish_reason"] == "error" and "model is loading" in row["error"]
    assert row["streamed"] is stream


def test_unreachable_runner_gets_a_ledger_row(monkeypatch, ledger):
    def down(req):
        raise httpx.ConnectError("refused")

    _upstream(monkeypatch, down)
    resp = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "messages": MSGS})
    assert resp.status_code == 502
    row = ledger()[-1]
    assert row["status"] == 502 and row["backend"] == "runner" and "ConnectError" in row["error"]


def test_error_frame_in_a_collected_stream_is_a_502(monkeypatch, ledger):
    _upstream(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "text/event-stream"},
        content=_sse(_chunk({"role": "assistant"}), _chunk({}, "stop", error="engine crashed"))))
    resp = client.post("/v1/chat/completions", json={"model": RUNNER_MODEL, "messages": MSGS})
    assert resp.status_code == 502 and "engine crashed" in resp.json()["detail"]
    assert ledger()[-1]["error"] == "engine crashed"


def test_bedrock_stream_failure_is_in_the_ledger(monkeypatch, ledger):
    class C:
        def converse_stream(self, **kw):
            raise RuntimeError("throttled by the provider")

    monkeypatch.setattr(bedrock, "_client", lambda region: C())
    resp = client.post("/v1/chat/completions", json={"model": "claude-sonnet-5", "stream": True, "messages": MSGS})
    assert resp.status_code == 200 and b"throttled by the provider" in resp.content
    row = ledger()[-1]
    assert row["status"] == 502 and row["finish_reason"] == "error" and row["stop_reason"] == "gateway_error"
    assert "RuntimeError: throttled by the provider" in row["error"]


def test_bedrock_failure_of_a_call_not_streamed_is_in_the_ledger(monkeypatch, ledger):
    class C:
        def converse_stream(self, **kw):
            raise RuntimeError("no credentials")

    monkeypatch.setattr(bedrock, "_client", lambda region: C())
    resp = client.post("/v1/chat/completions", json={"model": "claude-sonnet-5", "messages": MSGS})
    assert resp.status_code == 502
    row = ledger()[-1]
    assert row["status"] == 502 and row["streamed"] is False and "no credentials" in row["error"]


def test_a_stream_that_raises_after_the_200_is_in_the_ledger(monkeypatch, ledger):
    async def boom(*a, **kw):
        raise RuntimeError("signing failed")

    monkeypatch.setattr(mantle, "complete", boom)
    with pytest.raises(RuntimeError):
        client.post("/v1/chat/completions", json={"model": "gpt-5.6-sol", "stream": True, "messages": MSGS})
    row = ledger()[-1]
    assert row["backend"] == "bedrock_mantle" and row["status"] == 502
    assert row["finish_reason"] == "error" and "signing failed" in row["error"]
