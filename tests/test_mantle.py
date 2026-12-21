"""Bedrock-mantle backend: OpenAI <-> Responses API translation (GPT-5.6-sol).

No network — pure translation. Response shapes mirror the live probe run
2026-07-24 against the bedrock-mantle endpoint.
"""

from oasis_generation import catalog, mantle


def _inf(public_id: str):
    return next(m for m in catalog.CATALOG if m.public_id == public_id).inference


def test_openai_to_responses_translation():
    body = {
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ]
    }
    p = mantle.openai_to_responses("openai.gpt-5.6-sol", body, _inf("gpt-5.6-sol"))
    assert p["model"] == "openai.gpt-5.6-sol"
    assert p["instructions"] == "be terse"
    assert p["store"] is False  # privacy: prompts not persisted
    # input items carry the right role + part type (input_text vs output_text)
    assert [(i["role"], i["content"][0]["type"], i["content"][0]["text"]) for i in p["input"]] == [
        ("user", "input_text", "hi"),
        ("assistant", "output_text", "hello"),
        ("user", "input_text", "bye"),
    ]
    # balanced default profile -> effort medium, verbosity medium, max 16000
    assert p["reasoning"] == {"effort": "medium"}
    assert p["text"] == {"verbosity": "medium"}
    assert p["max_output_tokens"] == 16000
    # gpt-5.6-sol rejects temperature -> never forwarded even if the caller sends it
    p_temp = mantle.openai_to_responses(
        "m", {"messages": [{"role": "user", "content": "x"}], "temperature": 0.7}, _inf("gpt-5.6-sol")
    )
    assert "temperature" not in p_temp


def test_profile_and_effort_override():
    inf = _inf("gpt-5.6-sol")
    deep = mantle.openai_to_responses("m", {"messages": [{"role": "user", "content": "x"}], "profile": "deep"}, inf)
    assert deep["reasoning"] == {"effort": "high"}
    assert deep["text"] == {"verbosity": "high"}
    assert deep["max_output_tokens"] == 32000
    # reasoning_effort override maps onto the Responses ladder (max -> xhigh)
    over = mantle.openai_to_responses(
        "m", {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "max"}, inf
    )
    assert over["reasoning"] == {"effort": "xhigh"}


def test_responses_effort_mapping():
    assert mantle._responses_effort("minimal") == "low"  # openai wire has no 'minimal' here
    assert mantle._responses_effort("max") == "xhigh"
    assert mantle._responses_effort("high") == "high"
    assert mantle._responses_effort("bogus") == "medium"
    assert mantle._responses_effort(None) is None


def test_responses_to_openai_shape():
    resp = {
        "output": [
            {"type": "reasoning", "content": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "42"}]},
        ],
        "status": "completed",
        "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
    }
    out = mantle.responses_to_openai(resp, "gpt-5.6-sol", "chatcmpl-x", 1234)
    assert out["object"] == "chat.completion"
    assert out["model"] == "gpt-5.6-sol"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "42"}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25,
                            "prompt_tokens_details": {"cached_tokens": 0}}


def test_responses_usage_carries_cached_share():
    resp = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        "status": "completed",
        "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 900},
                  "output_tokens": 5, "total_tokens": 1005},
    }
    usage = mantle.responses_to_openai(resp, "m", "id", 0)["usage"]
    assert usage["prompt_tokens"] == 1000  # Responses input already includes cached
    assert usage["prompt_tokens_details"] == {"cached_tokens": 900}


def _stream_frames(monkeypatch, body):
    import asyncio
    import json

    async def fake_complete(model_id, body, region, public_id, defaults=None):
        return mantle.responses_to_openai({
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}],
            "status": "completed",
            "usage": {"input_tokens": 50, "output_tokens": 2, "total_tokens": 52},
        }, public_id, "chatcmpl-x", 0)

    monkeypatch.setattr(mantle, "complete", fake_complete)

    async def collect():
        return [c async for c in mantle.stream("m", body, "us-east-1", "gpt-5.6-sol")]

    frames = []
    for c in asyncio.run(collect()):
        line = c.decode().strip()[len("data: "):]
        if line != "[DONE]":
            frames.append(json.loads(line))
    return frames


def test_stream_sends_usage_when_asked(monkeypatch):
    body = {"messages": [{"role": "user", "content": "x"}], "stream": True,
            "stream_options": {"include_usage": True}}
    frames = _stream_frames(monkeypatch, body)
    assert frames[-1]["usage"]["prompt_tokens"] == 50


def test_stream_omits_usage_when_not_asked(monkeypatch):
    frames = _stream_frames(monkeypatch, {"messages": [{"role": "user", "content": "x"}], "stream": True})
    assert not any("usage" in f for f in frames)


def test_incomplete_maps_to_length():
    resp = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "partial"}]}],
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {},
    }
    out = mantle.responses_to_openai(resp, "m", "id", 0)
    assert out["choices"][0]["finish_reason"] == "length"


def test_no_user_content_gives_empty_string_input():
    p = mantle.openai_to_responses("m", {"messages": [{"role": "system", "content": "sys only"}]}, _inf("gpt-5.6-sol"))
    assert p["input"] == ""
    assert p["instructions"] == "sys only"


# ---- tools ------------------------------------------------------------------


def test_tools_translate_to_flat_responses_schema():
    body = {
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Look up weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        "tool_choice": "required",
    }
    p = mantle.openai_to_responses("m", body, _inf("gpt-5.6-sol"))
    # Responses tools are FLAT: {type, name, description, parameters} (no nested "function").
    assert p["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Look up weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    assert p["tool_choice"] == "required"


def test_tool_choice_named_and_none():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    named = mantle.openai_to_responses(
        "m",
        {"messages": [{"role": "user", "content": "x"}], "tools": tools,
         "tool_choice": {"type": "function", "function": {"name": "f"}}},
        None,
    )
    assert named["tool_choice"] == {"type": "function", "name": "f"}
    # tool_choice "none" drops tools entirely.
    off = mantle.openai_to_responses(
        "m", {"messages": [{"role": "user", "content": "x"}], "tools": tools, "tool_choice": "none"}, None
    )
    assert "tools" not in off


def test_assistant_tool_calls_and_tool_result_roundtrip_to_responses():
    body = {
        "messages": [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18C sunny"},
        ]
    }
    items = mantle.openai_to_responses("m", body, None)["input"]
    assert items[0] == {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": "weather in Paris?"}]}
    assert items[1] == {"type": "function_call", "call_id": "call_1",
                        "name": "get_weather", "arguments": '{"city":"Paris"}'}
    assert items[2] == {"type": "function_call_output", "call_id": "call_1", "output": "18C sunny"}


def test_response_function_call_becomes_openai_tool_calls():
    resp = {
        "output": [
            {"type": "function_call", "call_id": "call_9", "id": "fc_1",
             "name": "get_weather", "arguments": '{"city":"Paris"}', "status": "completed"}
        ],
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
    }
    out = mantle.responses_to_openai(resp, "gpt-5.6-sol", "id", 0)
    msg = out["choices"][0]["message"]
    assert msg["content"] is None  # pure tool-call turn
    assert msg["tool_calls"] == [
        {"id": "call_9", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
    ]
    assert out["choices"][0]["finish_reason"] == "tool_calls"


# ---- images -----------------------------------------------------------------


def test_image_url_content_becomes_input_image():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
    }
    items = mantle.openai_to_responses("m", body, _inf("gpt-5.6-sol"))["input"]
    assert items[0]["content"] == [
        {"type": "input_text", "text": "what is this?"},
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
    ]


# ---- complete(): the upstream call is a Responses stream (60 s idle close) -------------------

import asyncio  # noqa: E402
import json  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402
from botocore.credentials import Credentials  # noqa: E402

_FINAL = {
    "status": "completed",
    "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "ANSWER: 7"}]},
    ],
    "usage": {"input_tokens": 11, "output_tokens": 222, "total_tokens": 233},
}


def _sse_body(*events) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def _run_complete(monkeypatch, handler):
    seen = {}

    class _S:
        def get_credentials(self):
            return Credentials("AKIDEXAMPLE", "secret")

    def wrapped(req):
        seen["payload"] = json.loads(req.content)
        return handler(req)

    monkeypatch.setattr(mantle, "_session", lambda: _S())
    real = httpx.AsyncClient
    monkeypatch.setattr(mantle.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(wrapped), **kw))
    out = asyncio.run(mantle.complete(
        "openai.gpt-6.2-sol", {"messages": [{"role": "user", "content": "x"}]},
        "us-east-1", "gpt-6.2-sol"))
    return out, seen


def test_complete_asks_for_a_stream_and_reads_the_final_event(monkeypatch):
    def handler(req):
        body = _sse_body(
            {"type": "response.created", "response": {"status": "in_progress"}},
            {"type": "response.output_item.added", "item": {"type": "reasoning"}},
            {"type": "response.output_text.delta", "delta": "ANSWER: 7"},
            {"type": "response.completed", "response": _FINAL},
        )
        return httpx.Response(200, content=body, headers={
            "content-type": "text/event-stream", "x-amzn-requestid": "rid-1"})

    out, seen = _run_complete(monkeypatch, handler)
    assert seen["payload"]["stream"] is True
    choice = out["choices"][0]
    assert choice["message"]["content"] == "ANSWER: 7"
    assert choice["finish_reason"] == "stop"
    assert out["usage"]["completion_tokens"] == 222
    assert out["upstream_request_id"] == "rid-1"


def test_complete_incomplete_event_maps_to_length(monkeypatch):
    final = {**_FINAL, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}

    def handler(req):
        return httpx.Response(200, content=_sse_body({"type": "response.incomplete", "response": final}),
                              headers={"content-type": "text/event-stream"})

    out, _ = _run_complete(monkeypatch, handler)
    assert out["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("event", [
    {"type": "response.failed", "response": {"status": "failed", "error": {"code": "server_error"}}},
    {"type": "error", "code": "rate_limit", "message": "slow down"},
])
def test_complete_failed_stream_event_raises(monkeypatch, event):
    def handler(req):
        return httpx.Response(200, content=_sse_body(event), headers={"content-type": "text/event-stream"})

    with pytest.raises(RuntimeError, match=f"bedrock-mantle {event['type']}"):
        _run_complete(monkeypatch, handler)


def test_complete_stream_without_a_final_event_raises(monkeypatch):
    def handler(req):
        return httpx.Response(200, content=_sse_body({"type": "response.created", "response": {}}),
                              headers={"content-type": "text/event-stream"})

    with pytest.raises(RuntimeError, match="without a final event"):
        _run_complete(monkeypatch, handler)


def test_complete_accepts_a_plain_json_body(monkeypatch):
    out, _ = _run_complete(monkeypatch, lambda req: httpx.Response(200, json=_FINAL))
    assert out["choices"][0]["message"]["content"] == "ANSWER: 7"


def test_complete_http_error_still_raises(monkeypatch):
    def handler(req):
        return httpx.Response(401, json={"error": {"code": "access_denied"}})

    with pytest.raises(RuntimeError, match="bedrock-mantle 401"):
        _run_complete(monkeypatch, handler)
