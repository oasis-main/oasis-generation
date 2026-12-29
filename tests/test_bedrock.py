"""Bedrock backend: OpenAI <-> Converse translation + routing (GEN-003).

No network — the boto3 client is monkeypatched. Response shapes mirror the live
Converse smoke test run 2026-07-15 against oasis-dev.
"""

import json

from oasis_generation import bedrock, catalog


def _inference(public_id: str):
    """The catalog's inference policy for a model (ties these tests to the real
    per-model config so drift is caught)."""
    return next(m for m in catalog.CATALOG if m.public_id == public_id).inference


# ---- OpenAI -> Converse -----------------------------------------------------


def test_system_split_and_role_mapping():
    body = {
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ],
        "max_tokens": 32,
    }
    kw = bedrock.openai_to_converse(body)
    assert kw["system"] == [{"text": "be terse"}]
    assert [m["role"] for m in kw["messages"]] == ["user", "assistant", "user"]
    assert kw["inferenceConfig"]["maxTokens"] == 32


def test_consecutive_same_role_merged():
    body = {
        "messages": [
            {"role": "user", "content": "part 1"},
            {"role": "user", "content": "part 2"},
        ]
    }
    kw = bedrock.openai_to_converse(body)
    # Converse requires alternating roles; the two user turns collapse to one.
    assert len(kw["messages"]) == 1
    assert kw["messages"][0]["content"] == [{"text": "part 1"}, {"text": "part 2"}]
    # maxTokens defaulted when the caller omits it.
    assert kw["inferenceConfig"]["maxTokens"] == bedrock._DEFAULT_MAX_TOKENS


def test_tools_mapped_to_toolconfig():
    body = {
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Look up the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
    }
    kw = bedrock.openai_to_converse(body)
    spec = kw["toolConfig"]["tools"][0]["toolSpec"]
    assert spec["name"] == "get_weather"
    assert spec["description"] == "Look up the weather"
    # JSON Schema nests one level down under "json".
    assert spec["inputSchema"]["json"]["properties"] == {"city": {"type": "string"}}
    # "auto" (default) omits toolChoice for cross-model compatibility.
    assert "toolChoice" not in kw["toolConfig"]


def test_tool_choice_mappings():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    base_body = {"messages": [{"role": "user", "content": "x"}], "tools": tools}

    assert bedrock.openai_to_converse({**base_body, "tool_choice": "required"})[
        "toolConfig"
    ]["toolChoice"] == {"any": {}}

    named = bedrock.openai_to_converse(
        {**base_body, "tool_choice": {"type": "function", "function": {"name": "f"}}}
    )
    assert named["toolConfig"]["toolChoice"] == {"tool": {"name": "f"}}

    # "none" drops tools entirely -> no toolConfig at all.
    assert "toolConfig" not in bedrock.openai_to_converse({**base_body, "tool_choice": "none"})


def test_assistant_tool_calls_and_results_roundtrip():
    body = {
        "messages": [
            {"role": "user", "content": "check my inbox"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_thread", "arguments": '{"id":"42"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Reply from Brian"},
            {"role": "user", "content": "thanks"},
        ]
    }
    kw = bedrock.openai_to_converse(body)
    roles = [m["role"] for m in kw["messages"]]
    # assistant turn carries the toolUse; the tool result rides in a user turn,
    # and the trailing user "thanks" merges into that same user turn.
    assert roles == ["user", "assistant", "user"]

    assistant = kw["messages"][1]["content"]
    assert assistant == [
        {"toolUse": {"toolUseId": "call_1", "name": "get_thread", "input": {"id": "42"}}}
    ]

    tool_turn = kw["messages"][2]["content"]
    assert tool_turn[0]["toolResult"]["toolUseId"] == "call_1"
    assert tool_turn[0]["toolResult"]["content"] == [{"text": "Reply from Brian"}]
    assert tool_turn[1] == {"text": "thanks"}


def test_list_content_and_inference_params():
    body = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
        "temperature": 0.5,
        "top_p": 0.9,
        "stop": "END",
    }
    kw = bedrock.openai_to_converse(body)
    assert kw["messages"][0]["content"] == [{"text": "ab"}]
    assert kw["inferenceConfig"]["temperature"] == 0.5
    assert kw["inferenceConfig"]["topP"] == 0.9
    assert kw["inferenceConfig"]["stopSequences"] == ["END"]
    # Absent system when there are no system messages.
    assert "system" not in kw


# ---- Converse -> OpenAI -----------------------------------------------------

_CONVERSE_RESP = {
    "output": {"message": {"role": "assistant", "content": [{"text": "Hi! 👋"}]}},
    "stopReason": "max_tokens",
    "usage": {"inputTokens": 9, "outputTokens": 5, "totalTokens": 14,
              "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0},
}


def test_converse_to_openai_shape():
    out = bedrock.converse_to_openai(_CONVERSE_RESP, "claude-sonnet-5", "chatcmpl-x", 1234)
    assert out["object"] == "chat.completion"
    assert out["model"] == "claude-sonnet-5"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "Hi! 👋"}
    assert out["choices"][0]["finish_reason"] == "length"  # max_tokens -> length
    assert out["usage"]["prompt_tokens"] == 9
    assert out["usage"]["completion_tokens"] == 5


def test_usage_counts_cached_tokens_in_prompt_tokens():
    # OpenAI convention, which openclaw reads: prompt_tokens includes the cached
    # part and prompt_tokens_details.cached_tokens names it. Converse's
    # inputTokens excludes cache reads and writes.
    resp = {**_CONVERSE_RESP, "usage": {"inputTokens": 6, "outputTokens": 5, "totalTokens": 392739,
                                        "cacheReadInputTokens": 233612,
                                        "cacheWriteInputTokens": 159116}}
    usage = bedrock.converse_to_openai(resp, "claude-opus-5", "id", 0)["usage"]
    assert usage["prompt_tokens"] == 6 + 233612 + 159116
    assert usage["prompt_tokens_details"] == {"cached_tokens": 233612}
    assert usage["cache_read_input_tokens"] == 233612
    assert usage["cache_write_input_tokens"] == 159116


def test_reasoning_content_surfaced():
    resp = {
        "output": {"message": {"content": [
            {"reasoningContent": {"reasoningText": {"text": "thinking"}}},
            {"text": "answer"},
        ]}},
        "stopReason": "end_turn",
        "usage": {},
    }
    out = bedrock.converse_to_openai(resp, "glm-5", "id", 0)
    msg = out["choices"][0]["message"]
    assert msg["content"] == "answer"
    assert msg["reasoning_content"] == "thinking"
    assert out["choices"][0]["finish_reason"] == "stop"


def test_converse_to_openai_tool_calls():
    resp = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "tool_9", "name": "get_thread", "input": {"id": "42"}}}
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {},
    }
    out = bedrock.converse_to_openai(resp, "claude-opus-4-8", "id", 0)
    msg = out["choices"][0]["message"]
    # Pure tool-call turn: content null, one OpenAI-shaped tool_call.
    assert msg["content"] is None
    assert msg["tool_calls"] == [
        {
            "id": "tool_9",
            "type": "function",
            "function": {"name": "get_thread", "arguments": '{"id": "42"}'},
        }
    ]
    assert out["choices"][0]["finish_reason"] == "tool_calls"


# ---- streaming translation --------------------------------------------------


class _FakeStreamClient:
    """Mimics boto3 bedrock-runtime.converse_stream: a dict with a sync
    iterable under "stream"."""

    def __init__(self, events):
        self._events = events

    def converse_stream(self, **_kwargs):
        return {"stream": iter(self._events)}


async def _collect(agen):
    return [chunk async for chunk in agen]


def _parse_sse(chunks: list[bytes]) -> list:
    out = []
    for c in chunks:
        for line in c.decode().splitlines():
            if line.startswith("data: "):
                out.append(line[len("data: ") :])
    return out


def test_stream_emits_openai_chunks(monkeypatch):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": "Hel"}, "contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"text": "lo"}, "contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}}},
    ]
    monkeypatch.setattr(bedrock, "_client", lambda region: _FakeStreamClient(events))

    import asyncio

    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True,
            "stream_options": {"include_usage": True}}
    chunks = asyncio.run(_collect(bedrock.stream("m", body, "us-east-1", "glm-5")))
    datas = _parse_sse(chunks)
    assert datas[-1] == "[DONE]"
    texts = "".join(
        json.loads(d)["choices"][0]["delta"].get("content", "")
        for d in datas
        if d != "[DONE]"
    )
    assert texts == "Hello"
    # first frame opens the assistant role
    assert json.loads(datas[0])["choices"][0]["delta"] == {"role": "assistant"}
    # a usage frame is present because include_usage was requested
    assert any("usage" in json.loads(d) for d in datas if d != "[DONE]")


def test_stream_tool_calls(monkeypatch):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {
            "start": {"toolUse": {"toolUseId": "tool_1", "name": "get_thread"}},
            "contentBlockIndex": 0,
        }},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"id":'}}, "contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '"42"}'}}, "contentBlockIndex": 0}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    monkeypatch.setattr(bedrock, "_client", lambda region: _FakeStreamClient(events))

    import asyncio

    body = {"messages": [{"role": "user", "content": "check inbox"}], "stream": True}
    chunks = asyncio.run(_collect(bedrock.stream("m", body, "us-east-1", "claude-sonnet-5")))
    frames = [json.loads(d) for d in _parse_sse(chunks) if d != "[DONE]"]

    # Collect every tool_calls delta across the stream.
    tc_deltas = [
        tc
        for f in frames
        for tc in f["choices"][0]["delta"].get("tool_calls", [])
    ]
    # The opening frame carries index/id/name; deltas carry argument fragments.
    assert tc_deltas[0]["index"] == 0
    assert tc_deltas[0]["id"] == "tool_1"
    assert tc_deltas[0]["function"]["name"] == "get_thread"
    args = "".join(tc["function"].get("arguments", "") for tc in tc_deltas)
    assert args == '{"id":"42"}'
    # Terminal frame maps tool_use -> tool_calls.
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"


# ---- inference policy: thinking / effort / temperature (param unification) ---


def test_adaptive_claude_injects_thinking_and_strips_sampling():
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,  # must be dropped — opus-4-8 400s on it
        "top_p": 0.9,
    }
    kw = bedrock.openai_to_converse(body, _inference("claude-opus-4-8"))
    amrf = kw["additionalModelRequestFields"]
    assert amrf["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert amrf["output_config"] == {"effort": "high"}  # balanced default
    assert "temperature" not in kw["inferenceConfig"]
    assert "topP" not in kw["inferenceConfig"]
    assert kw["inferenceConfig"]["maxTokens"] == 16000  # balanced profile


def test_profile_deep_uses_top_effort_and_max_tokens():
    body = {"messages": [{"role": "user", "content": "hi"}], "profile": "deep"}
    opus = bedrock.openai_to_converse(body, _inference("claude-opus-4-8"))
    assert opus["additionalModelRequestFields"]["output_config"] == {"effort": "xhigh"}
    assert opus["inferenceConfig"]["maxTokens"] == 32000
    # Sonnet 5 caps deep effort at high.
    sonnet = bedrock.openai_to_converse(body, _inference("claude-sonnet-5"))
    assert sonnet["additionalModelRequestFields"]["output_config"] == {"effort": "high"}


def test_reasoning_effort_override_beats_profile_default():
    inf = _inference("claude-opus-4-8")
    low = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"}, inf
    )
    assert low["additionalModelRequestFields"]["output_config"] == {"effort": "low"}
    # OpenAI "minimal" maps to Anthropic "low".
    minimal = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "minimal"}, inf
    )
    assert minimal["additionalModelRequestFields"]["output_config"] == {"effort": "low"}


_HI = [{"role": "user", "content": "hi"}]
_OFF = {"type": "disabled"}


def test_thinking_off_with_effort_high_on_haiku_5_5():
    # model-select decider request: thinking off, effort high (Anthropic shape).
    kw = bedrock.openai_to_converse(
        {"messages": _HI, "thinking": _OFF, "output_config": {"effort": "high"}, "max_tokens": 256},
        _inference("claude-haiku-5-5"),
    )
    assert kw["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}
    assert kw["inferenceConfig"] == {"maxTokens": 256}  # sampling still stripped


def test_thinking_off_caps_effort_at_the_model_limit():
    # Haiku 5.5 400s on thinking off at xhigh/max, so the gateway lowers them to high.
    inf = _inference("claude-haiku-5-5")
    for asked in ("xhigh", "max"):
        kw = bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF, "reasoning_effort": asked}, inf)
        assert kw["additionalModelRequestFields"]["output_config"] == {"effort": "high"}
    low = bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF, "reasoning_effort": "low"}, inf)
    assert low["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
    # The deep profile (effort high on Haiku 5.5) is also within the limit.
    deep = bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF, "profile": "deep"}, inf)
    assert deep["additionalModelRequestFields"]["output_config"] == {"effort": "high"}


def test_thinking_off_is_ignored_where_the_model_rejects_it():
    # Opus 5.5 and Sonnet 5.5 400 on thinking disabled: keep adaptive thinking.
    for model in ("claude-opus-5-5", "claude-sonnet-5-5"):
        kw = bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF}, _inference(model))
        assert kw["additionalModelRequestFields"]["thinking"] == {"type": "adaptive", "display": "summarized"}
    # Native and legacy models get no injection either way.
    assert "additionalModelRequestFields" not in bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF}, _inference("glm-5"))
    assert "additionalModelRequestFields" not in bedrock.openai_to_converse({"messages": _HI, "thinking": _OFF})


def test_output_config_effort_is_read_and_reasoning_effort_wins():
    inf = _inference("claude-opus-4-8")
    kw = bedrock.openai_to_converse({"messages": _HI, "output_config": {"effort": "low"}}, inf)
    assert kw["additionalModelRequestFields"]["output_config"] == {"effort": "low"}
    both = bedrock.openai_to_converse(
        {"messages": _HI, "output_config": {"effort": "low"}, "reasoning_effort": "medium"}, inf
    )
    assert both["additionalModelRequestFields"]["output_config"] == {"effort": "medium"}


def test_haiku_5_5_default_request_is_unchanged():
    # No thinking field: adaptive thinking at the balanced profile, as before.
    kw = bedrock.openai_to_converse({"messages": _HI}, _inference("claude-haiku-5-5"))
    assert kw["additionalModelRequestFields"] == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    }


def test_explicit_max_tokens_overrides_profile():
    kw = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 500},
        _inference("claude-opus-4-8"),
    )
    assert kw["inferenceConfig"]["maxTokens"] == 500


def test_max_completion_tokens_overrides_profile():
    # openclaw's openai-completions transport sends this spelling, not max_tokens.
    kw = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 32000},
        _inference("claude-opus-4-8"),
    )
    assert kw["inferenceConfig"]["maxTokens"] == 32000


def test_native_model_injects_nothing_and_keeps_temperature():
    kw = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.3},
        _inference("glm-5"),
    )
    assert "additionalModelRequestFields" not in kw  # native thinking, no injection
    assert kw["inferenceConfig"]["temperature"] == 0.3  # glm-5 allows sampling
    assert kw["inferenceConfig"]["maxTokens"] == 8192  # native balanced default


def test_no_inference_defaults_is_legacy_passthrough():
    kw = bedrock.openai_to_converse(
        {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.5}
    )  # defaults=None
    assert "additionalModelRequestFields" not in kw
    assert kw["inferenceConfig"]["temperature"] == 0.5
    assert kw["inferenceConfig"]["maxTokens"] == bedrock._DEFAULT_MAX_TOKENS


# ---- image input (Converse multimodal) --------------------------------------


def test_image_data_uri_becomes_converse_image_block():
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]}
    blocks = bedrock.openai_to_converse(body)["messages"][0]["content"]
    assert blocks[0] == {"text": "what is this?"}
    assert blocks[1] == {"image": {"format": "png", "source": {"bytes": b"\x00\x00\x00"}}}


def test_jpeg_and_bare_string_image_url():
    # image_url as a bare string (not {"url":...}); jpg normalizes to jpeg.
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": "data:image/jpg;base64,AAAA"},
    ]}]}
    blocks = bedrock.openai_to_converse(body)["messages"][0]["content"]
    assert blocks == [{"image": {"format": "jpeg", "source": {"bytes": b"\x00\x00\x00"}}}]


def test_http_image_url_dropped_no_ssrf():
    # Remote URLs are NOT fetched by the gateway (SSRF-safe) -> only text survives.
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ]}]}
    assert bedrock.openai_to_converse(body)["messages"][0]["content"] == [{"text": "look"}]


def test_malformed_or_missing_images_dropped():
    assert bedrock._image_block("data:image/png;base64,!!!!") is None
    assert bedrock._image_block("not a data uri") is None
    assert bedrock._image_block(None) is None


# ---- Prompt caching (2026-10-01) -------------------------------------------

import pytest


@pytest.fixture(autouse=True)
def _fresh_prefix_memory():
    bedrock._prefix_seen.clear()
    bedrock._history_seen.clear()
    bedrock._system_seen.clear()
    yield
    bedrock._prefix_seen.clear()
    bedrock._history_seen.clear()
    bedrock._system_seen.clear()


CP = {"cachePoint": {"type": "default"}}


def _cache_body(system="You are a bot.", last="second"):
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": last},
        ],
        "tools": [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}],
    }


def _conv(body, **kw):
    return bedrock.openai_to_converse(body, prompt_cache=True, cache_key="m", **kw)


def test_first_sighting_places_no_cache_points():
    assert "cachePoint" not in json.dumps(_conv(_cache_body()))


def test_recurring_prefix_gets_tools_system_and_rolling_points():
    _conv(_cache_body())
    kw = _conv(_cache_body(last="third"))
    assert kw["toolConfig"]["tools"][-1] == CP
    assert kw["system"][-1] == CP
    assert kw["messages"][-1]["content"][-1] == CP
    # 4th point: end of the user turn before the latest assistant turn
    assert kw["messages"][0]["content"][-1] == CP
    assert json.dumps(kw).count("cachePoint") == 4


def test_changing_system_prompt_never_caches_system_or_history():
    # The one-shot client shape: a per-call nonce inside the system prompt and
    # no assistant turn (a one-shot judgement).
    judge = lambda s: {"messages": [{"role": "system", "content": s}, {"role": "user", "content": "judge"}],
                       "tools": _cache_body()["tools"]}
    _conv(judge("nonce 1"))
    kw = _conv(judge("nonce 2"))
    assert kw["toolConfig"]["tools"][-1] == CP          # tools still recur
    assert "cachePoint" not in json.dumps(kw["system"])
    assert "cachePoint" not in json.dumps(kw["messages"])


def test_one_shot_call_gets_no_rolling_point():
    body = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "q1"}]}
    _conv(body)
    kw = _conv({"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "q2"}]})
    assert kw["system"][-1] == CP
    assert "cachePoint" not in json.dumps(kw["messages"])


def _age_prefix_memory(seconds):
    bedrock._prefix_seen.update({k: v - seconds for k, v in bedrock._prefix_seen.items()})


def test_prefix_memory_outlives_the_cache_ttl():
    # 2 Dec 2026: a user reply after >5 min found Bedrock's entry expired AND
    # the gate's memory gone, so the first call wrote nothing and the second
    # rewrote the whole prompt. Now the first call after the gap writes.
    _conv(_cache_body())
    _age_prefix_memory(301)
    kw = _conv(_cache_body(last="after a 5 min gap"))
    assert kw["toolConfig"]["tools"][-1] == CP
    assert kw["system"][-1] == CP
    assert kw["messages"][-1]["content"][-1] == CP


def test_prefix_memory_expires_after_recurrence_window():
    _conv(_cache_body())
    _age_prefix_memory(bedrock._RECUR_WINDOW_S + 1)
    assert "cachePoint" not in json.dumps(_conv(_cache_body()))


def test_new_system_prompt_in_known_agent_conversation_is_cached_at_once():
    # An agent client rebuilt its system prompt for a new inbound message: the tools
    # recur and the history has an assistant turn, so the loop's next call
    # will re-send this prefix. Cache it on this call, not the next.
    _conv(_cache_body(system="prompt v1"))
    kw = _conv(_cache_body(system="prompt v2", last="new inbound message"))
    assert kw["toolConfig"]["tools"][-1] == CP
    assert kw["system"][-1] == CP
    assert kw["messages"][-1]["content"][-1] == CP


def test_new_system_prompt_without_assistant_turn_is_not_cached():
    # One-shot shape: nothing will read the entry back.
    one = lambda s: {"messages": [{"role": "system", "content": s}, {"role": "user", "content": "q"}],
                     "tools": _cache_body()["tools"]}
    _conv(one("nonce 1"))
    kw = _conv(one("nonce 2"))
    assert kw["toolConfig"]["tools"][-1] == CP
    assert "cachePoint" not in json.dumps(kw["system"])
    assert "cachePoint" not in json.dumps(kw["messages"])


def test_new_system_prompt_without_known_tools_is_not_cached():
    # No recurring tools prefix = not a known agent client; keep the old rule.
    body = _cache_body(system="first prompt")
    del body["tools"]
    _conv(body)
    body2 = _cache_body(system="second prompt")
    del body2["tools"]
    assert "cachePoint" not in json.dumps(_conv(body2))


def test_system_change_is_located_without_text():
    base = "A" * 3000
    bedrock._add_cache_points(bedrock.openai_to_converse(_cache_body(system=base)), "m")
    changed = base[:2100] + "inbound reply context" + base[2100:]
    info = bedrock._add_cache_points(bedrock.openai_to_converse(_cache_body(system=changed)), "m")
    assert info["sysdiff"] == "off~2048 len=3000->3021"
    same = bedrock._add_cache_points(bedrock.openai_to_converse(_cache_body(system=changed)), "m")
    assert same["sysdiff"] == ""


def test_prefix_memory_is_per_model():
    _conv(_cache_body())
    kw = bedrock.openai_to_converse(_cache_body(), prompt_cache=True, cache_key="other")
    assert "cachePoint" not in json.dumps(kw)


def test_no_cache_points_when_disabled():
    bedrock.openai_to_converse(_cache_body())
    assert "cachePoint" not in json.dumps(bedrock.openai_to_converse(_cache_body()))


def test_no_message_cache_point_after_assistant_prefill():
    body = _cache_body()
    body["messages"].append({"role": "assistant", "content": "prefill"})
    _conv(body)
    kw = _conv(body)
    assert "cachePoint" not in json.dumps(kw["messages"])


def test_cache_point_follows_a_tool_result_turn():
    body = _cache_body()
    body["messages"][-1] = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
    }
    body["messages"].append({"role": "tool", "tool_call_id": "c1", "content": "result"})
    _conv(body)
    kw = _conv(body)
    last = kw["messages"][-1]["content"]
    assert "toolResult" in last[0] and last[-1] == CP


def test_supports_prompt_cache_claude_only(monkeypatch):
    monkeypatch.delenv("OASIS_GENERATION_PROMPT_CACHE", raising=False)
    assert bedrock.supports_prompt_cache("us.anthropic.claude-sonnet-5")
    for other in ("us.amazon.nova-micro-v1:0", "us.openai.gpt-6-astra", "zai.glm-5",
                  "us.meta.llama3-3-70b-instruct-v1:0"):
        assert not bedrock.supports_prompt_cache(other)
    monkeypatch.setenv("OASIS_GENERATION_PROMPT_CACHE", "0")
    assert not bedrock.supports_prompt_cache("us.anthropic.claude-sonnet-5")


def test_history_diagnostic_detects_rewritten_turns():
    body = _cache_body()
    _conv(body)
    grown = _cache_body()
    grown["messages"] += [{"role": "assistant", "content": "ok2"}, {"role": "user", "content": "third"}]
    kw_info = bedrock._add_cache_points(bedrock.openai_to_converse(grown), "m")
    assert kw_info["history"] == "yes"
    rewritten = _cache_body()
    rewritten["messages"][1]["content"] = "first (pruned)"
    rewritten["messages"] += [{"role": "assistant", "content": "ok2"}, {"role": "user", "content": "x"}]
    assert bedrock._add_cache_points(bedrock.openai_to_converse(rewritten), "m")["history"] == "no"


def test_never_more_than_four_cache_points():
    body = _cache_body()
    for i in range(6):
        body["messages"] += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"u{i}"}]
    _conv(body)
    assert json.dumps(_conv(body)).count("cachePoint") == 4


def test_divergence_names_the_first_rewritten_block():
    base = _cache_body()
    base["messages"][1]["content"] = [{"type": "text", "text": "first"}, {"type": "text", "text": "keep"}]
    _conv(base)
    grown = _cache_body()
    grown["messages"][1]["content"] = [{"type": "text", "text": "first"}, {"type": "text", "text": "kept but trimmed"}]
    grown["messages"] += [{"role": "assistant", "content": "ok2"}, {"role": "user", "content": "third"}]
    info = bedrock._add_cache_points(bedrock.openai_to_converse(grown), "m")
    # The translation joins a user turn's text parts into ONE text block.
    assert info["history"] == "no"
    assert info["diverge"] == "msg0/3 role=user block0/1 kind=text size=21->33"


def test_no_divergence_detail_when_history_is_stable():
    _conv(_cache_body())
    grown = _cache_body()
    grown["messages"] += [{"role": "assistant", "content": "ok2"}, {"role": "user", "content": "third"}]
    info = bedrock._add_cache_points(bedrock.openai_to_converse(grown), "m")
    assert info["history"] == "yes" and info["diverge"] == ""


# ---- a call that is not streamed uses a stream to the provider ------------------------------

class _Refused(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


_STREAM_EVENTS = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "Think "}}}},
    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "first."}}}},
    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig-1"}}}},
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "Hel"}}},
    {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "lo"}}},
    {"contentBlockStop": {"contentBlockIndex": 1}},
    {"contentBlockStart": {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t1", "name": "get_weather"}}}},
    {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"city": "Par'}}}},
    {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": 'is"}'}}}},
    {"contentBlockStop": {"contentBlockIndex": 2}},
    {"messageStop": {"stopReason": "tool_use"}},
    {"metadata": {"usage": {"inputTokens": 7, "outputTokens": 9, "totalTokens": 16, "cacheReadInputTokens": 3}}},
]


class _StreamOnly:
    """converse() must not be called: the gateway opens a stream."""

    def __init__(self, events=_STREAM_EVENTS, open_exc=None):
        self.events, self.open_exc, self.stream_calls, self.plain_calls = events, open_exc, 0, 0

    def converse_stream(self, **kw):
        self.stream_calls += 1
        if self.open_exc:
            raise self.open_exc
        return {"stream": iter(self.events), "ResponseMetadata": {"RequestId": "rid-9"}}

    def converse(self, **kw):
        self.plain_calls += 1
        return {"output": {"message": {"content": [{"text": "plain"}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}


def _complete(monkeypatch, fake):
    import asyncio
    monkeypatch.setattr(bedrock, "_client", lambda region: fake)
    return asyncio.run(bedrock.complete("m", {"messages": [{"role": "user", "content": "x"}]}, "us-east-1", "p"))


def test_complete_opens_a_stream_and_returns_one_response(monkeypatch):
    fake = _StreamOnly()
    out = _complete(monkeypatch, fake)
    assert (fake.stream_calls, fake.plain_calls) == (1, 0)
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello" and msg["reasoning_content"] == "Think first."
    call = msg["tool_calls"][0]
    assert call["id"] == "t1" and call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["choices"][0]["upstream_stop_reason"] == "tool_use"
    assert out["usage"]["prompt_tokens"] == 10 and out["usage"]["completion_tokens"] == 9
    assert out["usage"]["prompt_tokens_details"]["cached_tokens"] == 3
    assert out["upstream_request_id"] == "rid-9"
    assert out["object"] == "chat.completion"


def test_collected_response_has_the_converse_shape():
    resp = bedrock._converse_collected(_StreamOnly(), modelId="m")
    content = resp["output"]["message"]["content"]
    assert content[0] == {"reasoningContent": {"reasoningText": {"text": "Think first.", "signature": "sig-1"}}}
    assert content[1] == {"text": "Hello"}
    assert content[2] == {"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {"city": "Paris"}}}
    assert resp["stopReason"] == "tool_use" and resp["usage"]["totalTokens"] == 16


def test_a_model_with_no_stream_falls_back_to_converse(monkeypatch):
    fake = _StreamOnly(open_exc=_Refused("ValidationException", "This model doesn't support streaming with tool use."))
    out = _complete(monkeypatch, fake)
    assert (fake.stream_calls, fake.plain_calls) == (1, 1)
    assert out["choices"][0]["message"]["content"] == "plain"


def test_another_refusal_does_not_fall_back(monkeypatch):
    import pytest
    for exc in (_Refused("ThrottlingException", "Too many requests"), _Refused("ValidationException", "max tokens too large")):
        fake = _StreamOnly(open_exc=exc)
        with pytest.raises(_Refused):
            _complete(monkeypatch, fake)
        assert fake.plain_calls == 0


def test_tool_input_that_is_not_complete_json_becomes_an_empty_object():
    events = [e for e in _STREAM_EVENTS
              if ((e.get("contentBlockDelta") or {}).get("delta") or {}).get("toolUse", {}).get("input") != 'is"}']
    assert len(events) == len(_STREAM_EVENTS) - 1
    resp = bedrock._converse_collected(_StreamOnly(events), modelId="m")
    assert resp["output"]["message"]["content"][2]["toolUse"]["input"] == {}
