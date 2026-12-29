"""Vertex AI (Gemini) backend: vertex.py and its wiring.

No network and no Google credentials: the SDK client is a fake. The fake
answers with real `google.genai.types` objects, and every request the backend
builds is validated against the SDK's own request types, so a field name that
the SDK does not know fails here.
"""
import asyncio
import base64
import json
import urllib.parse

import pytest
from fastapi.testclient import TestClient
from google.genai import types

from oasis_generation import catalog, main, org_spend, token_count, vertex
from oasis_generation.config import Settings, get_settings

from test_browser_stream import auth, body, cap, frames  # noqa: F401
from test_browser_stream import client as cap_client

FLASH, LITE, HYDROGEN, NEON = "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-4-neon"
CARBON = "gemini-4-carbon"
HELIUM = "gemini-helium"          # the Google id has no "4"
GEMMA, GEMMA_UPSTREAM = "gemma-4-26b-vertex", "gemma-4-26b-a4b-it-maas"
SAFETY_KEY = "k" * 40
ON, OFF = "proj-cache-on", "proj-cache-off"
TG = vertex.Target(project=ON)
SIG = b"\x01\x02signature\xff"
SIG_B64 = base64.b64encode(SIG).decode()
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}

svc = TestClient(main.app)


def usage(prompt=28, cand=4, thoughts=None, cached=None):
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt, candidates_token_count=cand, thoughts_token_count=thoughts,
        cached_content_token_count=cached, total_token_count=prompt + cand + (thoughts or 0))


def resp(parts=(), finish=None, usage_meta=None, rid="resp-1", block=None):
    cands = [types.Candidate(content=types.Content(role="model", parts=list(parts)),
                             finish_reason=finish)] if parts or finish else []
    return types.GenerateContentResponse(
        candidates=cands, usage_metadata=usage_meta, response_id=rid,
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None)


TEXT_STREAM = [
    resp([types.Part(text="Hel")]),
    resp([types.Part(text="lo")]),
    resp([types.Part(text="")], finish="STOP", usage_meta=usage(prompt=28, cand=2, thoughts=58, cached=20)),
]
TOOL_STREAM = [
    resp([types.Part(function_call=types.FunctionCall(id="call_77", name="get_weather", args={"city": "Paris"}),
                     thought_signature=SIG)]),
    resp([types.Part(text="")], finish="STOP", usage_meta=usage(prompt=35, cand=16, thoughts=46)),
]


class FakeStream:
    def __init__(self, items, fail_after=None):
        self.items, self.fail_after, self.closed = list(items), fail_after, False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for i, item in enumerate(self.items):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("503 UNAVAILABLE")
            yield item

    async def aclose(self):
        self.closed = True


class FakeClient:
    """The parts of genai.Client that vertex.py uses: aio.models.* and models.count_tokens."""

    def __init__(self, stream_items=TEXT_STREAM, fail_after=None, open_exc=None, count=34, count_exc=None):
        self.stream_items, self.fail_after, self.open_exc = stream_items, fail_after, open_exc
        self.count, self.count_exc = count, count_exc
        self.calls: list[dict] = []
        self.count_calls: list[dict] = []
        self.streams: list[FakeStream] = []
        self.aio = self
        self.models = self

    def _check(self, kw):
        # The SDK's own types must accept what the backend built.
        for c in kw["contents"]:
            types.Content(**c)
        if kw.get("config"):
            types.GenerateContentConfig(**kw["config"])
        self.calls.append(kw)

    async def generate_content_stream(self, **kw):
        self._check(kw)
        if self.open_exc:
            raise self.open_exc
        s = FakeStream(self.stream_items, self.fail_after)
        self.streams.append(s)
        return s

    async def generate_content(self, **kw):
        self._check(kw)
        parts = [p for r in self.stream_items for c in (r.candidates or []) for p in c.content.parts]
        last = self.stream_items[-1]
        return resp(parts, finish=last.candidates[0].finish_reason if last.candidates else None,
                    usage_meta=last.usage_metadata, block=getattr(last.prompt_feedback, "block_reason", None))

    def count_tokens(self, **kw):
        for c in kw["contents"]:
            types.Content(**c)
        if kw.get("config"):
            types.CountTokensConfig(**kw["config"])
        self.count_calls.append(kw)
        if self.count_exc:
            raise self.count_exc
        return types.CountTokensResponse(total_tokens=self.count)


@pytest.fixture
def fake(monkeypatch):
    f = FakeClient()
    monkeypatch.setattr(vertex, "_client", lambda tg: f)
    f.targets = []
    monkeypatch.setattr(vertex, "_client", lambda tg: (f.targets.append(tg), f)[1])
    return f


@pytest.fixture
def vertex_env(monkeypatch):
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_ON", ON)
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_OFF", OFF)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def chunks_of(raw: bytes) -> list[dict]:
    out = []
    for block in raw.decode().strip().split("\n\n"):
        data = block[len("data: "):]
        if data != "[DONE]":
            out.append(json.loads(data))
    return out


def run_stream(req, outcome=None, model=FLASH):
    async def go():
        return b"".join([f async for f in vertex.stream(
            model, req, TG, model, catalog.resolve(model).inference, outcome=outcome)])
    return asyncio.run(go())


# ---- request translation --------------------------------------------------------------

def test_messages_become_contents_and_a_system_instruction():
    contents, config = vertex.openai_to_genai({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": [{"type": "text", "text": "No lists."}]},
            {"role": "user", "content": "Name one colour."},
            {"role": "assistant", "content": "Blue."},
            {"role": "user", "content": [{"type": "text", "text": "Another."}]},
            {"role": "user", "content": "Please."},
        ],
        "max_tokens": 300, "temperature": 0.2, "top_p": 0.9, "stop": ["END"],
        "frequency_penalty": 1, "presence_penalty": 1,
    })
    assert contents == [
        {"role": "user", "parts": [{"text": "Name one colour."}]},
        {"role": "model", "parts": [{"text": "Blue."}]},
        # Two user messages in a row are one content.
        {"role": "user", "parts": [{"text": "Another."}, {"text": "Please."}]},
    ]
    assert config == {"max_output_tokens": 300, "system_instruction": "Be brief.\n\nNo lists.",
                      "temperature": 0.2, "top_p": 0.9, "stop_sequences": ["END"]}
    types.GenerateContentConfig(**config)


def test_max_tokens_comes_from_the_profile_and_sampling_is_removed_where_google_ignores_it():
    msgs = [{"role": "user", "content": "hi"}]
    lite = catalog.resolve(LITE).inference
    _, config = vertex.openai_to_genai({"messages": msgs, "temperature": 0.5, "top_p": 0.5}, lite)
    assert config == {"max_output_tokens": lite.profiles["balanced"].max_tokens,
                      "thinking_config": {"thinking_level": "MINIMAL", "include_thoughts": True}}
    _, config = vertex.openai_to_genai({"messages": msgs, "profile": "deep", "max_completion_tokens": 77}, lite)
    assert config["max_output_tokens"] == 77


def test_an_inline_image_is_sent_and_a_remote_image_url_is_not():
    png = base64.b64encode(b"\x89PNG fake").decode()
    contents, _ = vertex.openai_to_genai({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ]}]})
    assert contents == [{"role": "user", "parts": [
        {"text": "What is this?"}, {"inline_data": {"mime_type": "image/png", "data": b"\x89PNG fake"}}]}]
    types.Content(**contents[0])


def test_a_tool_round_trip_keeps_the_thought_signature_or_uses_the_placeholder():
    def history(tool_call_extra):
        return {"tools": [WEATHER], "messages": [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}, **tool_call_extra},
                {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": "not json"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "18 C"},
            {"role": "tool", "tool_call_id": "call_2", "content": ""},
        ]}

    contents, config = vertex.openai_to_genai(history({"extra_content": {"google": {"thought_signature": SIG_B64}}}))
    assert contents[1] == {"role": "model", "parts": [
        {"function_call": {"name": "get_weather", "args": {"city": "Paris"}}, "thought_signature": SIG},
        # No signature from the caller: Google's placeholder, else Gemini answers HTTP 400.
        {"function_call": {"name": "get_weather", "args": {}}, "thought_signature": vertex.SKIP_SIGNATURE},
    ]}
    # Both tool results are in ONE user content, each with the name of its call.
    assert contents[2] == {"role": "user", "parts": [
        {"function_response": {"name": "get_weather", "response": {"result": "18 C"}}},
        {"function_response": {"name": "get_weather", "response": {"result": "(no content)"}}},
    ]}
    for c in contents:
        types.Content(**c)
    assert config["tools"] == [{"function_declarations": [{
        "name": "get_weather", "description": "Weather for a city.",
        "parameters_json_schema": WEATHER["function"]["parameters"]}]}]
    types.GenerateContentConfig(**config)

    contents, _ = vertex.openai_to_genai(history({"extra_content": {"google": {"thought_signature": "%%%"}}}))
    assert contents[1]["parts"][0]["thought_signature"] == vertex.SKIP_SIGNATURE


def test_user_text_after_tool_results_goes_in_its_own_content():
    # openclaw sends a user message after the tool results on each request (and the
    # prompt again on a retry). Google answers HTTP 400 "Requests ending with a model
    # turn are not supported." when that text shares a content with function_response
    # parts (probe on gemini-4-neon, 2026-12-23), so the text must start a new content.
    contents, _ = vertex.openai_to_genai({"tools": [WEATHER], "messages": [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18 C"},
        {"role": "tool", "tool_call_id": "call_2", "content": "21 C"},
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "user", "content": "Context note."},
    ]})
    assert [c["role"] for c in contents] == ["user", "model", "user", "user"]
    assert contents[2] == {"role": "user", "parts": [
        {"function_response": {"name": "get_weather", "response": {"result": "18 C"}}},
        {"function_response": {"name": "get_weather", "response": {"result": "21 C"}}},
    ]}
    # Neighbouring text messages still merge into one content.
    assert contents[3] == {"role": "user", "parts": [{"text": "Weather in Paris and Rome?"}, {"text": "Context note."}]}
    for c in contents:
        types.Content(**c)


@pytest.mark.parametrize("choice,expected", [
    ("auto", {}),
    ("required", {"mode": "ANY"}),
    ({"type": "function", "function": {"name": "get_weather"}},
     {"mode": "ANY", "allowed_function_names": ["get_weather"]}),
])
def test_tool_choice(choice, expected):
    """Every call with tools asks for streamed arguments (60 s idle disconnect)."""
    _, config = vertex.openai_to_genai({"messages": [], "tools": [WEATHER], "tool_choice": choice})
    assert config.get("tool_config") == {
        "function_calling_config": expected | {"stream_function_call_arguments": True}}
    types.GenerateContentConfig(**config)


def test_tool_choice_none_sends_no_tools():
    _, config = vertex.openai_to_genai({"messages": [], "tools": [WEATHER], "tool_choice": "none"})
    assert "tools" not in config and "tool_config" not in config


# ---- grounding is never sent --------------------------------------------------------------

@pytest.mark.parametrize("tool", [
    {"type": "google_search"}, {"type": "google_maps"}, {"google_search": {}}, {"google_maps": {}},
    {"google_search_retrieval": {}}, {"type": "web_search"}, {"type": "code_execution"},
    {"url_context": {}}, {"enterprise_web_search": {}}, {"retrieval": {}}, "google_search",
])
def test_only_function_declarations_reach_google(tool):
    _, config = vertex.openai_to_genai({"messages": [{"role": "user", "content": "hi"}], "tools": [tool]})
    assert "tools" not in config
    _, config = vertex.openai_to_genai({"messages": [], "tools": [tool, WEATHER]})
    assert [set(t) for t in config["tools"]] == [{"function_declarations"}]


@pytest.mark.parametrize("key", ["google_search", "google_maps", "google_search_retrieval", "enterprise_web_search",
                                 "code_execution", "url_context", "retrieval", "parallel_ai_search", "exa_ai_search"])
def test_the_tool_check_refuses_a_grounding_tool(key):
    with pytest.raises(ValueError, match="not allowed"):
        vertex._check_tools({"tools": [{"function_declarations": []}, {key: {}}]})


def test_the_tool_check_knows_every_tool_type_of_the_sdk():
    # A new SDK tool type is refused by default: only this one key is allowed.
    assert vertex._ALLOWED_TOOL_KEYS == {"function_declarations"}
    assert "function_declarations" in types.Tool.model_fields
    assert {"google_search", "google_maps"} <= set(types.Tool.model_fields)


# ---- stream and complete -------------------------------------------------------------------

def test_stream_gives_openai_chunks_usage_and_the_outcome(fake):
    outcome: dict = {}
    req = {"messages": [{"role": "user", "content": "hi"}], "stream_options": {"include_usage": True}}
    raw = run_stream(req, outcome)
    assert raw.endswith(b"data: [DONE]\n\n")
    ch = chunks_of(raw)
    assert ch[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert [c["choices"][0]["delta"].get("content") for c in ch[1:3]] == ["Hel", "lo"]
    assert all(c["model"] == FLASH and c["object"] == "chat.completion.chunk" for c in ch)
    # The provider response id rides the first content chunk and the last chunk.
    assert ch[1]["upstream_request_id"] == "resp-1" and "upstream_request_id" not in ch[2]
    final = ch[-1]
    assert final["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop", "upstream_stop_reason": "STOP"}
    assert final["upstream_request_id"] == "resp-1"
    # Thinking tokens are output tokens (Google bills them as output); 20 of the 28 prompt tokens were cached.
    assert final["usage"] == {
        "prompt_tokens": 28, "completion_tokens": 60, "total_tokens": 88,
        "prompt_tokens_details": {"cached_tokens": 20}, "completion_tokens_details": {"reasoning_tokens": 58},
        "cache_read_input_tokens": 20, "cache_write_input_tokens": 0}
    assert outcome == {"stop_reason": "STOP", "finish_reason": "stop", "usage": final["usage"]}
    (call,) = fake.calls
    assert call["model"] == FLASH and fake.targets == [TG]
    assert call["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert call["config"] == {"max_output_tokens": 8192,
                              "thinking_config": {"thinking_level": "MEDIUM", "include_thoughts": True}}
    assert fake.streams[0].closed


def test_no_usage_frame_unless_asked_but_the_outcome_has_it(fake):
    outcome: dict = {}
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "hi"}]}, outcome))
    assert "usage" not in ch[-1] and outcome["usage"]["prompt_tokens"] == 28


def test_stream_tool_call_carries_the_signature_and_ends_with_tool_calls(fake):
    fake.stream_items = TOOL_STREAM
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "Weather?"}], "tools": [WEATHER]}))
    (tc,) = ch[1]["choices"][0]["delta"]["tool_calls"]
    assert tc == {"index": 0, "id": "call_77", "type": "function",
                  "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                  "extra_content": {"google": {"thought_signature": SIG_B64}}}
    assert ch[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert ch[-1]["choices"][0]["upstream_stop_reason"] == "STOP"
    # What the caller sends back is accepted as it is.
    contents, _ = vertex.openai_to_genai({"messages": [{"role": "assistant", "tool_calls": [tc]}]})
    assert contents[0]["parts"][0]["thought_signature"] == SIG


def fc_part(partials=(), will_continue=None, sig=None, **call):
    """One part of a function call with streamed arguments."""
    return types.Part(
        function_call=types.FunctionCall(
            partial_args=[types.PartialArg(**p) for p in partials] or None, will_continue=will_continue, **call),
        thought_signature=sig)


# The parts of two parallel calls, as Vertex sent them on 2026-12-28 (gemini-4-neon,
# stream_function_call_arguments on). The values are test values.
STREAMED_CALLS = [
    resp([types.Part(text="plan", thought=True)]),
    resp([fc_part([{"json_path": "$.dry_run", "bool_value": False}], True, SIG, id="call_e", name="edit")]),
    resp([fc_part([{"json_path": "$.edits[0].newText", "string_value": "bar", "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.edits[0].newText", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.edits[0].oldText", "string_value": "foo", "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.edits[0].oldText", "string_value": ' "q"\nline2', "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.edits[0].oldText", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.edits[0]{}"}], True)]),
    resp([fc_part([{"json_path": "$.edits[1].newText", "string_value": "baz", "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.edits[1].newText", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.edits[1].oldText", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.edits[1]{}"}], True)]),
    resp([fc_part([{"json_path": "$.limit", "number_value": 7.0}, {"json_path": "$.meta.note"}], True)]),
    resp([fc_part([{"json_path": "$.meta.owner", "string_value": "x", "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.meta.owner", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.meta{}"}], True)]),
    resp([fc_part([{"json_path": "$.path", "string_value": "a.md", "will_continue": True}], True)]),
    resp([fc_part([{"json_path": "$.path", "string_value": ""}], True)]),
    resp([fc_part([{"json_path": "$.ratio", "number_value": 0.25}, {"json_path": "$.tags[]"}])]),
    resp([fc_part(id="call_p", name="ping")]),
    resp([types.Part(text="")], finish="STOP", usage_meta=usage(prompt=35, cand=16, thoughts=46)),
]
EDIT_ARGS = {
    "dry_run": False,
    "edits": [{"newText": "bar", "oldText": 'foo "q"\nline2'}, {"newText": "baz", "oldText": ""}],
    "limit": 7, "meta": {"note": None, "owner": "x"}, "path": "a.md", "ratio": 0.25, "tags": [],
}


def test_streamed_arguments_become_one_complete_tool_call_each(fake):
    fake.stream_items = STREAMED_CALLS
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "Edit."}], "tools": [WEATHER]}))
    calls = [tc for c in ch for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert [(tc["index"], tc["id"], tc["function"]["name"]) for tc in calls] == [(0, "call_e", "edit"), (1, "call_p", "ping")]
    assert json.loads(calls[0]["function"]["arguments"]) == EDIT_ARGS
    assert '"limit": 7,' in calls[0]["function"]["arguments"]  # a whole number stays an integer
    assert calls[0]["extra_content"] == {"google": {"thought_signature": SIG_B64}}
    assert calls[1]["function"]["arguments"] == "{}" and "extra_content" not in calls[1]
    assert ch[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_a_long_argument_is_joined_and_the_empty_part_ends_the_call(fake):
    """The shape of a file written in one argument: many pieces, then an empty function_call."""
    pieces = [f"line {i}\n" for i in range(200)]
    fake.stream_items = (
        [resp([fc_part(will_continue=True, id="call_w", name="write")])]
        + [resp([fc_part([{"json_path": "$.content", "string_value": p, "will_continue": True}], True)]) for p in pieces]
        + [resp([fc_part()]), resp([types.Part(text="")], finish="STOP")])
    out = asyncio.run(vertex.complete("gemini-4-neon", {"messages": [{"role": "user", "content": "Write."}],
                                                        "tools": [WEATHER]}, TG, "gemini-4-neon"))
    (tc,) = out["choices"][0]["message"]["tool_calls"]
    assert json.loads(tc["function"]["arguments"]) == {"content": "".join(pieces)}
    assert out["choices"][0]["finish_reason"] == "tool_calls"


def test_a_call_cut_by_the_output_limit_does_not_reach_the_caller(fake):
    fake.stream_items = [
        resp([fc_part(will_continue=True, id="call_w", name="write")]),
        resp([fc_part([{"json_path": "$.content", "string_value": "half of the fi", "will_continue": True}], True)]),
        resp([types.Part(text="")], finish="MAX_TOKENS"),
    ]
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "Write."}], "tools": [WEATHER]}))
    assert not any("tool_calls" in c["choices"][0]["delta"] for c in ch)
    assert ch[-1]["choices"][0]["finish_reason"] == "length"


def test_a_call_still_open_at_stop_is_given_to_the_caller(fake):
    fake.stream_items = [
        resp([fc_part([{"json_path": "$.city", "string_value": "Paris"}], True, id="call_1", name="get_weather")]),
        resp([types.Part(text="")], finish="STOP"),
    ]
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "Weather?"}], "tools": [WEATHER]}))
    (tc,) = [tc for c in ch for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert json.loads(tc["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize("path,steps,kind", [
    ("$", [], ""), ("$.a", ["a"], ""), ("$.a.b[2].c", ["a", "b", 2, "c"], ""), ("$.a[0]{}", ["a", 0], "{}"),
    ("$.tags[]", ["tags"], "[]"), ("$['odd.name'][1]", ["odd.name", 1], ""), ("${}", [], "{}"),
])
def test_partial_argument_paths(path, steps, kind):
    assert vertex._path_steps(path) == (steps, kind)


@pytest.mark.parametrize("path", ["", "a.b", "$.a..b", "$.a[x]", "$a"])
def test_a_path_that_cannot_be_read_fails_the_call(path):
    with pytest.raises(ValueError):
        vertex._apply_partial_arg({}, types.PartialArg(json_path=path, string_value="x"))


def test_a_path_that_does_not_fit_the_arguments_fails_the_call():
    args = {"a": "text"}
    vertex._apply_partial_arg(args, types.PartialArg(json_path="$.a.b", string_value="x"))  # a string gives way
    assert args == {"a": {"b": "x"}}
    with pytest.raises(ValueError):
        vertex._apply_partial_arg(args, types.PartialArg(json_path="$.a[0]", string_value="x"))


def test_thought_parts_are_reasoning_content(fake):
    fake.stream_items = [resp([types.Part(text="plan", thought=True)]), resp([types.Part(text="Hi")], finish="STOP")]
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "hi"}]}))
    assert [c["choices"][0]["delta"] for c in ch[1:3]] == [{"reasoning_content": "plan"}, {"content": "Hi"}]


@pytest.mark.parametrize("finish,expected", [
    ("MAX_TOKENS", "length"), ("SAFETY", "content_filter"), ("RECITATION", "content_filter"),
    ("PROHIBITED_CONTENT", "content_filter"), ("MALFORMED_FUNCTION_CALL", "stop"), ("OTHER", "stop"),
])
def test_finish_reasons(fake, finish, expected):
    fake.stream_items = [resp([types.Part(text="x")], finish=finish, usage_meta=usage())]
    final = chunks_of(run_stream({"messages": [{"role": "user", "content": "hi"}]}))[-1]["choices"][0]
    assert (final["finish_reason"], final["upstream_stop_reason"]) == (expected, finish)


def test_a_blocked_prompt_is_a_content_filter_stop(fake):
    fake.stream_items = [resp(block="SAFETY", usage_meta=usage(prompt=9, cand=0))]
    outcome: dict = {}
    final = chunks_of(run_stream({"messages": [{"role": "user", "content": "hi"}]}, outcome))[-1]["choices"][0]
    assert (final["finish_reason"], final["upstream_stop_reason"]) == ("content_filter", "blocked:SAFETY")
    assert outcome["usage"]["completion_tokens"] == 0


@pytest.mark.parametrize("fake_kw", [{"open_exc": RuntimeError("403 PERMISSION_DENIED")}, {"fail_after": 1}])
def test_an_upstream_error_is_one_error_frame_then_the_last_chunk(monkeypatch, fake_kw):
    f = FakeClient(**fake_kw)
    monkeypatch.setattr(vertex, "_client", lambda tg: f)
    outcome: dict = {}
    ch = chunks_of(run_stream({"messages": [{"role": "user", "content": "hi"}]}, outcome))
    errors = [c for c in ch if "error" in c]
    assert len(errors) == 1 and ("PERMISSION_DENIED" in errors[0]["error"] or "UNAVAILABLE" in errors[0]["error"])
    assert ch[-1]["choices"][0]["upstream_stop_reason"] == "gateway_error"
    assert outcome["stop_reason"] == "gateway_error"
    assert all(s.closed for s in f.streams)


def test_a_stream_closed_by_the_caller_closes_the_sdk_stream(fake):
    async def go():
        gen = vertex.stream(FLASH, {"messages": [{"role": "user", "content": "hi"}]}, TG, FLASH)
        await gen.__anext__()   # role
        await gen.__anext__()   # first text
        await gen.aclose()
    asyncio.run(go())
    assert fake.streams[0].closed


def test_complete_gives_one_chat_completion(fake):
    out = asyncio.run(vertex.complete(FLASH, {"messages": [{"role": "user", "content": "hi"}]}, TG, FLASH))
    assert out["object"] == "chat.completion" and out["model"] == FLASH
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "Hello"}
    assert (out["choices"][0]["finish_reason"], out["choices"][0]["upstream_stop_reason"]) == ("stop", "STOP")
    assert out["usage"]["completion_tokens"] == 60 and out["upstream_request_id"] == "resp-1"

    fake.stream_items = TOOL_STREAM
    out = asyncio.run(vertex.complete(FLASH, {"messages": [{"role": "user", "content": "w"}], "tools": [WEATHER]},
                                      TG, FLASH))
    msg = out["choices"][0]["message"]
    assert msg["content"] is None and out["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["tool_calls"] == [{"id": "call_77", "type": "function",
                                  "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                                  "extra_content": {"google": {"thought_signature": SIG_B64}}}]


def test_complete_reads_a_stream_so_bytes_flow_while_the_model_thinks(fake):
    # A non-streamed generate_content sends nothing until the answer is ready, and
    # the connection is closed after 60 s of silence (probe 2026-12-20).
    fake.stream_items = [resp([types.Part(text="plan ", thought=True)]),
                         resp([types.Part(text="step", thought=True)]),
                         resp([types.Part(text="Hi")], finish="STOP", usage_meta=usage(prompt=5, cand=1, thoughts=9))]
    out = asyncio.run(vertex.complete(FLASH, {"messages": [{"role": "user", "content": "hi"}]}, TG, FLASH))
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "Hi", "reasoning_content": "plan step"}
    assert out["usage"]["completion_tokens"] == 10
    assert len(fake.streams) == 1 and fake.streams[0].closed


def test_the_stream_of_complete_is_closed_when_it_fails(fake):
    fake.fail_after = 1
    with pytest.raises(RuntimeError):
        asyncio.run(vertex.complete(FLASH, {"messages": [{"role": "user", "content": "hi"}]}, TG, FLASH))
    assert fake.streams[0].closed


def test_every_gemini_level_asks_for_thought_summaries():
    for e in catalog.CATALOG:
        if e.backend != "vertex" or not (e.inference and e.inference.thinking_levels):
            continue
        for effort in e.inference.thinking_levels:
            _, config = vertex.openai_to_genai(
                {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": effort}, e.inference)
            assert config["thinking_config"]["include_thoughts"] is True, (e.public_id, effort)
            types.GenerateContentConfig(**config)


# ---- project selection (provider cache) and credentials -------------------------------------

def settings(**kw):
    return Settings(vertex_project_cache_on=ON, vertex_project_cache_off=OFF, **kw)


def test_one_setting_selects_the_project_and_the_default_is_cache_on():
    assert vertex.target(settings()).project == ON
    assert vertex.target(settings(vertex_provider_cache="off")).project == OFF
    assert vertex.target(settings()).location == "global"
    # The later per-user toggle passes its own value.
    assert vertex.target(settings(), cache=False).project == OFF
    assert vertex.target(settings(vertex_provider_cache="off"), cache=True).project == ON


def test_the_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_ON", ON)
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_OFF", OFF)
    monkeypatch.setenv("VERTEX_PROVIDER_CACHE", "off")
    monkeypatch.setenv("VERTEX_WIF_AUDIENCE", "//iam.googleapis.com/projects/1/x")
    monkeypatch.setenv("VERTEX_SERVICE_ACCOUNT", "sa@p.iam.gserviceaccount.com")
    tg = vertex.target(Settings())
    assert (tg.project, tg.wif_audience, tg.service_account) == (
        OFF, "//iam.googleapis.com/projects/1/x", "sa@p.iam.gserviceaccount.com")
    monkeypatch.setenv("VERTEX_PROVIDER_CACHE", "maybe")
    with pytest.raises(ValueError):
        Settings()


def test_cache_off_never_falls_back_to_the_cache_on_project():
    only_on = Settings(vertex_project_cache_on=ON)
    assert vertex.configured(only_on) and not vertex.configured(only_on, cache=False)
    with pytest.raises(vertex.VertexNotConfigured):
        vertex.target(only_on, cache=False)
    with pytest.raises(vertex.VertexNotConfigured):
        vertex.target(Settings(vertex_project_cache_on=ON, vertex_provider_cache="off"))
    assert not vertex.configured(Settings())


AUDIENCE = "//iam.googleapis.com/projects/123456789012/locations/global/workloadIdentityPools/pool/providers/aws"
SA = "gateway@proj.iam.gserviceaccount.com"


class FakeBotoSession:
    def get_credentials(self):
        return self

    def get_frozen_credentials(self):
        class Frozen:
            access_key, secret_key, token = "AKIDEXAMPLE", "secretexample", "sessiontokenexample"
        return Frozen()


def test_wif_credentials_use_the_boto3_credentials_and_impersonate_the_service_account(monkeypatch):
    import boto3
    from google.auth import aws

    monkeypatch.setattr(boto3, "Session", FakeBotoSession)
    # No metadata server and no AWS_* variables are read: fail if google-auth tries the network.
    creds = vertex._credentials(vertex.Target(project=ON, wif_audience=AUDIENCE, service_account=SA,
                                              aws_region="us-east-1"))
    assert isinstance(creds, aws.Credentials)
    assert creds.service_account_email == SA
    info = creds.info
    assert info["audience"] == AUDIENCE
    assert info["subject_token_type"] == "urn:ietf:params:aws:token-type:aws4_request"
    assert info["token_url"] == "https://sts.googleapis.com/v1/token"
    assert info["service_account_impersonation_url"] == (
        f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{SA}:generateAccessToken")
    assert "credential_source" not in info  # no file, no metadata URL

    def no_network(*a, **kw):
        raise AssertionError("the subject token must be built with no HTTP call")

    # The subject token is a signed AWS STS GetCallerIdentity request for the task's region.
    subject = json.loads(urllib.parse.unquote(creds.retrieve_subject_token(no_network)))
    assert subject["url"] == "https://sts.us-east-1.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15"
    headers = {h["key"].lower(): h["value"] for h in subject["headers"]}
    assert headers["x-goog-cloud-target-resource"] == AUDIENCE
    assert headers["x-amz-security-token"] == "sessiontokenexample"
    assert "Credential=AKIDEXAMPLE/" in headers["authorization"]
    assert "secretexample" not in json.dumps(subject)


def test_half_a_wif_setting_is_refused_and_no_setting_means_adc(monkeypatch):
    with pytest.raises(vertex.VertexNotConfigured):
        vertex._credentials(vertex.Target(project=ON, wif_audience=AUDIENCE))
    with pytest.raises(vertex.VertexNotConfigured):
        vertex._credentials(vertex.Target(project=ON, service_account=SA))
    import google.auth

    seen = {}
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (seen.setdefault("scopes", scopes), "adc")[::-1])
    assert vertex._credentials(vertex.Target(project=ON)) == "adc"
    assert seen["scopes"] == ["https://www.googleapis.com/auth/cloud-platform"]


def test_one_client_for_each_target_is_kept(monkeypatch):
    from google import genai

    made = []

    class Client:
        def __init__(self, **kw):
            made.append(kw)

    monkeypatch.setattr(genai, "Client", Client)
    monkeypatch.setattr(vertex, "_credentials", lambda tg: "creds")
    vertex._reset_for_tests()
    try:
        a, b = vertex._client(TG), vertex._client(vertex.Target(project=ON))
        c = vertex._client(vertex.Target(project=OFF))
        assert a is b and a is not c
        assert [(m["project"], m["location"], m["vertexai"], m["credentials"]) for m in made] == [
            (ON, "global", True, "creds"), (OFF, "global", True, "creds")]
    finally:
        vertex._reset_for_tests()


# ---- token count ------------------------------------------------------------------------------

COUNT_MSGS = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Compare two plans."}]


def entry(public_id):
    return next(e for e in catalog.CATALOG if e.public_id == public_id)


def test_gemini_3_count_is_the_vertex_count(fake):
    c = token_count.count_one(entry(FLASH), COUNT_MSGS, "us-east-1", vertex_target=TG)
    assert (c.model, c.input_tokens, c.method) == (FLASH, 34, "vertex_count_tokens")
    (call,) = fake.count_calls
    # The contents and the system instruction of the real call; nothing else.
    assert call == {"model": FLASH, "contents": [{"role": "user", "parts": [{"text": "Compare two plans."}]}],
                    "config": {"system_instruction": "Be brief."}}
    token_count.count_one(entry(FLASH), [{"role": "user", "content": "hi"}], "us-east-1", vertex_target=TG)
    assert fake.count_calls[-1]["config"] is None


@pytest.mark.parametrize("model,messages,vertex_count,billed", [
    # Dev probe 2026-12-10: countTokens -> billed promptTokenCount.
    (HYDROGEN, 1, 3, 37), (HYDROGEN, 2, 9, 48), (HYDROGEN, 3, 28, 72), (HYDROGEN, 4, 34, 83), (HYDROGEN, 5, 15, 69),
    (NEON, 1, 3, 37), (NEON, 4, 34, 83),
    # Probe 2026-12-28: countTokens -> billed promptTokenCount.
    (HELIUM, 1, 6, 40), (HELIUM, 2, 9, 48), (HELIUM, 3, 13, 57), (HELIUM, 4, 13, 62), (HELIUM, 5, 16, 70),
])
def test_gemini_4_count_adds_the_calibrated_overhead(fake, model, messages, vertex_count, billed):
    fake.count = vertex_count
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x"} for i in range(messages)]
    c = token_count.count_one(entry(model), msgs, "us-east-1", vertex_target=TG)
    assert (c.input_tokens, c.method) == (billed, "vertex_count_tokens_calibrated")


def test_a_vertex_count_fails_closed(fake):
    fake.count_exc = RuntimeError("403")
    with pytest.raises(token_count.CountUnavailable):
        token_count.count_one(entry(FLASH), COUNT_MSGS, "us-east-1", vertex_target=TG)
    # Not configured: no estimate, no local tokenizer.
    with pytest.raises(token_count.CountUnavailable):
        token_count.count_one(entry(FLASH), COUNT_MSGS, "us-east-1")
    assert token_count.has_real_count(entry(FLASH)) and entry(FLASH).local_tokenizer is None


# ---- catalog ------------------------------------------------------------------------------------

def test_the_gemini_roster():
    by_id = {e.public_id: e for e in catalog.CATALOG if e.backend == "vertex"}
    assert {k for k, e in by_id.items() if e.enabled} == {FLASH, LITE, HYDROGEN, NEON, CARBON, HELIUM}   # 2026-12-10; Helium 2026-12-28
    # Gemma on Vertex is an experimental (Pre-GA) endpoint: off until Mike decides.
    assert {k for k, e in by_id.items() if not e.enabled} == {GEMMA}
    assert not any("argon" in k for k in by_id)                                  # Mike: no argon
    assert by_id[GEMMA].upstream_id == GEMMA_UPSTREAM
    for e in by_id.values():
        assert e.provider == "google" and (e.upstream_id == e.public_id or e.public_id == GEMMA)
        # One rule for all Google models: the class of the standard Gemini models
        # (GEN-014 section 7.3). Never RC Zero without a Cloud Master Agreement.
        assert e.min_class == "delinked"
        assert e.client_tools is False                     # not probed
        assert e.public_id in org_spend.PROVIDER_COST_PER_1M, "a Gemini model needs its own cost row"
        assert e.capabilities()["min_class"] == e.min_class
    # The hosted Gemma cannot be taken for an own-runner Gemma.
    assert "vertex" in GEMMA and all(e.backend != "vertex" for e in catalog.CATALOG
                                     if e.public_id.startswith("gemma-4-") and e.public_id != GEMMA)
    # Only the Gemini 4 models and Helium have a count overhead (Helium: probe
    # 2026-12-28, 7 of 7 shapes exact with the Gemini 4 value).
    assert {k for k, e in by_id.items() if e.count_fixed or e.count_per_message} == {HYDROGEN, NEON, CARBON, HELIUM}
    assert (by_id[HELIUM].count_fixed, by_id[HELIUM].count_per_message) == (29, 5)
    assert "gemini-4-helium" not in by_id
    # Calibrated live 2026-12-13 (13 prompt shapes, 2 projects): billed input =
    # countTokens + 29 + 5 for each content, for all 3 Gemini 4 models. Carbon
    # was 26 until 2026-12-11; 26 gives a count 3 BELOW the billed value.
    for m in (HYDROGEN, NEON, CARBON):
        assert (by_id[m].count_fixed, by_id[m].count_per_message) == (29, 5), m


def test_the_gemini_4_count_adds_the_calibrated_overhead(fake, vertex_env):
    # Vertex countTokens answers 6 for the dev probe prompt; Google billed 40
    # for it on each Gemini 4 model (dev gateway 2026-12-11, probe 2026-12-13).
    fake.count = 6
    msgs = [{"role": "user", "content": "Reply with exactly: vertex ok"}]
    for m in (HYDROGEN, NEON, CARBON):
        c = token_count.count_one(entry(m), msgs, "us-east-1", vertex_target=TG)
        assert (c.input_tokens, c.method) == (40, "vertex_count_tokens_calibrated"), m
    # A system instruction is one more content: 29 + 5 x 2.
    sys_msgs = [{"role": "system", "content": "Be brief."}, *msgs]
    assert token_count.count_one(entry(CARBON), sys_msgs, "us-east-1", vertex_target=TG).input_tokens == 6 + 39


def test_gemini_cost_rows():
    assert org_spend.call_cost_usd(FLASH, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(9.15)
    assert org_spend.call_cost_usd(LITE, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(2.83)
    assert org_spend.call_cost_usd(HYDROGEN, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(9.075)
    assert org_spend.call_cost_usd(NEON, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(18.15)
    assert org_spend.call_cost_usd(HELIUM, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(9.075)
    assert org_spend.call_cost_usd(CARBON, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(24.20)
    assert org_spend.call_cost_usd(GEMMA, 1_000_000, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(0.765)


# ---- routes ---------------------------------------------------------------------------------------

def test_gemini_is_not_listed_and_answers_404_until_a_project_is_configured(fake):
    get_settings.cache_clear()
    ids = [m["id"] for m in svc.get("/v1/models").json()["data"]]
    assert FLASH not in ids and LITE not in ids
    r = svc.post("/v1/chat/completions", json={"model": FLASH, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404 and fake.calls == []


def test_models_list_shows_the_enabled_gemini_models_with_their_class(vertex_env):
    data = {m["id"]: m for m in svc.get("/v1/models").json()["data"]}
    assert data[FLASH]["provider"] == "google" and data[FLASH]["tier"] == "vertex"
    assert data[FLASH]["capabilities"]["min_class"] == "delinked"
    assert data[LITE]["capabilities"]["supports_temperature"] is False
    assert data[HYDROGEN]["capabilities"]["min_class"] == "delinked"
    assert data[NEON]["capabilities"]["min_class"] == "delinked"        # same rule as the standard models
    assert data[CARBON]["capabilities"]["min_class"] == "delinked"
    assert data[CARBON]["capabilities"]["effort_levels"] == ["low", "medium", "high"]   # no xhigh
    assert GEMMA not in data                                              # disabled (Pre-GA terms)
    # The effort control shows every thinking level that the model accepts.
    assert data[FLASH]["capabilities"]["effort_levels"] == ["low", "medium", "high"]
    assert data[LITE]["capabilities"]["effort_levels"] == ["minimal", "low", "medium", "high"]
    assert data[NEON]["capabilities"]["effort_levels"] == ["low", "medium", "high", "xhigh"]
    assert data[HELIUM]["capabilities"]["effort_levels"] == ["minimal", "low", "medium", "high", "xhigh"]
    assert data[HELIUM]["capabilities"]["min_class"] == "delinked"
    assert all(data[m]["capabilities"]["supports_effort"] for m in (FLASH, LITE, HYDROGEN, NEON, CARBON, HELIUM))
    assert data[FLASH]["capabilities"]["supports_temperature"] is True
    assert data["claude-opus-5-5"]["capabilities"]["min_class"] == "zero"  # allows `none` (GEN-016)
    assert data["glm-5"]["capabilities"]["min_class"] == "zero"            # prod probe 2026-12-18
    assert data["nova-micro"]["capabilities"]["min_class"] is None         # not classified yet


def test_chat_completions_route(vertex_env, fake):
    req = {"model": FLASH, "messages": [{"role": "user", "content": "hi"}]}
    r = svc.post("/v1/chat/completions", json=req)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "Hello" and r.json()["model"] == FLASH
    assert fake.targets[-1].project == ON and fake.calls[-1]["model"] == FLASH

    r = svc.post("/v1/chat/completions", json={**req, "stream": True})
    assert r.status_code == 200 and r.text.rstrip().endswith("data: [DONE]")
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks_of(r.content)) == "Hello"

    # Gemini 4 Hydrogen is on the roster; the disabled hosted Gemma stays unknown.
    assert svc.post("/v1/chat/completions", json={**req, "model": HYDROGEN}).status_code == 200
    assert fake.calls[-1]["config"]["thinking_config"] == {"thinking_level": "MEDIUM", "include_thoughts": True}
    assert svc.post("/v1/chat/completions", json={**req, "model": GEMMA}).status_code == 404
    # No VERTEX_SAFETY_ID_KEY: no label at all (fail closed to "no label").
    assert all("labels" not in c["config"] for c in fake.calls)


def test_the_cache_setting_selects_the_project_on_the_route(vertex_env, fake, monkeypatch):
    monkeypatch.setenv("VERTEX_PROVIDER_CACHE", "off")
    get_settings.cache_clear()
    r = svc.post("/v1/chat/completions", json={"model": LITE, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and fake.targets[-1].project == OFF


def test_a_vertex_failure_is_502(vertex_env, monkeypatch):
    def boom(tg):
        raise RuntimeError("no credentials")

    monkeypatch.setattr(vertex, "_client", boom)
    r = svc.post("/v1/chat/completions", json={"model": FLASH, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502 and "vertex error" in r.json()["detail"]


def test_browser_stream_is_served_by_vertex_and_metered(cap, vertex_env, fake):  # noqa: F811
    rt, pub = cap
    r = cap_client.post("/v1/chat/stream", json=body(FLASH), headers=auth())
    assert r.status_code == 200, r.text
    fr = frames(r.text)
    assert [e for e, _ in fr] == ["start", "text", "text", "usage", "done"]
    assert fr[0][1]["model"] == FLASH and fr[0][1]["served_by"] == "vertex"
    assert (fr[-2][1]["tokens_in"], fr[-2][1]["tokens_out"], fr[-2][1]["cache_read_tokens"]) == (28, 60, 20)
    assert fr[-1][1]["finish_reason"] == "stop"
    (ev,) = pub.events
    assert (ev["backend"], ev["served_by"], ev["status"], ev["model"]) == ("vertex", "vertex", "ok", FLASH)
    assert (ev["tokens_in"], ev["tokens_out"], ev["cache_read_tokens"], ev["cache_write_tokens"]) == (8, 60, 20, 0)
    assert ev["upstream_request_id"] == "resp-1"
    # The browser route sent the messages only: no tools at all, so no grounding.
    assert "tools" not in fake.calls[-1]["config"]


def test_browser_stream_404_when_vertex_is_not_configured(cap, fake):  # noqa: F811
    r = cap_client.post("/v1/chat/stream", json=body(FLASH), headers=auth())
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_model"


def test_panel_count_route_uses_the_vertex_count(cap, vertex_env, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(token_count, "_runtime_count", lambda *a: 42)
    r = cap_client.post("/v1/chat/panel/count", headers=auth(),
                        json={"models": ["claude-opus-5-5", FLASH, LITE], "messages": COUNT_MSGS})
    assert r.status_code == 200, r.text
    assert r.json() == {
        "input_tokens": {"claude-opus-5-5": 42, FLASH: 34, LITE: 34},
        "method": {"claude-opus-5-5": "bedrock_count_tokens", FLASH: "vertex_count_tokens",
                   LITE: "vertex_count_tokens"}}
    assert {c["model"] for c in fake.count_calls} == {FLASH, LITE}

    fake.count_exc = RuntimeError("quota")
    r = cap_client.post("/v1/chat/panel/count", headers=auth(), json={"models": [FLASH, LITE], "messages": COUNT_MSGS})
    assert r.status_code == 503 and r.json()["error"]["code"] == "token_count_unavailable"


# ---- thinking level by profile (Mike, 2026-12-10) -------------------------------------------

def _level(model, **req):
    _, config = vertex.openai_to_genai({"messages": [{"role": "user", "content": "hi"}], **req},
                                       catalog.resolve(model).inference)
    types.GenerateContentConfig(**config)   # the SDK accepts the shape
    assert "thinking_budget" not in json.dumps(config)   # Gemini 2.5 only; Gemini 4 answers 400
    return (config.get("thinking_config") or {}).get("thinking_level")


@pytest.mark.parametrize("model,fast,balanced,deep", [
    (FLASH, "LOW", "MEDIUM", "HIGH"),
    (LITE, "MINIMAL", "MINIMAL", "HIGH"),
    (HYDROGEN, "LOW", "MEDIUM", "HIGH"),
    (NEON, "LOW", "MEDIUM", "HIGH"),
    (HELIUM, "LOW", "MEDIUM", "HIGH"),
])
def test_the_profile_sets_the_thinking_level(model, fast, balanced, deep):
    assert _level(model, profile="fast") == fast
    assert _level(model, profile="balanced") == balanced
    assert _level(model) == balanced                       # the default profile
    assert _level(model, profile="no-such-profile") == balanced
    assert _level(model, profile="deep") == deep


@pytest.mark.parametrize("model,effort,expected", [
    # An explicit effort wins over the profile.
    (FLASH, "high", "HIGH"), (FLASH, "low", "LOW"),
    # A level that the model does not accept moves to the nearest accepted level
    # (Google answers HTTP 400 for the level itself; live probe 2026-12-10).
    (FLASH, "minimal", "LOW"), (FLASH, "none", "LOW"), (FLASH, "xhigh", "HIGH"), (FLASH, "max", "HIGH"),
    (LITE, "minimal", "MINIMAL"), (LITE, "low", "LOW"), (LITE, "max", "HIGH"),
    (HYDROGEN, "minimal", "LOW"), (HYDROGEN, "xhigh", "XHIGH"), (HYDROGEN, "max", "XHIGH"),
    (NEON, "xhigh", "XHIGH"), (NEON, "medium", "MEDIUM"),
    (HELIUM, "minimal", "MINIMAL"), (HELIUM, "none", "MINIMAL"), (HELIUM, "xhigh", "XHIGH"), (HELIUM, "max", "XHIGH"),
])
def test_an_explicit_effort_sets_the_level_inside_what_the_model_accepts(model, effort, expected):
    assert _level(model, profile="fast", reasoning_effort=effort) == expected
    assert _level(model, output_config={"effort": effort}) == expected
    assert _level(model, reasoning_effort=effort.upper()) == expected


def test_an_unknown_effort_falls_back_to_the_profile_and_gemma_gets_no_level():
    assert _level(FLASH, profile="deep", reasoning_effort="extreme") == "HIGH"
    gemma = entry(GEMMA).inference
    for req in ({}, {"reasoning_effort": "high"}):
        _, config = vertex.openai_to_genai({"messages": [{"role": "user", "content": "hi"}], **req}, gemma)
        assert "thinking_config" not in config
    _, config = vertex.openai_to_genai({"messages": [{"role": "user", "content": "hi"}]}, None)
    assert "thinking_config" not in config


def test_every_level_in_the_catalog_is_a_level_google_knows():
    for e in catalog.CATALOG:
        if e.backend != "vertex" or not e.inference:
            continue
        levels = e.inference.thinking_levels
        assert set(levels) <= set(vertex._LEVEL_ORDER), e.public_id
        assert list(levels) == sorted(levels, key=vertex._LEVEL_ORDER.index)   # lowest first
        for prof in e.inference.profiles.values():
            assert not levels or prof.effort in levels, f"{e.public_id}: profile level not accepted by the model"
    # Gemini 4 does not accept MINIMAL (Helium does); only Gemini 4 and Helium have XHIGH.
    assert "minimal" not in catalog.resolve(HYDROGEN).inference.thinking_levels
    assert "xhigh" not in catalog.resolve(FLASH).inference.thinking_levels


# ---- safety identifier (Mike, 2026-12-10) -----------------------------------------------------

def _settings(key=SAFETY_KEY):
    return Settings(vertex_safety_id_key=key)


def test_the_safety_identifier_is_a_stable_keyed_hash_in_the_label_format():
    import re
    uid = "Edf5uvuZxoXwEk9NO8oktwqHLus1"
    sid = vertex.safety_identifier(_settings(), uid)
    assert re.fullmatch(r"[a-z0-9_-]{1,63}", sid) and len(sid) == 32      # Google's label rule
    assert sid == vertex.safety_identifier(_settings(), uid)               # stable for one user
    assert sid != vertex.safety_identifier(_settings(), uid + "x")         # one value for each user
    assert sid != vertex.safety_identifier(_settings("z" * 40), uid)       # the key decides the value
    # Not the uid, not a part of it, and not a plain hash that Google can test a guess against.
    import hashlib
    assert uid.lower() not in sid and sid not in hashlib.sha256(uid.encode()).hexdigest()


@pytest.mark.parametrize("key", ["", "   ", "short-key", "k" * 31])
def test_no_key_or_a_short_key_sends_no_label(key):
    assert vertex.safety_identifier(_settings(key), "some-uid") is None


def test_no_subject_sends_no_label():
    assert vertex.safety_identifier(_settings(), None) is None
    assert vertex.safety_identifier(_settings(), "") is None


def test_the_label_goes_out_and_a_field_of_the_body_is_never_copied():
    req = {"messages": [{"role": "user", "content": "hi"}], "safety_identifier": "mike@example.com",
           "user": "raw-uid-1", "labels": {"safety_identifier": "raw-uid-2"}}
    _, config = vertex.openai_to_genai(req, catalog.resolve(FLASH).inference)
    assert "labels" not in config
    _, config = vertex.openai_to_genai(req, catalog.resolve(FLASH).inference, safety_id="abc123")
    assert config["labels"] == {"safety_identifier": "abc123"}
    types.GenerateContentConfig(**config)
    assert "example.com" not in json.dumps(config) and "raw-uid" not in json.dumps(config)


def test_a_service_client_gets_one_pseudonym_for_each_end_user_it_names():
    assert vertex.service_subject("alpha", {}) == "svc:alpha"
    assert vertex.service_subject("alpha", {"user": " u-42 "}) == "svc:alpha:u-42"
    assert vertex.service_subject("alpha", {"safety_identifier": "a", "user": "b"}) == "svc:alpha:a"
    assert vertex.service_subject("alpha", {"user": 7}) == "svc:alpha"


@pytest.fixture
def safety_env(monkeypatch, vertex_env):
    monkeypatch.setenv("VERTEX_SAFETY_ID_KEY", SAFETY_KEY)
    get_settings.cache_clear()


def test_the_service_route_sends_the_label_and_never_the_raw_value(safety_env, fake):
    req = {"model": FLASH, "messages": [{"role": "user", "content": "hi"}], "user": "mike@example.com"}
    assert svc.post("/v1/chat/completions", json=req).status_code == 200
    assert svc.post("/v1/chat/completions", json={**req, "stream": True}).status_code == 200
    labels = [c["config"]["labels"] for c in fake.calls]
    assert len(labels) == 2 and labels[0] == labels[1] and list(labels[0]) == ["safety_identifier"]
    assert "example.com" not in json.dumps([c["config"] for c in fake.calls])
    other = svc.post("/v1/chat/completions", json={**req, "user": "pat@example.com"})
    assert other.status_code == 200 and fake.calls[-1]["config"]["labels"] != labels[0]


def test_the_browser_stream_sends_the_label_of_the_token_user(cap, safety_env, fake):  # noqa: F811
    r = cap_client.post("/v1/chat/stream", json=body(FLASH), headers=auth())
    assert r.status_code == 200, r.text
    (ev,) = cap[1].events
    sid = fake.calls[-1]["config"]["labels"]["safety_identifier"]
    assert sid == vertex.safety_identifier(get_settings(), ev["sub"]) and ev["sub"].lower() not in sid


def test_the_browser_stream_sends_no_label_without_the_key(cap, vertex_env, fake):  # noqa: F811
    assert cap_client.post("/v1/chat/stream", json=body(FLASH), headers=auth()).status_code == 200
    assert "labels" not in fake.calls[-1]["config"]


# ---- the thinking level that the user sets (reasoning_effort) -----------------------------------

@pytest.mark.parametrize("model,level", [(FLASH, "low"), (LITE, "minimal"), (HYDROGEN, "xhigh"),
                                         (NEON, "xhigh"), (CARBON, "high")])
def test_the_browser_stream_sends_the_level_the_user_set(cap, vertex_env, fake, model, level):  # noqa: F811
    r = cap_client.post("/v1/chat/stream", json=body(model, reasoning_effort=level), headers=auth())
    assert r.status_code == 200, r.text
    assert fake.calls[-1]["config"]["thinking_config"] == {"thinking_level": level.upper(), "include_thoughts": True}


def test_the_browser_stream_uses_the_profile_default_with_no_level(cap, vertex_env, fake):  # noqa: F811
    for extra in ({}, {"reasoning_effort": None}):
        assert cap_client.post("/v1/chat/stream", json=body(HYDROGEN, **extra), headers=auth()).status_code == 200
        assert fake.calls[-1]["config"]["thinking_config"] == {"thinking_level": "MEDIUM", "include_thoughts": True}   # balanced


@pytest.mark.parametrize("model,level", [(FLASH, "minimal"), (FLASH, "xhigh"), (CARBON, "xhigh"),
                                         (HYDROGEN, "minimal"), (FLASH, "LOW"), (FLASH, "max"), (FLASH, "bogus")])
def test_a_level_the_model_does_not_accept_is_refused_before_the_call(cap, vertex_env, fake, model, level):  # noqa: F811
    r = cap_client.post("/v1/chat/stream", json=body(model, reasoning_effort=level), headers=auth())
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_reasoning_effort", r.text
    for lv in catalog.resolve(model).capabilities()["effort_levels"]:
        assert lv in r.json()["error"]["message"]                     # the answer names the accepted values
    assert fake.calls == [] and cap[1].events == []                   # no upstream call, nothing billed


@pytest.mark.parametrize("bad", [3, "", ["low"], {"effort": "low"}, "x" * 17])
def test_a_level_that_is_not_a_short_string_is_a_bad_request(cap, vertex_env, fake, bad):  # noqa: F811
    r = cap_client.post("/v1/chat/stream", json=body(FLASH, reasoning_effort=bad), headers=auth())
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_request" and fake.calls == []


def test_the_accepted_levels_are_the_levels_models_lists():
    for e in catalog.enabled_models():
        caps = e.capabilities()
        levels = caps["effort_levels"] if caps["supports_effort"] else []
        for lv in levels:
            assert e.effort_error(lv) is None
        assert e.effort_error("no-such-level") is not None
        if not levels:
            assert "no reasoning_effort control" in e.effort_error("low")


def test_the_service_route_still_moves_a_level_to_the_nearest_accepted_one(vertex_env, fake):
    # /v1/chat/completions (bots, OpenAI clients): "max" and "minimal" are not an error.
    req = {"model": CARBON, "messages": [{"role": "user", "content": "hi"}]}
    assert svc.post("/v1/chat/completions", json={**req, "reasoning_effort": "max"}).status_code == 200
    assert fake.calls[-1]["config"]["thinking_config"] == {"thinking_level": "HIGH", "include_thoughts": True}
    assert svc.post("/v1/chat/completions", json={**req, "reasoning_effort": "minimal"}).status_code == 200
    assert fake.calls[-1]["config"]["thinking_config"] == {"thinking_level": "LOW", "include_thoughts": True}


# ---- Gemma 4 26B hosted by Google ---------------------------------------------------------------

def test_the_hosted_gemma_counts_with_the_local_tokenizer_and_not_with_vertex(fake, monkeypatch):
    e = entry(GEMMA)
    assert not token_count.has_real_count(e) and e.local_tokenizer == "gemma-4-vertex"
    # Text tokens faked as 1 for each word: the rule adds 5 for each message and 8.
    monkeypatch.setattr(token_count.local_tokens, "_load", lambda name: (lambda text: len(text.split())))
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say A"}]
    c = token_count.count_one(e, msgs, "us-east-1", vertex_target=TG)
    assert (c.input_tokens, c.method) == (4 + 2 * 5 + 8, "hf_tokenizer")
    assert fake.count_calls == []      # Vertex countTokens answers 404 for this model


def test_the_hosted_gemma_rule_matches_the_billed_counts_of_the_probe():
    # Probe 2026-12-10: billed promptTokenCount - text tokens for 1, 3, 5 messages
    # and for a system message + 1, + 3 messages.
    rule = token_count.local_tokens.RULES["gemma-4-vertex"]
    for messages, overhead in ((1, 13), (3, 23), (5, 33), (2, 18), (4, 28)):
        assert rule.per_message * messages + rule.fixed == overhead


# ---- a small output limit cannot pay for thinking (2026-12-29) -------------------------------

@pytest.mark.parametrize("model", [FLASH, HYDROGEN, NEON, HELIUM, CARBON])
@pytest.mark.parametrize("effort", ["medium", "high"])
def test_a_small_output_limit_lowers_the_thinking_level_to_low(model, effort):
    # A summary step sends a 4,000-token limit. Thought tokens count in the
    # limit, and at MEDIUM or HIGH the answer was empty on every call.
    assert _level(model, reasoning_effort=effort, max_tokens=4000) == "LOW"
    assert _level(model, reasoning_effort=effort, max_completion_tokens=4000) == "LOW"


def test_a_small_output_limit_uses_the_highest_accepted_level_under_low():
    from types import SimpleNamespace
    assert vertex._level_for_limit("HIGH", 4000, SimpleNamespace(thinking_levels=("minimal", "high"))) == "MINIMAL"
    # No level at or under LOW: the lowest accepted level.
    assert vertex._level_for_limit("HIGH", 4000, SimpleNamespace(thinking_levels=("medium", "high"))) == "MEDIUM"
    assert _level(LITE, reasoning_effort="high", max_tokens=4000) == "LOW"


def test_NEGATIVE_CONTROL_a_profile_limit_does_not_lower_an_explicit_level():
    # The fast profile gives 4,096. The request sends no limit, so the explicit level stays.
    assert _level(CARBON, profile="fast", reasoning_effort="high") == "HIGH"


@pytest.mark.parametrize("limit", [8192, 16000, 32000])
def test_NEGATIVE_CONTROL_a_limit_at_or_above_the_threshold_keeps_the_level(limit):
    assert _level(CARBON, reasoning_effort="high", max_tokens=limit) == "HIGH"
    assert _level(NEON, reasoning_effort="medium", max_tokens=limit) == "MEDIUM"


def test_NEGATIVE_CONTROL_a_small_limit_never_raises_a_level():
    assert _level(CARBON, reasoning_effort="low", max_tokens=4000) == "LOW"
    assert _level(LITE, reasoning_effort="minimal", max_tokens=100) == "MINIMAL"


def test_the_default_profile_limit_keeps_its_level():
    # No limit on the request: the balanced profile gives 8,192 and MEDIUM.
    assert _level(CARBON) == "MEDIUM"


# ---- HTTP/2 ping ----------------------------------------------------------------------------

class _FakeNet:
    def __init__(self, fail=False):
        self.written: list[bytes] = []
        self.fail = fail

    async def write(self, data, timeout=None):
        if self.fail:
            raise OSError("broken pipe")
        self.written.append(data)


def _h2_conn(open_call=True, fail=False):
    import h2.config
    import h2.connection
    from types import SimpleNamespace
    state = h2.connection.H2Connection(h2.config.H2Configuration(client_side=True))
    state.initiate_connection()
    state.data_to_send()  # the preface is not part of the check
    inner = SimpleNamespace(_h2_state=state, _events={1: []} if open_call else {},
                            _write_lock=asyncio.Lock(), _network_stream=_FakeNet(fail))
    return SimpleNamespace(_connection=inner)


def test_ping_goes_to_each_http2_connection_with_an_open_call():
    import h2.config
    import h2.connection
    import h2.events
    from types import SimpleNamespace

    async def go():
        busy, idle = _h2_conn(), _h2_conn(open_call=False)
        http11 = SimpleNamespace(_connection=SimpleNamespace())
        not_connected = SimpleNamespace(_connection=None)
        pool = SimpleNamespace(connections=[busy, idle, http11, not_connected])
        assert await vertex._ping_open_streams(pool) == 1
        assert idle._connection._network_stream.written == []
        return b"".join(busy._connection._network_stream.written)

    wire = asyncio.run(go())
    # A real HTTP/2 server reads the bytes as one PING frame.
    server = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
    server.initiate_connection()
    client = h2.connection.H2Connection(h2.config.H2Configuration(client_side=True))
    client.initiate_connection()
    events = server.receive_data(client.data_to_send() + wire)
    assert sum(isinstance(e, h2.events.PingReceived) for e in events) == 1


def test_a_failed_ping_does_not_raise(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(vertex, "_ping_warned", False)
    pool = SimpleNamespace(connections=[_h2_conn(fail=True), _h2_conn()])
    assert asyncio.run(vertex._ping_open_streams(pool)) == 1
    assert asyncio.run(vertex._ping_open_streams(SimpleNamespace())) == 0


def test_ping_seconds_setting(monkeypatch, vertex_env):
    assert vertex._ping_seconds("20") == 20.0 and vertex._ping_seconds(" 7.5 ") == 7.5
    assert vertex._ping_seconds("") == 0.0 and vertex._ping_seconds("-3") == 0.0 and vertex._ping_seconds("x") == 0.0
    assert vertex.target(get_settings()).http2_ping_seconds == 0.0  # off by default
    monkeypatch.setenv("VERTEX_HTTP2_PING_SECONDS", "20")
    get_settings.cache_clear()
    assert vertex.target(get_settings()).http2_ping_seconds == 20.0


def test_client_uses_http2_only_when_the_ping_is_on(monkeypatch):
    from google.auth.credentials import AnonymousCredentials
    monkeypatch.setattr(vertex, "_credentials", lambda tg: AnonymousCredentials())
    monkeypatch.setattr(vertex, "_clients", {})
    off = vertex._client(vertex.Target(project="p-off"))
    on = vertex._client(vertex.Target(project="p-on", http2_ping_seconds=20.0))
    args_off = off._api_client._http_options.async_client_args or {}
    args_on = on._api_client._http_options.async_client_args or {}
    assert "transport" not in args_off
    transport = args_on["transport"]
    assert type(transport).__name__ == "PingTransport"
    # The SDK's async client must use this transport, and the pool must be HTTP/2.
    assert on._api_client._async_httpx_client._transport is transport
    assert transport._pool._http2 is True
