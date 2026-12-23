"""A failed Vertex call is visible in the usage ledger (2026-12-21).

On 2026-12-20 23:19 UTC an agent client's Gemini turn failed twice with Google's
400 "Requests ending with a model turn are not supported." The ledger rows said
status 200, finish_reason "stop", stop_reason "gateway_error" and nothing else,
and the gateway log with the error was lost when the container was recreated.

These tests pin the new fields of a failed row: Google's error text (capped),
finish_reason "error", the upstream status, and the role/part shape of the
request. The shape must never carry content: no text, tool name, argument or
tool result.
"""
import json
import logging

from fastapi.testclient import TestClient
from google.genai import errors

from oasis_generation import main, vertex
from oasis_generation.config import get_settings

from test_vertex import FakeClient, chunks_of, run_stream

NEON = "gemini-4-neon"
ON, OFF = "proj-cache-on", "proj-cache-off"
svc = TestClient(main.app)

# Marker strings: none of them may reach the ledger row or the log line.
SECRETS = ("SECRET-SYSTEM", "SECRET-USER", "SECRET-ARG", "SECRET-RESULT", "secret_tool")

MODEL_TURN_400 = errors.ClientError(400, {"error": {
    "code": 400, "message": "Requests ending with a model turn are not supported.",
    "status": "INVALID_ARGUMENT"}})

TOOL_TURN = {
    "model": NEON, "stream": True,
    "messages": [
        {"role": "system", "content": "SECRET-SYSTEM"},
        {"role": "user", "content": "SECRET-USER"},
        {"role": "assistant", "content": None, "reasoning_content": "SECRET-USER thinking",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "secret_tool", "arguments": json.dumps({"q": "SECRET-ARG"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "SECRET-RESULT"},
    ],
}


def setup_function() -> None:
    get_settings.cache_clear()


def _env(monkeypatch, tmp_path, exc):
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_ON", ON)
    monkeypatch.setenv("VERTEX_PROJECT_CACHE_OFF", OFF)
    get_settings.cache_clear()
    monkeypatch.setattr(main, "USAGE_LOG", str(tmp_path / "usage" / "requests.jsonl"))
    f = FakeClient(open_exc=exc)
    monkeypatch.setattr(vertex, "_client", lambda tg: f)
    return f


def _rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "usage" / "requests.jsonl").read_text().splitlines()]


def test_a_failed_vertex_stream_row_has_the_error_status_and_shape(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, MODEL_TURN_400)
    r = svc.post("/v1/chat/completions", json=TOOL_TURN)
    assert r.status_code == 200  # the role chunk went out before Google answered

    # The client stream is unchanged: one error frame, then finish_reason "stop".
    ch = chunks_of(r.content)
    assert sum(1 for c in ch if "error" in c) == 1
    assert ch[-1]["choices"][0]["finish_reason"] == "stop"

    [row] = _rows(tmp_path)
    assert row["backend"] == "vertex" and row["model"] == NEON
    assert row["status"] == 400
    assert row["stop_reason"] == "gateway_error"
    assert row["finish_reason"] == "error"
    assert "Requests ending with a model turn are not supported." in row["error"]
    assert row["request_shape"] == [
        {"role": "user", "parts": [["text", len("SECRET-USER")]]},
        {"role": "model", "parts": [["function_call", len(json.dumps({"q": "SECRET-ARG"}))]]},
        {"role": "user", "parts": [["function_response", len(json.dumps({"result": "SECRET-RESULT"}))]]},
    ]
    dumped = json.dumps(row)
    assert not [s for s in SECRETS if s in dumped]


def test_the_error_text_is_capped(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, RuntimeError("x" * 5000))
    svc.post("/v1/chat/completions", json=TOOL_TURN)
    [row] = _rows(tmp_path)
    assert len(row["error"]) == vertex.ERROR_TEXT_MAX
    assert row["status"] == 502  # no upstream status: credentials, network or SDK


def test_a_good_vertex_row_has_no_failure_fields(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, None)
    r = svc.post("/v1/chat/completions", json={"model": NEON, "stream": True,
                                               "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    [row] = _rows(tmp_path)
    assert row["status"] == 200 and row["finish_reason"] == "stop"
    assert "error" not in row and "request_shape" not in row


def test_the_outcome_of_a_failed_stream(monkeypatch):
    monkeypatch.setattr(vertex, "_client", lambda tg: FakeClient(open_exc=MODEL_TURN_400))
    outcome: dict = {}
    run_stream(TOOL_TURN, outcome)
    assert outcome["finish_reason"] == "error"
    assert outcome["upstream_status"] == 400
    assert [c["role"] for c in outcome["request_shape"]] == ["user", "model", "user"]


def test_request_shape_names_kinds_and_sizes_only():
    contents = [
        {"role": "user", "parts": [{"text": "SECRET-USER"},
                                   {"inline_data": {"mime_type": "image/png", "data": b"\x89PNG1234"}}]},
        {"role": "model", "parts": [{"text": "SECRET-USER plan", "thought": True},
                                    {"function_call": {"name": "secret_tool", "args": {"q": "SECRET-ARG"}},
                                     "thought_signature": b"sig"}]},
        {"role": "user", "parts": [{"function_response": {"name": "secret_tool",
                                                          "response": {"result": "SECRET-RESULT"}}},
                                   {"file_data": {"file_uri": "gs://SECRET-USER"}}]},
    ]
    shape = vertex.request_shape(contents)
    assert shape == [
        {"role": "user", "parts": [["text", 11], ["inline_data", 8]]},
        {"role": "model", "parts": [["thought", 16], ["function_call", len(json.dumps({"q": "SECRET-ARG"}))]]},
        {"role": "user", "parts": [["function_response", len(json.dumps({"result": "SECRET-RESULT"}))],
                                   ["other", 0]]},
    ]
    text = json.dumps(shape) + vertex.shape_text(shape)
    assert not [s for s in SECRETS if s in text]
    assert vertex.shape_text(shape).startswith("user[text:11,inline_data:8] model[thought:16,")
    assert vertex.request_shape(None) == [] and vertex.shape_text([]) == "-"


def test_the_failure_log_line_has_the_shape_and_no_content(monkeypatch, caplog):
    monkeypatch.setattr(vertex, "_client", lambda tg: FakeClient(open_exc=MODEL_TURN_400))
    with caplog.at_level(logging.ERROR, logger=vertex.logger.name):
        run_stream(TOOL_TURN, {})
    [rec] = [r for r in caplog.records if "vertex stream() failed" in r.getMessage()]
    msg = rec.getMessage()
    assert "status=400" in msg and "shape=user[text:11] model[function_call:" in msg
    assert not [s for s in SECRETS if s in msg]


def test_upstream_status():
    assert vertex.upstream_status(MODEL_TURN_400) == 400
    assert vertex.upstream_status(RuntimeError("no credentials")) == 502
