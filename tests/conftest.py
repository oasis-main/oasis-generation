import json

import pytest

from oasis_generation import org_spend
from oasis_generation.config import get_settings

RUNNER_URL_ENV = "OASIS_GENERATION_UPSTREAM_BASE_URL"


@pytest.fixture(autouse=True)
def _fresh_spend_pools():
    """Spend pools are process-wide; each test starts with none."""
    org_spend.set_active(None)
    yield
    org_spend.set_active(None)


@pytest.fixture(autouse=True)
def _runner_address_set(monkeypatch):
    """Tests run as the Mac gateway does: the compose file sets the runner
    address, so the runner models are served. tests/test_runner_models_cloud.py
    removes it to test the cloud gateways."""
    monkeypatch.setenv(RUNNER_URL_ENV, "http://model-runner.docker.internal/engines/llama.cpp/v1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()



def converse_events(resp: dict) -> list[dict]:
    """The ConverseStream events of one converse() response (test double)."""
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    for i, block in enumerate(((resp.get("output") or {}).get("message") or {}).get("content") or []):
        if "text" in block:
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": block["text"]}}})
        elif "toolUse" in block:
            tu = block["toolUse"]
            events.append({"contentBlockStart": {"contentBlockIndex": i, "start": {
                "toolUse": {"toolUseId": tu.get("toolUseId"), "name": tu.get("name")}}}})
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {
                "toolUse": {"input": json.dumps(tu.get("input") or {})}}}})
        elif "reasoningContent" in block:
            rt = block["reasoningContent"].get("reasoningText") or {}
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {
                "reasoningContent": {"text": rt.get("text", "")}}}})
        events.append({"contentBlockStop": {"contentBlockIndex": i}})
    events.append({"messageStop": {"stopReason": resp.get("stopReason")}})
    events.append({"metadata": {"usage": resp.get("usage") or {}}})
    return events


class StreamFromConverse:
    """Mixin for a fake Bedrock client that defines converse() only: the gateway
    opens a stream for each call, so converse_stream() replays that response."""

    def converse_stream(self, **kw):
        resp = self.converse(**kw)
        out = {"stream": iter(converse_events(resp))}
        if resp.get("ResponseMetadata"):
            out["ResponseMetadata"] = resp["ResponseMetadata"]
        return out
