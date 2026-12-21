"""Runner models on a gateway with no runner address (the cloud gateways).

Decision 2026-12-21: the cloud gateway must not list gemma-4-12b-coder and
gemma-4-12b-agentic until the on-demand Modal and Scaleway runner works there.
The cloud gateways do not set OASIS_GENERATION_UPSTREAM_BASE_URL; the Mac
compose file does.
"""
from fastapi.testclient import TestClient

from conftest import RUNNER_URL_ENV
from oasis_generation.catalog import CATALOG
from oasis_generation.config import Settings, get_settings
from oasis_generation.main import app

client = TestClient(app)
RUNNER_IDS = sorted(m.public_id for m in CATALOG if m.enabled and m.backend == "runner")


def _ids() -> list[str]:
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    return [m["id"] for m in resp.json()["data"]]


def test_the_two_gemma_models_are_runner_models():
    assert {"gemma-4-12b-coder", "gemma-4-12b-agentic"} <= set(RUNNER_IDS)


def test_runner_configured_only_when_the_address_is_set(monkeypatch):
    assert Settings().runner_configured is True
    monkeypatch.delenv(RUNNER_URL_ENV)
    assert Settings().runner_configured is False


def test_cloud_gateway_hides_runner_models(monkeypatch):
    monkeypatch.delenv(RUNNER_URL_ENV)
    get_settings.cache_clear()
    ids = _ids()
    assert not set(RUNNER_IDS) & set(ids)
    assert "claude-haiku-5-5" in ids  # other backends stay


def test_cloud_gateway_refuses_a_runner_model(monkeypatch):
    monkeypatch.delenv(RUNNER_URL_ENV)
    get_settings.cache_clear()
    body = {"model": "gemma-4-12b-coder", "messages": [{"role": "user", "content": "hi"}]}
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 404


def test_mac_gateway_lists_runner_models():
    ids = _ids()
    assert set(RUNNER_IDS) <= set(ids)
