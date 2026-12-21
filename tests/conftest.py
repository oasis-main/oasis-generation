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
