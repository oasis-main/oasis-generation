import pytest

from oasis_generation import org_spend


@pytest.fixture(autouse=True)
def _fresh_spend_pools():
    """Spend pools are process-wide; each test starts with none."""
    org_spend.set_active(None)
    yield
    org_spend.set_active(None)
