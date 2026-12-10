"""MODEL_ALLOWLIST: a deployment serves only the named models."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from oasis_generation import catalog

CLAUDE = "claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5"


def test_no_list_serves_every_enabled_model(monkeypatch):
    monkeypatch.delenv(catalog.MODEL_ALLOWLIST_ENV, raising=False)
    ids = {m.public_id for m in catalog.enabled_models()}
    assert ids == {m.public_id for m in catalog.CATALOG if m.enabled}
    assert catalog.resolve("glm-5") is not None
    monkeypatch.setenv(catalog.MODEL_ALLOWLIST_ENV, " , ")
    assert catalog.model_allowlist() is None
    assert {m.public_id for m in catalog.enabled_models()} == ids


def test_list_limits_the_models_and_resolve(monkeypatch):
    monkeypatch.setenv(catalog.MODEL_ALLOWLIST_ENV, f" {CLAUDE} ")
    assert [m.public_id for m in catalog.enabled_models()] == ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    assert catalog.resolve("claude-sonnet-5-5") is not None
    for other in ("glm-5", "gpt-6-astra", "gemini-3.8-flash", "claude-opus-4-8"):
        assert catalog.resolve(other) is None


def test_list_never_serves_a_disabled_model(monkeypatch):
    disabled = next(m.public_id for m in catalog.CATALOG if not m.enabled)
    monkeypatch.setenv(catalog.MODEL_ALLOWLIST_ENV, f"{disabled},claude-opus-5-5")
    assert catalog.resolve(disabled) is None
    assert [m.public_id for m in catalog.enabled_models()] == ["claude-opus-5-5"]
    assert catalog.allowlist_problems() == [f"{disabled}: not an enabled model"]


def test_problems_name_a_missing_count_sister():
    assert catalog.allowlist_problems({}) == []
    assert catalog.allowlist_problems({catalog.MODEL_ALLOWLIST_ENV: CLAUDE}) == []
    assert catalog.allowlist_problems({catalog.MODEL_ALLOWLIST_ENV: "claude-sonnet-5-5,nope"}) == [
        "nope: not an enabled model",
        "claude-sonnet-5-5: count_with claude-opus-5-5 is not on the list",
    ]


def test_every_claude_model_list_for_prod_has_no_problem():
    ids = ",".join(m.public_id for m in catalog.CATALOG if m.enabled and m.provider == "anthropic")
    assert catalog.allowlist_problems({catalog.MODEL_ALLOWLIST_ENV: ids}) == []


def test_models_route_shows_only_the_listed_models(monkeypatch):
    from oasis_generation import main

    monkeypatch.setenv(catalog.MODEL_ALLOWLIST_ENV, CLAUDE)
    data = main._local_models(main.get_settings())["data"]
    assert [m["id"] for m in data] == ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
