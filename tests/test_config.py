"""Tests unitaires pour `app.config`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def test_settings_loads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Les variables d'environnement sont bien lues et typées."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("INFRACOST_API_KEY", "ic-test")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
    monkeypatch.setenv("CONVERSATION_MEMORY_LIMIT", "7")
    monkeypatch.setenv("USE_MOCK_INFRACOST", "true")

    settings = get_settings()

    assert settings.anthropic_api_key.get_secret_value() == "sk-test"
    assert settings.claude_model == "claude-sonnet-4-20250514"
    assert settings.conversation_memory_limit == 7
    assert settings.use_mock_infracost is True


def test_missing_infracost_key_raises_when_mock_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Si `use_mock_infracost` est False, l'absence de clé Infracost doit planter."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("INFRACOST_API_KEY", raising=False)
    monkeypatch.setenv("USE_MOCK_INFRACOST", "false")

    with pytest.raises(ValidationError, match="INFRACOST_API_KEY"):
        # On instancie directement pour contourner un éventuel .env local.
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deux appels successifs à `get_settings()` retournent la même instance."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("USE_MOCK_INFRACOST", "true")

    first = get_settings()
    second = get_settings()

    assert first is second


def test_missing_anthropic_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """La clé Anthropic est obligatoire quelle que soit la config Infracost."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("USE_MOCK_INFRACOST", "true")

    with pytest.raises(ValidationError):
        # On instancie directement pour contourner un éventuel .env local.
        Settings(_env_file=None)  # type: ignore[call-arg]
