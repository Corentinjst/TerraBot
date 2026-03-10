"""Tests pour les prompts système de TerraBot."""

from __future__ import annotations


def test_module_importable() -> None:
    from app.agent import prompts

    assert isinstance(prompts.SYSTEM_PROMPT, str)
    assert isinstance(prompts.EXTRACTION_PROMPT, str)
    assert isinstance(prompts.PROPOSAL_PROMPT, str)
    assert len(prompts.SYSTEM_PROMPT) > 0


def test_system_prompt_contains_requirements_instruction() -> None:
    """Le SYSTEM_PROMPT doit instruire le modèle à générer un bloc <requirements>."""
    from app.agent.prompts import SYSTEM_PROMPT

    assert "<requirements>" in SYSTEM_PROMPT


def test_extraction_prompt_mentions_json() -> None:
    """L'EXTRACTION_PROMPT doit demander du JSON."""
    from app.agent.prompts import EXTRACTION_PROMPT

    assert "JSON" in EXTRACTION_PROMPT or "json" in EXTRACTION_PROMPT


def test_proposal_prompt_has_placeholders() -> None:
    """Le PROPOSAL_PROMPT doit contenir les placeholders {requirements} et {pricing_data}."""
    from app.agent.prompts import PROPOSAL_PROMPT

    assert "{requirements}" in PROPOSAL_PROMPT
    assert "{pricing_data}" in PROPOSAL_PROMPT
