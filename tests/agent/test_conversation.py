"""Tests d'importabilité pour les modules de l'agent."""

from __future__ import annotations


def test_conversation_manager_importable() -> None:
    from app.agent.conversation import ConversationManager

    assert ConversationManager is not None


def test_models_importable() -> None:
    from app.agent.models import (
        AgentResponse,
        ArchitectureRequirements,
        CloudProvider,
        ConversationContext,
        ConversationState,
        Message,
    )

    assert ConversationState.GATHERING_INFO.value == "gathering_info"
    assert CloudProvider.AWS.value == "aws"
