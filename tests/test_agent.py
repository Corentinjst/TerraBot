"""Tests complets de l'agent conversationnel TerraBot.

Couvre les modeles de donnees, le contexte de conversation et les modeles
de reponse. Les tests de la machine a etats et du routing LangGraph
sont dans test_orchestration.py.
"""

from __future__ import annotations

import os
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent.models import (
    AgentResponse,
    ArchitectureRequirements,
    CloudProvider,
    ConversationContext,
    ConversationState,
    Message,
    ServiceType,
    normalize_service_name,
)


# ======================================================================
# Tests des modeles
# ======================================================================

class TestArchitectureRequirements:
    """Tests pour ArchitectureRequirements.is_complete."""

    def test_is_complete_false_when_empty(self) -> None:
        reqs = ArchitectureRequirements()
        assert reqs.is_complete is False

    def test_is_complete_true_with_provider_region_services(self) -> None:
        reqs = ArchitectureRequirements(
            providers=[CloudProvider.AWS],
            regions=["eu-west-1"],
            services_needed=["compute", "database"],
        )
        assert reqs.is_complete is True

    def test_is_complete_true_with_provider_region_budget(self) -> None:
        reqs = ArchitectureRequirements(
            providers=[CloudProvider.GCP],
            regions=["us-central1"],
            budget_usd_month=Decimal("200"),
        )
        assert reqs.is_complete is True

    def test_is_complete_false_missing_region(self) -> None:
        reqs = ArchitectureRequirements(
            providers=[CloudProvider.AWS],
            budget_usd_month=Decimal("500"),
        )
        assert reqs.is_complete is False

    def test_is_complete_false_missing_provider(self) -> None:
        reqs = ArchitectureRequirements(
            regions=["eu-west-1"],
            services_needed=["compute"],
        )
        assert reqs.is_complete is False

    def test_is_complete_false_missing_budget_and_services(self) -> None:
        reqs = ArchitectureRequirements(
            providers=[CloudProvider.AWS],
            regions=["eu-west-1"],
        )
        assert reqs.is_complete is False

    def test_is_complete_true_with_only_unpriced_services(self) -> None:
        """Une demande 100% non tarifable doit quand meme avancer dans le graphe."""
        reqs = ArchitectureRequirements(
            providers=[CloudProvider.AWS],
            regions=["eu-west-1"],
            services_needed=["OpenSearch (recherche vectorielle)"],
        )
        assert reqs.services_needed == []
        assert reqs.unpriced_services == ["OpenSearch (recherche vectorielle)"]
        assert reqs.is_complete is True


class TestServiceNormalization:
    """Tests de la normalisation des noms de services libres vers ServiceType."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # Valeurs canoniques (insensibles a la casse)
            ("compute", ServiceType.COMPUTE),
            ("Database", ServiceType.DATABASE),
            ("STORAGE", ServiceType.STORAGE),
            ("cache", ServiceType.CACHE),
            # Noms verbeux extraits par le LLM (cas reels des logs)
            ("compute (EC2 for backend app)", ServiceType.COMPUTE),
            ("compute (EC2 pour app + MariaDB)", ServiceType.COMPUTE),
            # Synonymes EN/FR
            ("EC2", ServiceType.COMPUTE),
            ("virtual machine", ServiceType.COMPUTE),
            ("serveur web", ServiceType.COMPUTE),
            ("RDS MySQL", ServiceType.DATABASE),
            ("base de données PostgreSQL", ServiceType.DATABASE),
            ("bucket S3", ServiceType.STORAGE),
            ("stockage objet", ServiceType.STORAGE),
            ("Redis", ServiceType.CACHE),
            # "redis database" doit etre classe cache, pas database
            ("redis database", ServiceType.CACHE),
        ],
    )
    def test_normalize_known_services(
        self, raw: str, expected: ServiceType
    ) -> None:
        assert normalize_service_name(raw) is expected

    @pytest.mark.parametrize(
        "raw",
        [
            "OpenSearch (recherche vectorielle managée)",
            "CDN CloudFront",
            "load balancer",
            "files d'attente SQS",
        ],
    )
    def test_normalize_unknown_services_returns_none(self, raw: str) -> None:
        assert normalize_service_name(raw) is None

    def test_validator_splits_priced_and_unpriced(self) -> None:
        """Le validator Pydantic route chaque service vers le bon champ."""
        reqs = ArchitectureRequirements(
            services_needed=[
                "compute (EC2 for backend app)",
                "compute (EC2 for MariaDB)",  # doublon apres normalisation
                "search (Amazon OpenSearch)",
            ],
        )
        assert reqs.services_needed == [ServiceType.COMPUTE]  # deduplique
        assert reqs.unpriced_services == ["search (Amazon OpenSearch)"]

    def test_validator_accepts_enum_members(self) -> None:
        """Les ServiceType deja normalises passent tels quels."""
        reqs = ArchitectureRequirements(
            services_needed=[ServiceType.DATABASE, "storage"],
        )
        assert reqs.services_needed == [ServiceType.DATABASE, ServiceType.STORAGE]
        assert reqs.unpriced_services == []

    def test_validator_deduplicates_unpriced(self) -> None:
        reqs = ArchitectureRequirements(
            services_needed=["CDN", "CDN"],
        )
        assert reqs.unpriced_services == ["CDN"]


class TestConversationContext:
    """Tests pour ConversationContext.to_messages_list."""

    def test_to_messages_list_truncates(self, mock_settings) -> None:
        """Verifie la troncature aux N derniers echanges."""
        ctx = ConversationContext()
        for i in range(15):
            ctx.history.append(Message(role="user", content=f"msg {i}"))
            ctx.history.append(Message(role="assistant", content=f"reply {i}"))

        messages = ctx.to_messages_list()
        assert len(messages) <= mock_settings.conversation_memory_limit * 2

    def test_to_messages_list_starts_with_user(self, mock_settings) -> None:
        """Verifie que la liste tronquee commence toujours par un message user."""
        ctx = ConversationContext()
        ctx.history.append(Message(role="assistant", content="Bienvenue"))
        ctx.history.append(Message(role="user", content="Bonjour"))
        ctx.history.append(Message(role="assistant", content="Comment puis-je aider ?"))

        messages = ctx.to_messages_list()
        assert messages[0]["role"] == "user"

    def test_to_messages_list_empty(self, mock_settings) -> None:
        """Contexte vide → liste vide."""
        ctx = ConversationContext()
        assert ctx.to_messages_list() == []


# ======================================================================
# Tests du ConversationManager (facade LangGraph)
# ======================================================================


class TestConversationManagerFacade:
    """Tests du ConversationManager comme facade sur le graphe LangGraph."""

    @patch("app.agent.nodes._get_llm")
    async def test_send_message_returns_agent_response(
        self, mock_get_llm: MagicMock, mock_settings
    ) -> None:
        """send_message retourne un AgentResponse valide."""
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            side_effect=[
                MagicMock(content="Quel provider cloud souhaitez-vous utiliser ?"),
                MagicMock(
                    content=(
                        '{"providers": [], "regions": [], "budget_usd_month": null, '
                        '"services_needed": [], "availability": null, "extra_constraints": []}'
                    )
                ),
            ]
        )
        mock_get_llm.return_value = mock_llm

        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        response = await manager.send_message("Bonjour")

        assert isinstance(response, AgentResponse)
        assert response.message != ""
        assert isinstance(response.state, ConversationState)
        assert isinstance(response.requirements, ArchitectureRequirements)

    async def test_stream_message_skips_internal_llm_chunks(
        self, mock_settings
    ) -> None:
        """Les chunks tagues INTERNAL_LLM_TAG ne sont pas streames vers le chat.

        Reproduit la fuite du 2026-07-02 : le fallback EXTRACTION_PROMPT
        s'execute dans gather_requirements (noeud user-facing) et son JSON
        etait streame a la suite du message conversationnel.
        """
        from langchain_core.messages import AIMessage

        from app.agent.conversation import ConversationManager
        from app.agent.nodes import INTERNAL_LLM_TAG

        def make_event(content: str, tags: list[str] | None = None) -> dict:
            chunk = MagicMock()
            chunk.content = content
            return {
                "event": "on_chat_model_stream",
                "metadata": {"langgraph_node": "gather_requirements"},
                "tags": tags or [],
                "data": {"chunk": chunk},
            }

        events = [
            make_event("Sur quel provider "),
            make_event("souhaites-tu deployer ?"),
            # Fallback extraction : meme noeud, mais tague interne
            make_event('```json {"providers": []', tags=[INTERNAL_LLM_TAG]),
            make_event(', "services_needed": ["database"]}', tags=[INTERNAL_LLM_TAG]),
        ]

        class _FakeGraph:
            async def astream_events(self, state, version):
                for ev in events:
                    yield ev

            async def ainvoke(self, state):
                return {
                    **state,
                    "messages": list(state["messages"])
                    + [AIMessage(content="Sur quel provider souhaites-tu deployer ?")],
                }

        manager = ConversationManager(settings=mock_settings)
        manager._graph = _FakeGraph()

        streamed = "".join(
            [token async for token in manager.stream_message("Un help center RAG")]
        )

        assert "Sur quel provider souhaites-tu deployer ?" in streamed
        assert "json" not in streamed
        assert "providers" not in streamed

    @patch("app.agent.nodes._get_llm")
    async def test_requirements_block_stripped_from_display(
        self, mock_get_llm: MagicMock, mock_settings
    ) -> None:
        """Le bloc <requirements> ne doit pas apparaitre dans message."""
        mock_llm = AsyncMock()
        # Requirements incomplets (pas de region) pour que le graphe
        # s'arrete a gather_requirements sans continuer a fetch_pricing
        mock_llm.ainvoke = AsyncMock(
            return_value=MagicMock(
                content=(
                    "Voici ce que j'ai compris.\n\n"
                    '<requirements>{"providers": ["aws"], "regions": [], '
                    '"budget_usd_month": 100, "services_needed": ["compute"], '
                    '"availability": null, "extra_constraints": []}</requirements>'
                )
            )
        )
        mock_get_llm.return_value = mock_llm

        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        response = await manager.send_message("AWS compute 100$/mois")

        assert "<requirements>" not in response.message
        assert "</requirements>" not in response.message
        assert "Voici ce que j'ai compris." in response.message

    @patch("app.agent.nodes._get_llm")
    async def test_missing_info_populated(
        self, mock_get_llm: MagicMock, mock_settings
    ) -> None:
        """missing_info liste les champs manquants."""
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            side_effect=[
                MagicMock(content="Quel provider cloud souhaitez-vous utiliser ?"),
                MagicMock(
                    content=(
                        '{"providers": [], "regions": [], "budget_usd_month": null, '
                        '"services_needed": [], "availability": null, "extra_constraints": []}'
                    )
                ),
            ]
        )
        mock_get_llm.return_value = mock_llm

        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        response = await manager.send_message("Bonjour")

        assert len(response.missing_info) > 0
        assert any("provider" in m.lower() for m in response.missing_info)

    @patch("app.agent.nodes._get_llm")
    async def test_get_context_returns_conversation_context(
        self, mock_get_llm: MagicMock, mock_settings
    ) -> None:
        """get_context retourne un ConversationContext valide."""
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            side_effect=[
                MagicMock(content="Bonjour ! Quel est votre besoin ?"),
                MagicMock(
                    content=(
                        '{"providers": [], "regions": [], "budget_usd_month": null, '
                        '"services_needed": [], "availability": null, "extra_constraints": []}'
                    )
                ),
            ]
        )
        mock_get_llm.return_value = mock_llm

        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        await manager.send_message("Bonjour")
        ctx = manager.get_context()

        assert isinstance(ctx, ConversationContext)
        assert len(ctx.history) >= 2  # user + assistant

    def test_reset_clears_state(self, mock_settings) -> None:
        """reset() reinitialise l'etat du graphe."""
        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        old_session = manager._state["session_id"]
        manager.reset()
        assert manager._state["session_id"] != old_session
        assert manager._state["current_node"] == "gather_requirements"
        assert len(manager._state["messages"]) == 0

    @patch("app.agent.nodes._get_llm")
    async def test_error_response_on_llm_failure(
        self, mock_get_llm: MagicMock, mock_settings
    ) -> None:
        """Une erreur LLM retourne un message d'excuse sans crash."""
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(side_effect=Exception("API down"))
        mock_get_llm.return_value = mock_llm

        from app.agent.conversation import ConversationManager

        manager = ConversationManager(settings=mock_settings)
        response = await manager.send_message("Bonjour")

        # Le noeud handle_error ou la facade doit gerer l'erreur
        assert response.message != ""
        assert response.state == ConversationState.GATHERING_INFO


# ======================================================================
# Test d'integration (requiert ANTHROPIC_API_KEY)
# ======================================================================

@pytest.mark.integration
async def test_full_conversation_scenario_1() -> None:
    """Scenario 1 complet : API REST AWS Europe PostgreSQL 300$/mois.

    Verifie que ready_for_pricing devient True en <= 3 echanges.
    Skippe si ANTHROPIC_API_KEY n'est pas definie.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("ANTHROPIC_API_KEY non definie")

    from app.agent.conversation import ConversationManager
    from app.config import Settings

    settings = Settings(
        anthropic_api_key=api_key,
        use_mock_infracost=True,
        _env_file=None,
    )
    manager = ConversationManager(settings=settings)

    response = await manager.send_message(
        "J'ai besoin d'heberger une API REST en Europe avec une base "
        "PostgreSQL, budget 300$/mois sur AWS"
    )

    if not response.ready_for_pricing:
        response = await manager.send_message(
            "AWS, region eu-west-3 (Paris), budget 300$/mois, "
            "EC2 pour le compute et RDS PostgreSQL"
        )

    if not response.ready_for_pricing:
        response = await manager.send_message(
            "Oui, pas besoin de haute disponibilite pour l'instant"
        )

    assert response.ready_for_pricing is True
    assert response.requirements.is_complete is True
    assert CloudProvider.AWS in response.requirements.providers
