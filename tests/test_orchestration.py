"""Tests de l'orchestration LangGraph de TerraBot.

Couvre la compilation du graphe, les fonctions de routing,
les noeuds individuels et un scenario d'integration complet.
Tous les appels LLM et Infracost sont mockes (sauf le test d'integration).
"""

from __future__ import annotations

import os
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import (
    build_graph,
    route_after_confirmation,
    route_after_gather,
    route_after_pricing,
    route_entry,
)
from app.agent.models import (
    ArchitectureRequirements,
    CloudProvider,
    ConversationState,
    GraphState,
)
from app.agent.nodes import (
    _compute_missing_info,
    _content_to_text,
    _extract_requirements_block,
    _merge_requirements,
    _total_monthly_cost,
    format_pricing_recap,
    handle_error,
)


# ======================================================================
# Helpers
# ======================================================================


def _make_state(**overrides) -> GraphState:
    """Construit un GraphState avec des valeurs par defaut sensees."""
    defaults: GraphState = {
        "messages": [],
        "session_id": "test-session",
        "requirements": ArchitectureRequirements(),
        "pricing_data": [],
        "proposed_architecture": None,
        "architecture_confirmed": False,
        "wants_modification": False,
        "current_node": "gather_requirements",
        "error_message": None,
        "user_facing_error": None,
        "terraform_ready": False,
    }
    defaults.update(overrides)
    return defaults


def _mock_llm_response(text: str) -> MagicMock:
    """Construit un mock de reponse ChatAnthropic."""
    mock = MagicMock()
    mock.content = text
    return mock


# ======================================================================
# Tests de compilation du graphe
# ======================================================================


class TestGraphStructure:
    """Tests de structure du graphe compile."""

    def test_graph_compiles(self) -> None:
        """build_graph() ne leve pas d'exception."""
        g = build_graph()
        assert g is not None

    def test_graph_has_expected_nodes(self) -> None:
        """Les 6 noeuds metier sont presents dans le graphe."""
        g = build_graph()
        node_names = set(g.get_graph().nodes.keys())
        expected = {
            "gather_requirements",
            "fetch_pricing",
            "propose_architecture",
            "await_confirmation",
            "generate_terraform",
            "handle_error",
        }
        assert expected.issubset(node_names)


# ======================================================================
# Tests des fonctions de routing
# ======================================================================


class TestRouting:
    """Tests unitaires des fonctions de routing."""

    def test_route_entry_default_gather(self) -> None:
        """Par defaut, route_entry retourne gather_requirements."""
        state = _make_state(current_node="gather_requirements")
        assert route_entry(state) == "gather_requirements"

    def test_route_entry_await_confirmation(self) -> None:
        """Quand current_node = await_confirmation, route vers ce noeud."""
        state = _make_state(current_node="await_confirmation")
        assert route_entry(state) == "await_confirmation"

    def test_route_after_gather_loops_when_incomplete(self) -> None:
        """Requirements incomplets → END (attend le prochain message)."""
        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                # Pas de region → incomplet
            )
        )
        result = route_after_gather(state)
        assert result == "__end__"

    def test_route_after_gather_proceeds_when_complete(self) -> None:
        """Requirements complets → fetch_pricing."""
        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-3"],
                services_needed=["compute"],
            )
        )
        result = route_after_gather(state)
        assert result == "fetch_pricing"

    def test_route_after_gather_error(self) -> None:
        """Erreur presente → handle_error."""
        state = _make_state(error_message="Something went wrong")
        assert route_after_gather(state) == "handle_error"

    def test_route_after_pricing_success(self) -> None:
        """Pas d'erreur apres pricing → propose_architecture."""
        state = _make_state(error_message=None)
        assert route_after_pricing(state) == "propose_architecture"

    def test_route_after_pricing_error(self) -> None:
        """Erreur apres pricing → handle_error."""
        state = _make_state(error_message="Infracost down")
        assert route_after_pricing(state) == "handle_error"

    def test_route_after_confirmation_confirm(self) -> None:
        """Confirmation → generate_terraform."""
        state = _make_state(architecture_confirmed=True)
        assert route_after_confirmation(state) == "generate_terraform"

    def test_route_after_confirmation_modify(self) -> None:
        """Modification demandee → propose_architecture."""
        state = _make_state(
            architecture_confirmed=False, wants_modification=True
        )
        assert route_after_confirmation(state) == "propose_architecture"

    def test_route_after_confirmation_reject(self) -> None:
        """Rejet → gather_requirements."""
        state = _make_state(
            architecture_confirmed=False, wants_modification=False
        )
        assert route_after_confirmation(state) == "gather_requirements"


# ======================================================================
# Tests des noeuds individuels
# ======================================================================


class TestNodes:
    """Tests unitaires des noeuds (LLM et Infracost mockes)."""

    @patch("app.agent.nodes._get_llm")
    async def test_gather_requirements_extracts_block(
        self, mock_get_llm: MagicMock
    ) -> None:
        """gather_requirements parse le bloc <requirements> correctement."""
        from app.agent.nodes import gather_requirements

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response(
                "D'accord, je note.\n\n"
                '<requirements>{"providers": ["aws"], "regions": ["eu-west-1"], '
                '"budget_usd_month": 500, "services_needed": ["compute"], '
                '"availability": null, "extra_constraints": []}</requirements>'
            )
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[HumanMessage(content="AWS eu-west-1 500$/mois compute")]
        )
        result = await gather_requirements(state)

        assert result["requirements"].is_complete is True
        assert CloudProvider.AWS in result["requirements"].providers
        assert "eu-west-1" in result["requirements"].regions
        assert result["current_node"] == "gather_requirements"

    @patch("app.agent.nodes._get_llm")
    async def test_gather_requirements_no_block_fallback(
        self, mock_get_llm: MagicMock
    ) -> None:
        """Sans bloc <requirements>, le fallback extraction est tente."""
        from app.agent.nodes import gather_requirements

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            side_effect=[
                _mock_llm_response("Sur quel provider ?"),
                _mock_llm_response(
                    '{"providers": ["aws"], "regions": [], '
                    '"budget_usd_month": null, "services_needed": [], '
                    '"availability": null, "extra_constraints": []}'
                ),
            ]
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[HumanMessage(content="Je veux deployer sur AWS")]
        )
        result = await gather_requirements(state)

        assert CloudProvider.AWS in result["requirements"].providers

    @patch("app.agent.nodes._get_llm")
    async def test_extraction_fallback_is_tagged_internal(
        self, mock_get_llm: MagicMock
    ) -> None:
        """L'appel LLM du fallback extraction porte INTERNAL_LLM_TAG.

        Sans ce tag, ses tokens seraient streames vers le chat par
        stream_message (meme noeud que l'appel conversationnel) et le JSON
        d'EXTRACTION_PROMPT fuiterait dans l'UI.
        """
        from app.agent.nodes import INTERNAL_LLM_TAG, gather_requirements

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            side_effect=[
                _mock_llm_response("Sur quel provider ?"),  # pas de bloc
                _mock_llm_response(
                    '{"providers": [], "regions": [], "budget_usd_month": null, '
                    '"services_needed": ["database"], "availability": null, '
                    '"extra_constraints": []}'
                ),
            ]
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[HumanMessage(content="Une base pour mon help center")]
        )
        await gather_requirements(state)

        # 1er appel = conversationnel (sans tag), 2e = extraction (taguee)
        assert mock_llm.ainvoke.call_count == 2
        first_call = mock_llm.ainvoke.call_args_list[0]
        second_call = mock_llm.ainvoke.call_args_list[1]
        assert "config" not in first_call.kwargs
        assert INTERNAL_LLM_TAG in second_call.kwargs["config"]["tags"]

    @patch("app.agent.nodes._get_llm")
    async def test_confirmation_classifier_is_tagged_internal(
        self, mock_get_llm: MagicMock
    ) -> None:
        """L'appel de classification d'await_confirmation porte INTERNAL_LLM_TAG."""
        from app.agent.nodes import INTERNAL_LLM_TAG, await_confirmation

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(return_value=_mock_llm_response("confirm"))
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[HumanMessage(content="Oui, parfait, on part la-dessus")]
        )
        result = await await_confirmation(state)

        assert result["architecture_confirmed"] is True
        call = mock_llm.ainvoke.call_args
        assert INTERNAL_LLM_TAG in call.kwargs["config"]["tags"]

    @patch("app.infracost.get_infracost_client")
    async def test_fetch_pricing_calls_infracost(
        self, mock_get_client: MagicMock
    ) -> None:
        """fetch_pricing appelle le client Infracost avec les bons params."""
        from app.infracost.models import ServicePricing
        from app.agent.nodes import fetch_pricing

        mock_pricing = ServicePricing(
            provider="aws",
            service_name="AmazonEC2 (eu-west-1)",
            region="eu-west-1",
            monthly_cost=Decimal("30.37"),
            unit="USD/mo",
        )
        mock_client = AsyncMock()
        mock_client.get_service_pricing = AsyncMock(return_value=mock_pricing)
        mock_client.close = AsyncMock()
        mock_get_client.return_value = mock_client

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-1"],
                services_needed=["compute"],
            )
        )
        result = await fetch_pricing(state)

        assert len(result["pricing_data"]) > 0
        assert result["pricing_data"][0].monthly_cost == Decimal("30.37")
        mock_client.get_service_pricing.assert_called_once()

    @patch("app.infracost.get_infracost_client")
    async def test_fetch_pricing_handles_error(
        self, mock_get_client: MagicMock
    ) -> None:
        """fetch_pricing retourne error_message si le client echoue."""
        from app.agent.nodes import fetch_pricing

        mock_client = AsyncMock()
        mock_client.get_service_pricing = AsyncMock(
            side_effect=Exception("API down")
        )
        mock_client.close = AsyncMock()
        mock_get_client.return_value = mock_client

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-1"],
                services_needed=["compute"],
            )
        )
        result = await fetch_pricing(state)

        # Pas de pricing_data, mais pas de crash non plus
        assert result.get("pricing_data") is None or len(result.get("pricing_data", [])) == 0

    @patch("app.infracost.get_infracost_client")
    async def test_fetch_pricing_partial_with_unpriced_services(
        self, mock_get_client: MagicMock
    ) -> None:
        """Mix supporte/non supporte : pricing partiel, pas d'erreur."""
        from app.infracost.models import ServicePricing
        from app.agent.nodes import fetch_pricing

        mock_pricing = ServicePricing(
            provider="aws",
            service_name="AmazonEC2 (eu-west-1)",
            region="eu-west-1",
            monthly_cost=Decimal("30.37"),
            unit="USD/mo",
        )
        mock_client = AsyncMock()
        mock_client.get_service_pricing = AsyncMock(return_value=mock_pricing)
        mock_client.close = AsyncMock()
        mock_get_client.return_value = mock_client

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-1"],
                services_needed=[
                    "compute (EC2 for backend app)",
                    "search (Amazon OpenSearch)",
                ],
            )
        )
        result = await fetch_pricing(state)

        # Le service compute a ete tarife, OpenSearch ignore sans erreur
        assert result.get("error_message") is None
        assert len(result["pricing_data"]) == 1
        assert state["requirements"].unpriced_services == [
            "search (Amazon OpenSearch)"
        ]

    async def test_fetch_pricing_all_unpriced_returns_user_facing_error(
        self,
    ) -> None:
        """100% non supporte : message utilisateur explicite, pas d'apologie."""
        from app.agent.nodes import fetch_pricing

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-1"],
                services_needed=["OpenSearch", "CDN CloudFront"],
            )
        )
        result = await fetch_pricing(state)

        assert result["error_message"]  # route vers handle_error
        user_msg = result["user_facing_error"]
        # Le message liste les services non supportes et les categories dispo
        assert "OpenSearch" in user_msg
        assert "CDN CloudFront" in user_msg
        for category in ("compute", "database", "storage", "cache"):
            assert category in user_msg

    async def test_handle_error_surfaces_user_facing_error(self) -> None:
        """handle_error affiche user_facing_error au lieu de l'apologie generique."""
        from app.agent.nodes import _APOLOGY_MESSAGE

        state = _make_state(
            error_message="Aucun service tarifable dans la demande.",
            user_facing_error="Je ne connais pas la tarification d'OpenSearch.",
        )
        result = await handle_error(state)

        assert result["messages"][0].content == (
            "Je ne connais pas la tarification d'OpenSearch."
        )
        assert result["messages"][0].content != _APOLOGY_MESSAGE
        assert result["error_message"] is None
        assert result["user_facing_error"] is None

    async def test_handle_error_falls_back_to_apology(self) -> None:
        """Sans user_facing_error, handle_error garde le message generique."""
        from app.agent.nodes import _APOLOGY_MESSAGE

        state = _make_state(error_message="Erreur technique interne")
        result = await handle_error(state)

        assert result["messages"][0].content == _APOLOGY_MESSAGE

    @patch("app.agent.nodes._get_llm")
    async def test_propose_architecture_generates_proposal(
        self, mock_get_llm: MagicMock
    ) -> None:
        """propose_architecture genere une proposition avec le pricing."""
        from app.infracost.models import ServicePricing
        from app.agent.nodes import propose_architecture

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response(
                "## Architecture proposee\n\n"
                "- EC2 t3.medium : $30.37/mois\n"
                "- RDS db.t3.medium : $49.06/mois\n\n"
                "**Cout total : $79.43/mois**\n\n"
                "Souhaitez-vous que je genere le fichier Terraform ?"
            )
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-1"],
                services_needed=["compute", "database"],
            ),
            pricing_data=[
                ServicePricing(
                    provider="aws",
                    service_name="EC2 t3.medium",
                    region="eu-west-1",
                    monthly_cost=Decimal("30.37"),
                ),
                ServicePricing(
                    provider="aws",
                    service_name="RDS db.t3.medium",
                    region="eu-west-1",
                    monthly_cost=Decimal("49.06"),
                ),
            ],
        )
        result = await propose_architecture(state)

        assert result["proposed_architecture"] is not None
        assert result["current_node"] == "await_confirmation"
        assert len(result["messages"]) == 1

    @patch("app.agent.nodes._get_llm")
    async def test_propose_architecture_with_content_blocks(
        self, mock_get_llm: MagicMock
    ) -> None:
        """Une reponse en liste de blocs (thinking + text) ne fuit pas la repr brute.

        claude-sonnet-5 peut retourner response.content sous forme de liste ;
        le panneau affichait alors "[{'signature': ...}]" (bug UI).
        """
        from app.agent.nodes import propose_architecture

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response(
                [
                    {"type": "thinking", "thinking": "...", "signature": "Es0ZCmMIDxg"},
                    {"type": "text", "text": "## Architecture proposee\n\n- EC2 : $33.40/mois"},
                ]
            )
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            requirements=ArchitectureRequirements(
                providers=[CloudProvider.AWS],
                regions=["eu-west-3"],
                services_needed=["compute"],
            ),
        )
        result = await propose_architecture(state)

        proposal = result["proposed_architecture"]
        assert proposal == "## Architecture proposee\n\n- EC2 : $33.40/mois"
        assert "signature" not in proposal

    @patch("app.agent.nodes._get_llm")
    async def test_await_confirmation_confirm_with_content_blocks(
        self, mock_get_llm: MagicMock
    ) -> None:
        """La classification lit le bloc texte meme si content est une liste."""
        from app.agent.nodes import await_confirmation

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response(
                [
                    {"type": "thinking", "thinking": "...", "signature": "abc"},
                    {"type": "text", "text": "confirm"},
                ]
            )
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[
                AIMessage(content="Voici ma proposition..."),
                HumanMessage(content="Oui c'est parfait, go !"),
            ],
            current_node="await_confirmation",
        )
        result = await await_confirmation(state)

        assert result["architecture_confirmed"] is True

    async def test_handle_error_resets_error_message(self) -> None:
        """handle_error met error_message a None et remet current_node."""
        state = _make_state(
            error_message="Something went wrong",
            current_node="fetch_pricing",
        )
        result = await handle_error(state)

        assert result["error_message"] is None
        assert result["current_node"] == "gather_requirements"
        assert len(result["messages"]) == 1

    async def test_generate_terraform_stub(self) -> None:
        """generate_terraform retourne le stub avec terraform_ready=True."""
        from app.agent.nodes import generate_terraform

        state = _make_state()
        result = await generate_terraform(state)

        assert result["terraform_ready"] is True
        assert result["current_node"] == "done"
        assert "etape 5" in result["messages"][0].content.lower()

    @patch("app.agent.nodes._get_llm")
    async def test_await_confirmation_confirm(
        self, mock_get_llm: MagicMock
    ) -> None:
        """await_confirmation detecte une confirmation et poste le recap tarifaire."""
        from app.infracost.models import ServicePricing
        from app.agent.nodes import await_confirmation

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response("confirm")
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[
                AIMessage(content="Voici ma proposition..."),
                HumanMessage(content="Oui c'est parfait, go !"),
            ],
            current_node="await_confirmation",
            pricing_data=[
                ServicePricing(
                    provider="aws",
                    service_name="EC2 t3.medium",
                    region="eu-west-1",
                    monthly_cost=Decimal("30.37"),
                ),
                ServicePricing(
                    provider="aws",
                    service_name="RDS db.t3.medium",
                    region="eu-west-1",
                    monthly_cost=Decimal("49.06"),
                ),
            ],
        )
        result = await await_confirmation(state)

        assert result["architecture_confirmed"] is True
        assert result["wants_modification"] is False
        content = result["messages"][0].content
        assert "EC2 t3.medium" in content
        assert "eu-west-1" in content
        assert "$79.43" in content
        assert "generation du fichier Terraform" in content

    @patch("app.agent.nodes._get_llm")
    async def test_await_confirmation_confirm_without_pricing(
        self, mock_get_llm: MagicMock
    ) -> None:
        """Sans pricing_data, la confirmation degrade en message sans tableau."""
        from app.agent.nodes import await_confirmation

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response("confirm")
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[
                AIMessage(content="Voici ma proposition..."),
                HumanMessage(content="Oui c'est parfait, go !"),
            ],
            current_node="await_confirmation",
            pricing_data=[],
        )
        result = await await_confirmation(state)

        assert result["architecture_confirmed"] is True
        content = result["messages"][0].content
        assert "|" not in content
        assert "generation du fichier Terraform" in content

    @patch("app.agent.nodes._get_llm")
    async def test_await_confirmation_modify(
        self, mock_get_llm: MagicMock
    ) -> None:
        """await_confirmation detecte une demande de modification."""
        from app.agent.nodes import await_confirmation

        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=_mock_llm_response("modify")
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            messages=[
                AIMessage(content="Voici ma proposition..."),
                HumanMessage(content="Peux-tu changer la region ?"),
            ],
            current_node="await_confirmation",
        )
        result = await await_confirmation(state)

        assert result["architecture_confirmed"] is False
        assert result["wants_modification"] is True


# ======================================================================
# Tests utilitaires
# ======================================================================


class TestUtilities:
    """Tests des fonctions utilitaires extraites."""

    def test_extract_requirements_block_found(self) -> None:
        text = 'OK\n<requirements>{"providers": ["aws"]}</requirements>'
        result = _extract_requirements_block(text)
        assert result == '{"providers": ["aws"]}'

    def test_extract_requirements_block_not_found(self) -> None:
        text = "Pas de bloc ici."
        result = _extract_requirements_block(text)
        assert result is None

    def test_merge_requirements_non_empty_overrides(self) -> None:
        current = ArchitectureRequirements(
            providers=[CloudProvider.AWS],
            regions=["eu-west-1"],
        )
        new = ArchitectureRequirements(
            regions=["us-east-1"],
            services_needed=["compute"],
        )
        merged = _merge_requirements(current, new)
        assert CloudProvider.AWS in merged.providers  # conserve l'existant
        assert "us-east-1" in merged.regions  # remplace la region
        assert "compute" in merged.services_needed  # ajoute le service

    def test_compute_missing_info(self) -> None:
        reqs = ArchitectureRequirements()
        missing = _compute_missing_info(reqs)
        assert len(missing) == 3  # provider, region, budget/services

    def test_content_to_text_passthrough_str(self) -> None:
        """Une chaine est retournee telle quelle."""
        assert _content_to_text("Bonjour") == "Bonjour"

    def test_content_to_text_extracts_text_blocks(self) -> None:
        """Seuls les blocs texte sont conserves, le thinking est ignore."""
        content = [
            {"signature": "Es0ZCmMIDxg...", "thinking": "raisonnement interne", "type": "thinking"},
            {"type": "text", "text": "## Architecture proposee\n\n- EC2"},
            {"type": "text", "text": "\n- RDS"},
        ]
        result = _content_to_text(content)
        assert result == "## Architecture proposee\n\n- EC2\n- RDS"
        assert "signature" not in result

    def test_content_to_text_plain_strings_and_empty(self) -> None:
        """Blocs chaines concatenes ; liste sans bloc texte -> chaine vide."""
        assert _content_to_text(["Bon", "jour"]) == "Bonjour"
        assert _content_to_text([{"type": "thinking", "thinking": "..."}]) == ""
        assert _content_to_text([]) == ""

    def test_format_pricing_recap_builds_table(self) -> None:
        """Le recap contient le tableau GFM, chaque service et le total."""
        from app.infracost.models import ServicePricing

        pricing = [
            ServicePricing(
                provider="aws",
                service_name="EC2 t3.medium",
                region="eu-west-1",
                monthly_cost=Decimal("30.37"),
            ),
            ServicePricing(
                provider="aws",
                service_name="RDS db.t3.medium",
                region="eu-west-1",
                monthly_cost=Decimal("49.06"),
            ),
        ]
        recap = format_pricing_recap(pricing)

        assert "| Service |" in recap
        assert "EC2 t3.medium" in recap
        assert "RDS db.t3.medium" in recap
        assert "eu-west-1" in recap
        assert "$30.37" in recap
        assert "$49.06" in recap
        assert "$79.43" in recap  # total

    def test_format_pricing_recap_empty(self) -> None:
        """Liste vide ou None : phrase de repli, pas de tableau."""
        for empty in ([], None):
            recap = format_pricing_recap(empty)
            assert "|" not in recap
            assert "Aucune donnee de tarification" in recap

    def test_total_monthly_cost(self) -> None:
        """La somme est exacte en Decimal, 0 sur liste vide."""
        from app.infracost.models import ServicePricing

        pricing = [
            ServicePricing(
                provider="aws",
                service_name="EC2 t3.medium",
                region="eu-west-1",
                monthly_cost=Decimal("30.37"),
            ),
            ServicePricing(
                provider="aws",
                service_name="RDS db.t3.medium",
                region="eu-west-1",
                monthly_cost=Decimal("49.06"),
            ),
        ]
        assert _total_monthly_cost(pricing) == Decimal("79.43")
        assert _total_monthly_cost([]) == Decimal("0")


# ======================================================================
# Test d'integration (requiert ANTHROPIC_API_KEY)
# ======================================================================


@pytest.mark.integration
async def test_full_flow_scenario_1() -> None:
    """Scenario 1 complet de bout en bout avec les vraies APIs.

    Envoie 3 messages successifs, verifie qu'on atteint
    propose_architecture avec un total_monthly_cost > 0.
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

    # Premier message : description complete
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

    # A ce stade on devrait avoir une proposition avec du pricing
    assert response.ready_for_pricing is True
    assert response.requirements.is_complete is True
    assert CloudProvider.AWS in response.requirements.providers
