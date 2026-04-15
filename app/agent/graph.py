"""Graphe LangGraph pour l'orchestration de l'agent TerraBot.

Compile un StateGraph avec 6 noeuds et un routing conditionnel
pour gerer le flux conversationnel multi-tours.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent import nodes
from app.agent.models import GraphState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fonctions de routing
# ---------------------------------------------------------------------------


def route_entry(state: GraphState) -> str:
    """Route depuis START vers le bon noeud selon current_node.

    Utilise pour reprendre la conversation au bon endroit entre les tours.
    """
    current = state.get("current_node", "gather_requirements")

    if current == "await_confirmation":
        return "await_confirmation"

    # Par defaut, on commence toujours par gather_requirements
    return "gather_requirements"


def route_after_gather(state: GraphState) -> str:
    """Route apres le noeud gather_requirements.

    - Si erreur → handle_error
    - Si requirements complets → fetch_pricing
    - Sinon → END (attend le prochain message utilisateur)
    """
    if state.get("error_message"):
        return "handle_error"

    requirements = state.get("requirements")
    if requirements is not None and requirements.is_complete:
        logger.info("Requirements complets → fetch_pricing")
        return "fetch_pricing"

    return END


def route_after_pricing(state: GraphState) -> str:
    """Route apres le noeud fetch_pricing.

    - Si erreur → handle_error
    - Sinon → propose_architecture
    """
    if state.get("error_message"):
        return "handle_error"
    return "propose_architecture"


def route_after_confirmation(state: GraphState) -> str:
    """Route apres le noeud await_confirmation.

    - Si confirme → generate_terraform
    - Si modification demandee → propose_architecture
    - Si rejet → gather_requirements
    """
    if state.get("architecture_confirmed"):
        return "generate_terraform"
    if state.get("wants_modification"):
        return "propose_architecture"
    # Rejet : retour a la collecte
    return "gather_requirements"


# ---------------------------------------------------------------------------
# Construction du graphe
# ---------------------------------------------------------------------------


def build_graph() -> CompiledStateGraph:
    """Compile le graphe LangGraph avec les 6 noeuds et le routing.

    Returns:
        Graphe compile pret a etre invoque via ``ainvoke()`` ou ``astream_events()``.
    """
    builder = StateGraph(GraphState)

    # Enregistrement des noeuds
    builder.add_node("gather_requirements", nodes.gather_requirements)
    builder.add_node("fetch_pricing", nodes.fetch_pricing)
    builder.add_node("propose_architecture", nodes.propose_architecture)
    builder.add_node("await_confirmation", nodes.await_confirmation)
    builder.add_node("generate_terraform", nodes.generate_terraform)
    builder.add_node("handle_error", nodes.handle_error)

    # Entree conditionnelle : dispatche au bon noeud selon current_node
    builder.add_conditional_edges(START, route_entry)

    # Routing conditionnel apres gather_requirements
    builder.add_conditional_edges("gather_requirements", route_after_gather)

    # Routing conditionnel apres fetch_pricing
    builder.add_conditional_edges("fetch_pricing", route_after_pricing)

    # Routing conditionnel apres await_confirmation
    builder.add_conditional_edges("await_confirmation", route_after_confirmation)

    # Aretes directes
    builder.add_edge("propose_architecture", END)
    builder.add_edge("generate_terraform", END)
    builder.add_edge("handle_error", END)

    return builder.compile()


# Singleton : compile une seule fois au chargement du module
graph = build_graph()
