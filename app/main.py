"""Point d'entree Streamlit de TerraBot.

Lance l'interface conversationnelle :
    streamlit run app/main.py

L'agent LLM est connecte via un graphe LangGraph : les messages sont
envoyes a Claude via ConversationManager, les requirements sont extraits
et affiches en temps reel dans le panneau lateral, avec streaming des tokens.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

# Streamlit execute ce fichier directement (pas via `python -m app.main`),
# donc le package `app` n'est pas sur sys.path par defaut.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.agent.conversation import ConversationManager
from app.agent.models import AgentResponse, ConversationState
from app.config import configure_logging

logger = logging.getLogger(__name__)

PAGE_TITLE = "TerraBot — Terraform from natural language"
PAGE_ICON = "🌱"

WELCOME_MESSAGE = (
    "Bonjour ! Decris-moi ton besoin d'infrastructure en langage naturel : "
    "provider cloud (AWS, GCP, Azure), region, services attendus, budget mensuel... "
    "Je vais te proposer une architecture optimale, puis generer un fichier "
    "Terraform pret a l'emploi."
)

ARCHITECTURE_PANEL_EMPTY = (
    "**Aucune architecture proposee pour l'instant.**\n\n"
    "Decris ton besoin dans le chat a gauche pour que TerraBot te propose "
    "une infrastructure chiffree."
)

# Labels et couleurs pour le stepper visuel
_STATE_LABELS: dict[ConversationState, str] = {
    ConversationState.GATHERING_INFO: "Collecte",
    ConversationState.PROPOSING_ARCHITECTURE: "Proposition",
    ConversationState.AWAITING_CONFIRMATION: "Confirmation",
    ConversationState.GENERATING_TERRAFORM: "Generation",
    ConversationState.DONE: "Termine",
}

_STATE_COLORS: dict[ConversationState, str] = {
    ConversationState.GATHERING_INFO: "#FFC107",
    ConversationState.PROPOSING_ARCHITECTURE: "#17A2B8",
    ConversationState.AWAITING_CONFIRMATION: "#AB47BC",
    ConversationState.GENERATING_TERRAFORM: "#4CAF50",
    ConversationState.DONE: "#2E7D32",
}


def init_session_state() -> None:
    """Initialise les cles de ``st.session_state`` si elles n'existent pas."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": WELCOME_MESSAGE},
        ]
    if "agent" not in st.session_state:
        st.session_state.agent = ConversationManager()
    if "last_response" not in st.session_state:
        st.session_state.last_response = None


def render_header() -> None:
    """Affiche le header de la page (titre, sous-titre, badge MVP)."""
    header_col, badge_col = st.columns([5, 1])
    with header_col:
        st.title("🌱 TerraBot")
        st.caption(
            "Genere des fichiers Terraform a partir d'une description en langage naturel, "
            "avec estimation de cout temps-reel via Infracost."
        )
    with badge_col:
        st.markdown(
            "<div style='text-align:right; padding-top: 1rem;'>"
            "<span style='background:#FEE4B8; color:#7A4B00; padding:4px 10px; "
            "border-radius:12px; font-size:0.8rem; font-weight:600;'>MVP · v0.2</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    st.divider()


def render_state_stepper() -> None:
    """Affiche un stepper visuel des 5 etats de la machine a etats."""
    response: AgentResponse | None = st.session_state.last_response
    current_state = (
        response.state if response else ConversationState.GATHERING_INFO
    )

    cols = st.columns(len(ConversationState))
    for i, (state, label) in enumerate(_STATE_LABELS.items()):
        with cols[i]:
            color = _STATE_COLORS[state]
            if state == current_state:
                st.markdown(
                    f"<div style='text-align:center;'>"
                    f"<span style='background:{color}; color:white; padding:4px 10px; "
                    f"border-radius:12px; font-size:0.75rem; font-weight:700;'>"
                    f"● {label}</span></div>",
                    unsafe_allow_html=True,
                )
            elif state.value < current_state.value:
                st.markdown(
                    f"<div style='text-align:center;'>"
                    f"<span style='color:{color}; font-size:0.75rem;'>✓ {label}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='text-align:center;'>"
                    f"<span style='color:#999; font-size:0.75rem;'>○ {label}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render_chat() -> None:
    """Affiche l'historique de conversation et l'input utilisateur avec streaming."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input("Decris ton besoin d'infrastructure...")
    if user_input:
        logger.info("User message received (length=%d)", len(user_input))
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Streaming de la reponse
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""

            async def _stream() -> str:
                nonlocal full_response
                async for token in st.session_state.agent.stream_message(user_input):
                    full_response += token
                    response_placeholder.markdown(full_response + "▌")
                return full_response

            try:
                full_response = asyncio.run(_stream())
            except Exception:
                logger.exception("Erreur durant le streaming")
                # Fallback : appel non-streaming
                response: AgentResponse = asyncio.run(
                    st.session_state.agent.send_message(user_input)
                )
                full_response = response.message

            response_placeholder.markdown(full_response)

        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )

        # Mettre a jour la derniere reponse pour le panneau de synthese
        ctx = st.session_state.agent.get_context()
        st.session_state.last_response = AgentResponse(
            message=full_response,
            state=ctx.state,
            requirements=ctx.requirements,
            ready_for_pricing=ctx.requirements.is_complete,
            ready_for_terraform=ctx.state in (
                ConversationState.GENERATING_TERRAFORM,
                ConversationState.DONE,
            ),
            missing_info=_compute_missing(ctx.requirements),
        )
        st.rerun()


def _compute_missing(reqs: Any) -> list[str]:
    """Calcule les infos manquantes pour le panneau de synthese."""
    missing: list[str] = []
    if not reqs.providers:
        missing.append("cloud provider (AWS, GCP, Azure)")
    if not reqs.regions:
        missing.append("deployment region")
    if reqs.budget_usd_month is None and not reqs.services_needed:
        missing.append("monthly budget or desired services")
    return missing


def render_summary_panel() -> None:
    """Affiche le panneau de resume avec requirements, architecture et cout."""
    st.subheader("Parametres detectes")

    response: AgentResponse | None = st.session_state.last_response

    if response is None:
        st.info("Aucun parametre extrait pour l'instant.")
        return

    reqs = response.requirements

    # Badges pour les parametres detectes
    if reqs.providers:
        providers_str = " ".join(
            f"`{p.value.upper()}`" for p in reqs.providers
        )
        st.markdown(f"**Provider(s)** : {providers_str}")

    if reqs.regions:
        regions_str = " ".join(f"`{r}`" for r in reqs.regions)
        st.markdown(f"**Region(s)** : {regions_str}")

    if reqs.budget_usd_month is not None:
        st.markdown(f"**Budget** : `{reqs.budget_usd_month} USD/mois`")

    if reqs.services_needed:
        services_str = " ".join(f"`{s}`" for s in reqs.services_needed)
        st.markdown(f"**Services** : {services_str}")

    if reqs.availability:
        st.markdown(f"**Disponibilite** : `{reqs.availability}`")

    if reqs.extra_constraints:
        constraints_str = ", ".join(reqs.extra_constraints)
        st.markdown(f"**Contraintes** : {constraints_str}")

    # Statut de completion
    st.divider()
    if reqs.is_complete:
        st.success("Requirements complets — pret pour le pricing")
    else:
        missing = response.missing_info
        if missing:
            st.warning(f"En attente : {', '.join(missing)}")
        else:
            st.info("En cours de collecte...")

    # Flags
    col1, col2 = st.columns(2)
    with col1:
        if response.ready_for_pricing:
            st.metric("Pricing", "Pret")
        else:
            st.metric("Pricing", "En attente")
    with col2:
        if response.ready_for_terraform:
            st.metric("Terraform", "Pret")
        else:
            st.metric("Terraform", "En attente")

    # Architecture proposee
    _render_architecture_panel(response)


def _render_architecture_panel(response: AgentResponse) -> None:
    """Affiche la proposition d'architecture si disponible."""
    agent = st.session_state.agent
    state = agent._state

    proposed = state.get("proposed_architecture")
    pricing_data = state.get("pricing_data", [])

    if not proposed and not pricing_data:
        return

    st.divider()
    st.subheader("Architecture proposee")

    if pricing_data:
        # Calculer le cout total
        total_cost = sum(
            p.monthly_cost for p in pricing_data if hasattr(p, "monthly_cost")
        )
        st.markdown(f"### ${total_cost:.2f} / mois")

        # Tableau des services
        if pricing_data:
            import pandas as pd

            data = [
                {
                    "Service": p.service_name,
                    "Region": p.region,
                    "Cout/mois": f"${p.monthly_cost:.2f}",
                }
                for p in pricing_data
                if hasattr(p, "service_name")
            ]
            if data:
                st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)

    if proposed:
        with st.expander("Detail de la proposition", expanded=True):
            st.markdown(proposed)

    # Bouton de telechargement .tf (desactive pour l'instant)
    st.button(
        "Telecharger le .tf",
        disabled=not state.get("terraform_ready", False),
        help="Disponible apres confirmation de l'architecture (etape 5)",
    )


def main() -> None:
    """Point d'entree principal de l'app Streamlit."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    configure_logging()
    init_session_state()

    render_header()
    render_state_stepper()

    col_chat, col_summary = st.columns([2, 1], gap="large")
    with col_chat:
        render_chat()
    with col_summary:
        render_summary_panel()


if __name__ == "__main__":
    main()
