"""Facade sur le graphe LangGraph pour l'agent TerraBot.

Ce module conserve l'interface publique de ``ConversationManager``
(``send_message``, ``get_context``, ``reset``) identique a l'etape 3,
mais delegue toute la logique au graphe LangGraph compile dans ``graph.py``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent.graph import graph
from app.agent.models import (
    AgentResponse,
    ArchitectureRequirements,
    ConversationContext,
    ConversationState,
    GraphState,
    Message,
)
from app.agent.nodes import INTERNAL_LLM_TAG, _compute_missing_info
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_APOLOGY_MESSAGE = (
    "Desole, j'ai rencontre un probleme technique. "
    "Pouvez-vous reformuler votre demande ?"
)

# Noeuds dont les tokens LLM bruts sont streamés vers le chat. Les autres
# noeuds emettent un message canonique (ou aucun) qui sera relaye en bloc
# apres la fin du streaming via la diff de messages.
_USER_FACING_NODES: frozenset[str] = frozenset({"gather_requirements"})

_REQ_OPEN = "<requirements>"
_REQ_CLOSE = "</requirements>"

# Mapping current_node -> ConversationState
_NODE_TO_STATE: dict[str, ConversationState] = {
    "gather_requirements": ConversationState.GATHERING_INFO,
    "fetch_pricing": ConversationState.PROPOSING_ARCHITECTURE,
    "propose_architecture": ConversationState.PROPOSING_ARCHITECTURE,
    "await_confirmation": ConversationState.AWAITING_CONFIRMATION,
    "generate_terraform": ConversationState.GENERATING_TERRAFORM,
    "done": ConversationState.DONE,
}


class ConversationManager:
    """Facade sur le graphe LangGraph pour l'orchestration conversationnelle.

    L'interface publique (``send_message``, ``get_context``, ``reset``)
    reste identique a l'etape 3 pour ne pas impacter ``main.py``
    ni ``demo_agent.py``.

    Args:
        settings: Configuration applicative. Si None, utilise ``get_settings()``.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._graph = graph
        self._state: GraphState = self._initial_state()

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------

    async def send_message(self, user_input: str) -> AgentResponse:
        """Traite un message utilisateur et retourne la reponse de l'agent.

        Injecte le message dans l'etat du graphe, invoque le graphe,
        et traduit le resultat en ``AgentResponse``.

        Args:
            user_input: Texte brut saisi par l'utilisateur.

        Returns:
            AgentResponse contenant la reponse nettoyee, l'etat mis a jour,
            les requirements extraits et les flags ready_for_*.
        """
        # Injecter le message utilisateur
        self._state["messages"] = list(self._state["messages"]) + [
            HumanMessage(content=user_input)
        ]

        try:
            result = await self._graph.ainvoke(dict(self._state))
            self._state = result
        except Exception:
            logger.exception("Erreur lors de l'invocation du graphe LangGraph")
            return self._error_response()

        return self._build_response()

    async def stream_message(self, user_input: str) -> AsyncGenerator[str, None]:
        """Variante streaming : yielde les tokens utilisateur au fur et a mesure.

        Filtre les chunks de ``astream_events`` :
        - seuls les noeuds dans ``_USER_FACING_NODES`` voient leurs tokens
          relayes vers le chat (la proposition d'architecture, par exemple,
          vit dans le panneau de droite uniquement) ;
        - les appels LLM internes portant ``INTERNAL_LLM_TAG`` (extraction
          fallback, classification) sont exclus meme s'ils s'executent dans
          un noeud user-facing — un noeud peut faire plusieurs appels LLM
          et seul le premier est destine au chat ;
        - le bloc ``<requirements>...</requirements>`` est strippe a la volee
          via un buffer pour que le JSON interne ne fuite jamais dans l'UI,
          meme si la balise est coupee entre deux chunks.

        Args:
            user_input: Texte brut saisi par l'utilisateur.

        Yields:
            Fragments de texte (tokens) destines au chat utilisateur.
        """
        self._state["messages"] = list(self._state["messages"]) + [
            HumanMessage(content=user_input)
        ]

        messages_before_count = len(self._state["messages"])
        stripper = _RequirementsStripper()
        streamed_text = ""

        try:
            async for event in self._graph.astream_events(
                dict(self._state), version="v2"
            ):
                if event.get("event") != "on_chat_model_stream":
                    continue

                node = event.get("metadata", {}).get("langgraph_node")
                if node not in _USER_FACING_NODES:
                    continue

                # Appels LLM internes (extraction fallback, classification) :
                # meme noeud que l'appel conversationnel, mais jamais pour le chat.
                if INTERNAL_LLM_TAG in (event.get("tags") or []):
                    continue

                chunk = event["data"]["chunk"]
                content = getattr(chunk, "content", None)
                if not isinstance(content, str) or not content:
                    continue

                cleaned = stripper.feed(content)
                if cleaned:
                    streamed_text += cleaned
                    yield cleaned

            tail = stripper.flush()
            if tail:
                streamed_text += tail
                yield tail
        except Exception:
            logger.exception("Erreur durant le streaming LangGraph")
            yield _APOLOGY_MESSAGE
            return

        # Mettre a jour l'etat avec le resultat complet
        try:
            result = await self._graph.ainvoke(dict(self._state))
            self._state = result
        except Exception:
            logger.exception("Erreur lors de la mise a jour de l'etat post-streaming")
            return

        # Relayer en bloc les messages emis par les noeuds non-streames
        # (await_confirmation, generate_terraform, propose_architecture, etc.).
        # Si quelque chose a deja ete streame, le premier nouveau message AI
        # correspond a gather_requirements et est deja affiche : on le saute.
        new_msgs = self._state.get("messages", [])[messages_before_count:]
        new_ai_msgs = [
            m
            for m in new_msgs
            if isinstance(m, AIMessage)
            and isinstance(m.content, str)
            and m.content.strip()
        ]
        to_relay = new_ai_msgs[1:] if streamed_text.strip() else new_ai_msgs
        for msg in to_relay:
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if streamed_text:
                yield "\n\n"
                streamed_text += "\n\n"
            yield text
            streamed_text += text

    def get_context(self) -> ConversationContext:
        """Retourne une copie du contexte courant au format ConversationContext.

        Adapte le GraphState interne vers le modele ConversationContext
        pour maintenir la compatibilite avec l'UI.
        """
        state = self._state
        requirements = state.get("requirements", ArchitectureRequirements())

        # Convertir les messages LangChain -> Message Pydantic
        history: list[Message] = []
        for msg in state.get("messages", []):
            if isinstance(msg, HumanMessage):
                history.append(Message(role="user", content=msg.content))
            elif isinstance(msg, AIMessage):
                history.append(Message(role="assistant", content=msg.content))

        current_node = state.get("current_node", "gather_requirements")
        conv_state = _NODE_TO_STATE.get(current_node, ConversationState.GATHERING_INFO)

        return ConversationContext(
            state=conv_state,
            history=history,
            requirements=requirements,
            proposed_architecture=state.get("proposed_architecture"),
            session_id=state.get("session_id", ""),
        )

    def reset(self) -> None:
        """Reinitialise la conversation (nouvel echange)."""
        self._state = self._initial_state()
        logger.info(
            "Conversation reinitialisee (session_id=%s)",
            self._state["session_id"],
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _initial_state(self) -> GraphState:
        """Cree un etat initial vierge pour le graphe."""
        return GraphState(
            messages=[],
            session_id=str(uuid4()),
            requirements=ArchitectureRequirements(),
            pricing_data=[],
            proposed_architecture=None,
            architecture_confirmed=False,
            wants_modification=False,
            current_node="gather_requirements",
            error_message=None,
            user_facing_error=None,
            terraform_ready=False,
        )

    def _build_response(self) -> AgentResponse:
        """Traduit le GraphState courant en AgentResponse."""
        state = self._state
        requirements = state.get("requirements", ArchitectureRequirements())
        current_node = state.get("current_node", "gather_requirements")
        conv_state = _NODE_TO_STATE.get(current_node, ConversationState.GATHERING_INFO)

        # Extraire le dernier message assistant
        message = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage):
                message = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        return AgentResponse(
            message=message,
            state=conv_state,
            requirements=requirements,
            ready_for_pricing=requirements.is_complete,
            ready_for_terraform=conv_state in (
                ConversationState.GENERATING_TERRAFORM,
                ConversationState.DONE,
            ),
            missing_info=_compute_missing_info(requirements),
        )

    def _error_response(self) -> AgentResponse:
        """Construit une reponse d'erreur gracieuse."""
        requirements = self._state.get("requirements", ArchitectureRequirements())
        current_node = self._state.get("current_node", "gather_requirements")
        conv_state = _NODE_TO_STATE.get(current_node, ConversationState.GATHERING_INFO)

        return AgentResponse(
            message=_APOLOGY_MESSAGE,
            state=conv_state,
            requirements=requirements,
            ready_for_pricing=False,
            ready_for_terraform=False,
            missing_info=_compute_missing_info(requirements),
        )


class _RequirementsStripper:
    """Buffer de streaming qui supprime les blocs ``<requirements>...</requirements>``.

    Les balises peuvent etre coupees entre deux chunks LLM (`<re` puis
    `quirements>`). On retient donc une queue de longueur suffisante pour
    detecter une balise qui s'amorce, et on bascule en mode ``skip`` entre
    une balise ouvrante et sa fermeture.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._skipping = False

    def feed(self, chunk: str) -> str:
        """Ingere un chunk et retourne le texte safe a yielder."""
        self._buffer += chunk
        out: list[str] = []
        while True:
            if not self._skipping:
                idx = self._buffer.find(_REQ_OPEN)
                if idx >= 0:
                    out.append(self._buffer[:idx])
                    self._buffer = self._buffer[idx + len(_REQ_OPEN):]
                    self._skipping = True
                    continue
                # Pas de balise ouvrante : yielder tout sauf la queue qui
                # pourrait etre un prefixe partiel de "<requirements>".
                reserve = len(_REQ_OPEN) - 1
                if len(self._buffer) > reserve:
                    out.append(self._buffer[:-reserve])
                    self._buffer = self._buffer[-reserve:]
                break
            # Mode skip : on cherche la balise fermante.
            idx = self._buffer.find(_REQ_CLOSE)
            if idx >= 0:
                self._buffer = self._buffer[idx + len(_REQ_CLOSE):]
                self._skipping = False
                continue
            # Pas de fermeture : ne garder que la queue (prefixe potentiel).
            reserve = len(_REQ_CLOSE) - 1
            if len(self._buffer) > reserve:
                self._buffer = self._buffer[-reserve:]
            break
        return "".join(out)

    def flush(self) -> str:
        """Retourne le reste du buffer en fin de streaming."""
        if self._skipping:
            # Balise ouvrante non fermee : on jette le residu (interne).
            self._buffer = ""
            return ""
        out, self._buffer = self._buffer, ""
        return out
