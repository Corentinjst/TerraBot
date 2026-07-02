"""Modèles de données de l'agent conversationnel TerraBot.

Définit la machine à états, les exigences d'architecture extraites,
le contexte de conversation et le format de réponse de l'agent.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, computed_field, model_validator

from app.config import get_settings

logger = logging.getLogger(__name__)


class ConversationState(str, Enum):
    """États de la machine à états conversationnelle."""

    GATHERING_INFO = "gathering_info"
    PROPOSING_ARCHITECTURE = "proposing_architecture"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    GENERATING_TERRAFORM = "generating_terraform"
    DONE = "done"


class CloudProvider(str, Enum):
    """Fournisseurs cloud supportés."""

    AWS = "aws"
    GCP = "gcp"
    AZURE = "azure"


class ServiceType(str, Enum):
    """Catégories de services supportées par le pricing Infracost.

    Toute valeur de `services_needed` doit appartenir à cet enum — c'est
    la clé de lookup de SERVICE_MAP dans `app/agent/nodes.py`.
    """

    COMPUTE = "compute"
    DATABASE = "database"
    STORAGE = "storage"
    CACHE = "cache"


# Mots-clés (lowercased) → catégorie. L'ordre compte : les mots-clés sont
# testés dans l'ordre d'insertion, premier match gagne. On place les termes
# les plus discriminants en premier (ex: "ec2" avant "mariadb" pour que
# "EC2 pour MariaDB" soit classé compute et non database).
_SERVICE_SYNONYMS: dict[str, ServiceType] = {
    # --- compute ---
    "compute": ServiceType.COMPUTE,
    "ec2": ServiceType.COMPUTE,
    "gce": ServiceType.COMPUTE,
    "virtual machine": ServiceType.COMPUTE,
    "vm": ServiceType.COMPUTE,
    "instance": ServiceType.COMPUTE,
    "serveur": ServiceType.COMPUTE,
    "server": ServiceType.COMPUTE,
    # --- cache (avant database : "redis database" → cache) ---
    "cache": ServiceType.CACHE,
    "redis": ServiceType.CACHE,
    "memcached": ServiceType.CACHE,
    "memorystore": ServiceType.CACHE,
    # --- database ---
    "database": ServiceType.DATABASE,
    "rds": ServiceType.DATABASE,
    "sql": ServiceType.DATABASE,
    "mariadb": ServiceType.DATABASE,
    "mysql": ServiceType.DATABASE,
    "postgres": ServiceType.DATABASE,
    "aurora": ServiceType.DATABASE,
    "base de données": ServiceType.DATABASE,
    "base de donnees": ServiceType.DATABASE,
    "bdd": ServiceType.DATABASE,
    # --- storage ---
    "storage": ServiceType.STORAGE,
    "s3": ServiceType.STORAGE,
    "gcs": ServiceType.STORAGE,
    "blob": ServiceType.STORAGE,
    "bucket": ServiceType.STORAGE,
    "stockage": ServiceType.STORAGE,
}


def normalize_service_name(name: str) -> ServiceType | None:
    """Normalise un nom de service libre vers une catégorie supportée.

    Tente d'abord un match exact sur les valeurs de l'enum, puis un match
    par sous-chaîne sur les synonymes connus (FR/EN). Retourne None si
    aucun mot-clé ne correspond (service non tarifable, ex: "OpenSearch").

    Args:
        name: Nom de service tel qu'extrait par le LLM
            (ex: "compute (EC2 for backend app)").

    Returns:
        La catégorie ServiceType correspondante, ou None si inconnue.
    """
    lowered = name.lower().strip()
    try:
        return ServiceType(lowered)
    except ValueError:
        pass
    for keyword, service_type in _SERVICE_SYNONYMS.items():
        if keyword in lowered:
            return service_type
    return None


class ArchitectureRequirements(BaseModel):
    """Paramètres d'architecture extraits de la conversation.

    Les services extraits par le LLM sont normalisés en `ServiceType` :
    les noms libres reconnus (ex: "EC2 pour le backend") sont mappés vers
    leur catégorie, et les services sans tarification connue (ex:
    "OpenSearch") sont conservés tels quels dans `unpriced_services`
    pour être signalés à l'utilisateur.

    Le champ `is_complete` est calculé automatiquement : il est True
    lorsque l'agent dispose d'au moins un provider, une région, et
    soit un budget soit au moins un service identifié.
    """

    providers: list[CloudProvider] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
    budget_usd_month: Decimal | None = None
    services_needed: list[ServiceType] = Field(default_factory=list)
    unpriced_services: list[str] = Field(default_factory=list)
    availability: str | None = None
    extra_constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_services(cls, data: Any) -> Any:
        """Normalise les noms de services libres avant validation.

        Chaque entrée de `services_needed` est mappée vers un `ServiceType`
        via `normalize_service_name`. Les entrées non reconnues sont
        déplacées vers `unpriced_services` (label original conservé).
        """
        if not isinstance(data, dict):
            return data
        raw_services = data.get("services_needed") or []
        if not isinstance(raw_services, list):
            return data

        normalized: list[ServiceType] = []
        unpriced: list[str] = list(data.get("unpriced_services") or [])
        for entry in raw_services:
            if isinstance(entry, ServiceType):
                service_type: ServiceType | None = entry
            elif isinstance(entry, str):
                service_type = normalize_service_name(entry)
            else:
                continue
            if service_type is not None:
                if service_type not in normalized:
                    normalized.append(service_type)
            elif entry not in unpriced:
                logger.info("Service sans tarification connue : %r", entry)
                unpriced.append(entry)

        data["services_needed"] = normalized
        data["unpriced_services"] = unpriced
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_complete(self) -> bool:
        """True quand les informations minimales sont réunies.

        Les services non tarifables comptent aussi : une demande portant
        uniquement sur un service non supporté doit avancer dans le graphe
        pour recevoir un message explicite (plutôt que boucler sur la
        collecte d'informations).
        """
        has_provider = len(self.providers) > 0
        has_region = len(self.regions) > 0
        has_budget_or_services = (
            self.budget_usd_month is not None
            or len(self.services_needed) > 0
            or len(self.unpriced_services) > 0
        )
        return has_provider and has_region and has_budget_or_services


class Message(BaseModel):
    """Un message dans l'historique de conversation."""

    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ConversationContext(BaseModel):
    """État complet d'une session de conversation.

    Contient l'historique des messages, l'état courant de la machine,
    les exigences extraites et la proposition d'architecture éventuelle.
    """

    state: ConversationState = ConversationState.GATHERING_INFO
    history: list[Message] = Field(default_factory=list)
    requirements: ArchitectureRequirements = Field(
        default_factory=ArchitectureRequirements
    )
    proposed_architecture: str | None = None
    session_id: str = Field(default_factory=lambda: str(uuid4()))

    def to_messages_list(self) -> list[dict[str, str]]:
        """Formate l'historique au format attendu par l'API Anthropic.

        Tronque aux `conversation_memory_limit` derniers échanges
        (chaque échange = 1 message user + 1 message assistant = 2 entrées).
        S'assure que la liste commence toujours par un message ``user``
        (exigence de l'API Claude).

        Returns:
            Liste de dicts ``{"role": ..., "content": ...}`` prête pour
            l'API ``messages.create()``.
        """
        settings = get_settings()
        max_messages = settings.conversation_memory_limit * 2
        recent = self.history[-max_messages:] if len(self.history) > max_messages else list(self.history)

        # L'API Claude exige que le premier message soit de rôle "user".
        while recent and recent[0].role != "user":
            recent.pop(0)

        return [{"role": m.role, "content": m.content} for m in recent]


class AgentResponse(BaseModel):
    """Réponse structurée retournée par le ConversationManager.

    Attributes:
        message: Texte de la réponse à afficher à l'utilisateur
            (déjà nettoyé du bloc ``<requirements>``).
        state: État courant de la machine après ce tour.
        requirements: Exigences extraites à date.
        ready_for_pricing: True quand les requirements sont complets.
        ready_for_terraform: True quand l'utilisateur a confirmé.
        missing_info: Liste des informations encore manquantes.
    """

    message: str
    state: ConversationState
    requirements: ArchitectureRequirements
    ready_for_pricing: bool = False
    ready_for_terraform: bool = False
    missing_info: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LangGraph state (étape 4 — orchestration)
# ---------------------------------------------------------------------------


class GraphState(TypedDict):
    """État du graphe LangGraph — source de vérité unique pour l'orchestration.

    Chaque nœud reçoit cet état et retourne un dict partiel
    avec uniquement les clés modifiées (LangGraph merge automatiquement).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    requirements: ArchitectureRequirements
    pricing_data: list[Any]  # list[ServicePricing] — évite l'import circulaire
    proposed_architecture: str | None
    architecture_confirmed: bool
    wants_modification: bool
    current_node: str
    error_message: str | None
    user_facing_error: str | None
    terraform_ready: bool


class ArchitectureProposal(BaseModel):
    """Proposition structurée retournée par le nœud propose_architecture."""

    description: str
    services: list[Any] = Field(default_factory=list)
    total_monthly_cost: Decimal
    cheapest_alternative: Any | None = None
    savings_vs_alternative: Decimal | None = None
    terraform_ready: bool = False
