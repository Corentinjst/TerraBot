"""Noeuds du graphe LangGraph pour l'agent TerraBot.

Chaque noeud est une coroutine ``async def node(state: GraphState) -> dict``
qui retourne uniquement les cles modifiees de l'etat.
LangGraph merge automatiquement les modifications.
"""

from __future__ import annotations

import json
import logging
import re
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.models import (
    ArchitectureRequirements,
    CloudProvider,
    GraphState,
)
from app.agent.prompts import EXTRACTION_PROMPT, PROPOSAL_PROMPT, SYSTEM_PROMPT
from app.config import get_settings

if TYPE_CHECKING:
    from app.infracost.models import ServicePricing

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex pour parser le bloc <requirements> (identique a conversation.py)
# ---------------------------------------------------------------------------

REQUIREMENTS_PATTERN = re.compile(
    r"<requirements>\s*(.*?)\s*</requirements>", re.DOTALL
)

# ---------------------------------------------------------------------------
# Mapping services_needed -> queries Infracost par provider
# ---------------------------------------------------------------------------

SERVICE_MAP: dict[str, dict[str, str]] = {
    "compute": {
        "aws": "AmazonEC2",
        "gcp": "Compute Engine",
        "azure": "Virtual Machines",
    },
    "database": {
        "aws": "AmazonRDS",
        "gcp": "Cloud SQL",
        "azure": "Azure SQL",
    },
    "storage": {
        "aws": "AmazonS3",
        "gcp": "Cloud Storage",
        "azure": "Blob Storage",
    },
    "cache": {
        "aws": "AmazonElastiCache",
        "gcp": "Memorystore",
        "azure": "Azure Cache",
    },
}

# Attributs par defaut pour les queries Infracost (instances types)
_DEFAULT_ATTRIBUTES: dict[str, dict[str, dict[str, str]]] = {
    "compute": {
        "aws": {
            "instanceType": "t3.medium",
            "operatingSystem": "Linux",
            "tenancy": "Shared",
            "capacitystatus": "Used",
            "preInstalledSw": "NA",
        },
        "gcp": {},
        "azure": {},
    },
    "database": {
        "aws": {
            "instanceType": "db.t3.medium",
            "databaseEngine": "MySQL",
        },
        "gcp": {
            "resourceGroup": "SQLGen2Instances",
        },
        "azure": {},
    },
    "storage": {"aws": {}, "gcp": {}, "azure": {}},
    "cache": {"aws": {}, "gcp": {}, "azure": {}},
}

_PRODUCT_FAMILIES: dict[str, dict[str, str]] = {
    "compute": {"aws": "Compute Instance"},
    "database": {"aws": "Database Instance"},
}

_APOLOGY_MESSAGE = (
    "Desole, j'ai rencontre un probleme technique. "
    "Pouvez-vous reformuler votre demande ?"
)

# Tag attache aux appels LLM internes (extraction fallback, classification).
# Le streaming vers l'UI (conversation.stream_message) exclut les chunks
# portant ce tag : sans lui, les tokens du second appel LLM d'un noeud
# user-facing (ex: le JSON d'EXTRACTION_PROMPT dans gather_requirements)
# fuiteraient dans le chat, car le filtre par noeud ne les distingue pas.
INTERNAL_LLM_TAG = "terrabot-internal-llm"


def _get_llm() -> ChatAnthropic:
    """Retourne une instance ChatAnthropic configuree depuis les settings."""
    settings = get_settings()
    # NB: les modèles Claude 5 / 4.8 rejettent tout paramètre d'échantillonnage
    # non par défaut (temperature/top_p/top_k renvoient un 400). On pilote donc
    # le comportement par le prompt, sans passer `temperature`.
    return ChatAnthropic(
        model=settings.claude_model,
        max_tokens=settings.claude_max_tokens,
        anthropic_api_key=settings.anthropic_api_key.get_secret_value(),
    )


# ---------------------------------------------------------------------------
# Utilitaires de parsing / merge (extraits de conversation.py)
# ---------------------------------------------------------------------------


def _extract_requirements_block(text: str) -> str | None:
    """Extrait le JSON du bloc ``<requirements>`` s'il est present."""
    match = REQUIREMENTS_PATTERN.search(text)
    return match.group(1).strip() if match else None


def _merge_requirements(
    current: ArchitectureRequirements, new: ArchitectureRequirements
) -> ArchitectureRequirements:
    """Fusionne de nouveaux requirements avec les existants.

    Les champs non-vides du nouveau remplacent ceux de l'ancien.
    """
    return ArchitectureRequirements(
        providers=new.providers or current.providers,
        regions=new.regions or current.regions,
        budget_usd_month=(
            new.budget_usd_month
            if new.budget_usd_month is not None
            else current.budget_usd_month
        ),
        services_needed=new.services_needed or current.services_needed,
        unpriced_services=new.unpriced_services or current.unpriced_services,
        availability=(
            new.availability
            if new.availability is not None
            else current.availability
        ),
        extra_constraints=new.extra_constraints or current.extra_constraints,
    )


def _compute_missing_info(reqs: ArchitectureRequirements) -> list[str]:
    """Calcule la liste des informations encore manquantes."""
    missing: list[str] = []
    if not reqs.providers:
        missing.append("cloud provider (AWS, GCP, Azure)")
    if not reqs.regions:
        missing.append("deployment region")
    if (
        reqs.budget_usd_month is None
        and not reqs.services_needed
        and not reqs.unpriced_services
    ):
        missing.append("monthly budget or desired services")
    return missing


def _content_to_text(content: str | list[Any]) -> str:
    """Extrait le texte d'un ``response.content`` LangChain.

    claude-sonnet-5 peut retourner une liste de blocs de contenu
    (bloc thinking avec signature + bloc texte) au lieu d'une chaine.
    Seuls les blocs texte sont conserves ; ``str(content)`` sur la liste
    produirait la repr Python brute (bug d'affichage du panneau).

    Args:
        content: Contenu du message — chaine ou liste de blocs.

    Returns:
        Le texte concatene des blocs texte, chaine vide si aucun.
    """
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def _total_monthly_cost(pricing_data: list[ServicePricing]) -> Decimal:
    """Somme les couts mensuels d'une liste de ServicePricing.

    Args:
        pricing_data: Resultats de pricing normalises (USD/mois).

    Returns:
        Le cout mensuel total en Decimal, ``Decimal("0")`` si la liste est vide.
    """
    total = Decimal("0")
    for p in pricing_data:
        total += p.monthly_cost if hasattr(p, "monthly_cost") else Decimal("0")
    return total


_NO_PRICING_FALLBACK = (
    "Aucune donnee de tarification disponible pour cette architecture."
)


def format_pricing_recap(pricing_data: list[ServicePricing] | None) -> str:
    """Construit le recap tarifaire markdown (tableau GFM + total) pour le chat.

    Args:
        pricing_data: Resultats de pricing normalises, ou None.

    Returns:
        Un tableau markdown ``| Service | Region | Cout mensuel |`` suivi du
        total mensuel en gras, ou une phrase de repli si aucune donnee.
    """
    if not pricing_data:
        return _NO_PRICING_FALLBACK

    lines = [
        "| Service | Region | Cout mensuel |",
        "|---|---|---|",
    ]
    for p in pricing_data:
        lines.append(f"| {p.service_name} | {p.region} | ${p.monthly_cost:.2f} |")

    total = _total_monthly_cost(pricing_data)
    return "\n".join(lines) + f"\n\n**Total estime : ${total:.2f}/mois**"


# ---------------------------------------------------------------------------
# Noeud 1 : gather_requirements
# ---------------------------------------------------------------------------


async def gather_requirements(state: GraphState) -> dict[str, Any]:
    """Collecte les besoins utilisateur via un echange conversationnel.

    Appelle Claude avec le SYSTEM_PROMPT, parse le bloc <requirements>,
    et merge avec les requirements existants.
    """
    llm = _get_llm()
    messages = state["messages"]

    # Construire les messages pour Claude (system + historique)
    llm_messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

    try:
        response = await llm.ainvoke(llm_messages)
    except Exception:
        logger.exception("Erreur lors de l'appel Claude dans gather_requirements")
        return {
            "error_message": "Erreur de communication avec le LLM.",
            "current_node": "gather_requirements",
        }

    raw_text = _content_to_text(response.content)

    # --- Extraction des requirements ---
    requirements = state["requirements"]
    requirements_json = _extract_requirements_block(raw_text)

    if requirements_json is not None:
        try:
            parsed = ArchitectureRequirements.model_validate_json(requirements_json)
            requirements = _merge_requirements(requirements, parsed)
            logger.info(
                "Requirements extraits : is_complete=%s", requirements.is_complete
            )
        except Exception:
            logger.warning(
                "Echec du parsing JSON du bloc <requirements> : %s",
                requirements_json,
            )
    else:
        # Fallback : extraction via appel LLM dedie
        try:
            history_for_extraction = list(messages)
            if history_for_extraction:
                extraction_messages = [
                    SystemMessage(content=EXTRACTION_PROMPT)
                ] + history_for_extraction
                # Tag interne : ces tokens ne doivent jamais etre streames
                # vers le chat (cf. conversation.stream_message).
                extraction_response = await llm.ainvoke(
                    extraction_messages,
                    config={"tags": [INTERNAL_LLM_TAG]},
                )
                raw_extraction = _content_to_text(extraction_response.content)
                raw_extraction = (
                    raw_extraction.strip()
                    .removeprefix("```json")
                    .removeprefix("```")
                    .removesuffix("```")
                    .strip()
                )
                parsed = ArchitectureRequirements.model_validate_json(raw_extraction)
                requirements = _merge_requirements(requirements, parsed)
        except Exception:
            logger.debug("Extraction fallback echouee", exc_info=True)

    # Nettoyer la reponse du bloc <requirements>
    clean_response = REQUIREMENTS_PATTERN.sub("", raw_text).strip()

    return {
        "messages": [AIMessage(content=clean_response)],
        "requirements": requirements,
        "current_node": "gather_requirements",
    }


# ---------------------------------------------------------------------------
# Noeud 2 : fetch_pricing
# ---------------------------------------------------------------------------


async def fetch_pricing(state: GraphState) -> dict[str, Any]:
    """Interroge Infracost pour recuperer les prix des services identifies.

    Mappe les services_needed vers des InfracostQuery via SERVICE_MAP,
    puis appelle le client Infracost pour chaque combinaison service x provider x region.
    """
    from app.infracost import get_infracost_client
    from app.infracost.models import InfracostQuery

    requirements = state["requirements"]

    # Degradation gracieuse : les services non tarifables sont deja isoles
    # dans requirements.unpriced_services par le validator Pydantic. Si AUCUN
    # service n'est tarifable, on repond avec un message explicite plutot
    # que l'excuse generique.
    if not requirements.services_needed and requirements.unpriced_services:
        unsupported = ", ".join(requirements.unpriced_services)
        supported = ", ".join(SERVICE_MAP.keys())
        logger.warning(
            "Aucun service tarifable (non supportes : %s)", unsupported
        )
        return {
            "error_message": "Aucun service tarifable dans la demande.",
            "user_facing_error": (
                f"Je ne dispose pas encore de tarification pour : {unsupported}. "
                f"Je peux chiffrer les categories suivantes : {supported}. "
                "Voulez-vous reformuler votre besoin autour de ces services, "
                "ou continuer sans estimation de prix pour les autres ?"
            ),
            "current_node": "fetch_pricing",
        }

    client = get_infracost_client()

    pricing_results: list[Any] = []

    try:
        for service_type in requirements.services_needed:
            # services_needed contient des ServiceType — le lookup ne peut
            # normalement plus echouer. On garde un .get() defensif.
            service_key = service_type.value
            service_mapping = SERVICE_MAP.get(service_key)

            if service_mapping is None:
                logger.warning(
                    "Service '%s' non trouve dans SERVICE_MAP, ignore.", service_key
                )
                continue

            for provider in requirements.providers:
                provider_str = provider.value
                infracost_service = service_mapping.get(provider_str)
                if infracost_service is None:
                    continue

                # Attributs par defaut pour ce type de service + provider
                attrs = (
                    _DEFAULT_ATTRIBUTES
                    .get(service_key, {})
                    .get(provider_str, {})
                )
                product_family = (
                    _PRODUCT_FAMILIES
                    .get(service_key, {})
                    .get(provider_str, "")
                )

                for region in requirements.regions:
                    query = InfracostQuery(
                        provider=provider_str,
                        service=infracost_service,
                        region=region,
                        product_family=product_family,
                        attribute_filters=attrs,
                        description=f"{infracost_service} ({region})",
                    )
                    try:
                        pricing = await client.get_service_pricing(query)
                        pricing_results.append(pricing)
                        logger.info(
                            "Pricing obtenu : %s %s = %s/mo",
                            pricing.service_name,
                            pricing.region,
                            pricing.monthly_cost,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Echec pricing pour %s/%s/%s : %s",
                            provider_str,
                            infracost_service,
                            region,
                            exc,
                        )

        # Essayer de trouver des alternatives moins cheres si plusieurs regions
        if len(requirements.regions) > 1:
            # Les comparaisons de region sont deja couvertes ci-dessus
            pass

    except Exception as exc:
        logger.exception("Erreur globale dans fetch_pricing")
        return {
            "error_message": f"Erreur lors de la recuperation des prix : {exc}",
            "current_node": "fetch_pricing",
        }
    finally:
        await client.close()

    if not pricing_results:
        return {
            "error_message": "Aucun prix n'a pu etre recupere pour les services demandes.",
            "current_node": "fetch_pricing",
        }

    if requirements.unpriced_services:
        logger.info(
            "Pricing partiel : %d service(s) sans tarification (%s)",
            len(requirements.unpriced_services),
            ", ".join(requirements.unpriced_services),
        )

    return {
        "pricing_data": pricing_results,
        "current_node": "fetch_pricing",
    }


# ---------------------------------------------------------------------------
# Noeud 3 : propose_architecture
# ---------------------------------------------------------------------------


async def propose_architecture(state: GraphState) -> dict[str, Any]:
    """Genere une proposition d'architecture basee sur les requirements et le pricing.

    Appelle Claude avec PROPOSAL_PROMPT injecte des donnees de pricing,
    et construit une reponse structuree pour l'utilisateur.
    """
    llm = _get_llm()
    requirements = state["requirements"]
    pricing_data = state.get("pricing_data", [])

    # Formater les donnees de pricing pour le prompt
    pricing_text_parts: list[str] = []
    total_cost = _total_monthly_cost(pricing_data)
    for p in pricing_data:
        cost = p.monthly_cost if hasattr(p, "monthly_cost") else Decimal("0")
        pricing_text_parts.append(
            f"- {p.service_name} ({p.region}) : ${cost}/mois"
        )
    pricing_text = "\n".join(pricing_text_parts) if pricing_text_parts else "Aucune donnee de pricing disponible."
    pricing_text += f"\n\n**Cout total estime : ${total_cost}/mois**"

    # Formater les requirements
    req_text = json.dumps(
        {
            "providers": [p.value for p in requirements.providers],
            "regions": requirements.regions,
            "budget_usd_month": str(requirements.budget_usd_month) if requirements.budget_usd_month else None,
            "services_needed": [s.value for s in requirements.services_needed],
            "unpriced_services": requirements.unpriced_services,
            "availability": requirements.availability,
            "extra_constraints": requirements.extra_constraints,
        },
        indent=2,
        ensure_ascii=False,
    )

    prompt = PROPOSAL_PROMPT.format(
        requirements=req_text,
        pricing_data=pricing_text,
    )

    try:
        response = await llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content="Genere la proposition d'architecture."),
        ])
    except Exception:
        logger.exception("Erreur lors de l'appel Claude dans propose_architecture")
        return {
            "error_message": "Erreur lors de la generation de la proposition.",
            "current_node": "propose_architecture",
        }

    proposal_text = _content_to_text(response.content)

    # Le markdown complet vit dans le panneau de droite. Dans le chat on ne
    # pousse qu'un message court de transition pour ne pas dupliquer le
    # contenu (cf. fix 2026-04-29 sur les fuites de chat).
    unpriced_note = ""
    if requirements.unpriced_services:
        unpriced_note = (
            " Note : je n'ai pas de tarification pour "
            f"{', '.join(requirements.unpriced_services)} — ce(s) service(s) "
            "figure(nt) dans l'architecture mais pas dans l'estimation."
        )
    short_msg = (
        "J'ai prepare une proposition d'architecture, visible dans le panneau "
        f"de droite. Cout total estime : ${total_cost:.2f}/mois.{unpriced_note} "
        "Souhaitez-vous que je genere le fichier Terraform correspondant ?"
    )

    return {
        "messages": [AIMessage(content=short_msg)],
        "proposed_architecture": proposal_text,
        "current_node": "await_confirmation",
    }


# ---------------------------------------------------------------------------
# Noeud 4 : await_confirmation
# ---------------------------------------------------------------------------


async def await_confirmation(state: GraphState) -> dict[str, Any]:
    """Analyse le dernier message utilisateur pour detecter la confirmation.

    Appelle Claude avec un prompt minimal pour classifier le message
    en 'confirm', 'modify' ou 'reject'.
    """
    llm = _get_llm()
    messages = state["messages"]

    # Trouver le dernier message utilisateur
    last_user_message = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_user_message = msg.content
            break

    if not last_user_message:
        return {
            "architecture_confirmed": False,
            "wants_modification": False,
            "current_node": "await_confirmation",
        }

    prompt = (
        f"L'utilisateur dit : '{last_user_message}'. Reponds uniquement par "
        "'confirm' si l'utilisateur valide la proposition, 'modify' s'il veut "
        "des ajustements, ou 'reject' s'il refuse completement. Un seul mot."
    )

    try:
        response = await llm.ainvoke(
            [
                SystemMessage(content="Tu es un assistant de classification. Reponds par un seul mot."),
                HumanMessage(content=prompt),
            ],
            config={"tags": [INTERNAL_LLM_TAG]},
        )
        # Chaine vide (aucun bloc texte) => tombe dans la branche "modify"
        decision = _content_to_text(response.content).strip().lower()
    except Exception:
        logger.warning("Echec de la detection de confirmation, defaut : modify")
        decision = "modify"

    if "confirm" in decision:
        logger.info("Confirmation detectee : l'utilisateur valide la proposition.")
        pricing_data = state.get("pricing_data") or []
        recap = format_pricing_recap(pricing_data)
        intro = (
            "Voici le recapitulatif tarifaire de l'architecture retenue :\n\n"
            if pricing_data
            else ""
        )
        content = (
            "✅ Architecture validee !\n\n"
            f"{intro}{recap}\n\n"
            "Parfait, je lance la generation du fichier Terraform."
        )
        return {
            "messages": [AIMessage(content=content)],
            "architecture_confirmed": True,
            "wants_modification": False,
            "current_node": "await_confirmation",
        }
    elif "reject" in decision:
        logger.info("Rejet detecte : retour a la collecte d'informations.")
        return {
            "messages": [AIMessage(
                content="Compris, on repart de zero. Quel type d'infrastructure souhaitez-vous ?"
            )],
            "architecture_confirmed": False,
            "wants_modification": False,
            "requirements": ArchitectureRequirements(),
            "current_node": "await_confirmation",
        }
    else:
        logger.info("Modification demandee : retour a la proposition.")
        return {
            "messages": [AIMessage(
                content="D'accord, quels ajustements souhaitez-vous apporter a la proposition ?"
            )],
            "architecture_confirmed": False,
            "wants_modification": True,
            "current_node": "await_confirmation",
        }


# ---------------------------------------------------------------------------
# Noeud 5 : generate_terraform (stub — etape 5)
# ---------------------------------------------------------------------------


async def generate_terraform(state: GraphState) -> dict[str, Any]:
    """Genere le fichier Terraform correspondant a l'architecture confirmee.

    .. note::
        Stub pour l'etape 4. L'implementation complete est prevue a l'etape 5.
    """
    # TODO: etape 5 — implementation complete de la generation Terraform
    logger.info("generate_terraform : stub actif (etape 5 a venir)")
    return {
        "messages": [AIMessage(
            content=(
                "La generation Terraform est en cours de developpement "
                "(implementee a l'etape 5). Votre architecture a ete validee "
                "et sera bientot convertie en fichier `.tf` !"
            )
        )],
        "terraform_ready": True,
        "current_node": "done",
    }


# ---------------------------------------------------------------------------
# Noeud 6 : handle_error
# ---------------------------------------------------------------------------


async def handle_error(state: GraphState) -> dict[str, Any]:
    """Gere les erreurs survenues dans les autres noeuds.

    Logue l'erreur complete, retourne un message lisible a l'utilisateur
    sans exposer les details techniques, et remet le graphe en etat de
    continuer la conversation.
    """
    error_msg = state.get("error_message", "Erreur inconnue")
    logger.error("Erreur dans le graphe : %s", error_msg)

    # Si le noeud fautif a fourni un message destine a l'utilisateur
    # (ex: services non tarifables), on l'affiche tel quel plutot que
    # l'excuse generique.
    user_message = state.get("user_facing_error") or _APOLOGY_MESSAGE

    return {
        "messages": [AIMessage(content=user_message)],
        "error_message": None,
        "user_facing_error": None,
        "current_node": "gather_requirements",
    }
