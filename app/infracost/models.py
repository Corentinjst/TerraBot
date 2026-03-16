"""Modèles de données pour l'intégration Infracost.

Définit les modèles Pydantic pour les requêtes, les réponses brutes de l'API
GraphQL et les résultats normalisés. Tous les montants monétaires utilisent
`Decimal` pour éviter les erreurs d'arrondi.
"""

from __future__ import annotations

import hashlib
import logging
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Standard industrie : nombre moyen d'heures par mois (24 × 365 / 12 ≈ 730).
HOURS_PER_MONTH = Decimal("730")


# ---------------------------------------------------------------------------
# Exception custom
# ---------------------------------------------------------------------------


class InfracostAPIError(Exception):
    """Erreur levée lors d'un problème avec l'API Infracost.

    Attributes:
        message: Description lisible de l'erreur.
        original_error: Exception d'origine (réseau, parsing, etc.) si disponible.
    """

    def __init__(self, message: str, original_error: Exception | None = None) -> None:
        self.message = message
        self.original_error = original_error
        super().__init__(message)


# ---------------------------------------------------------------------------
# Modèles de réponse API (mirroring du schéma GraphQL Infracost)
# ---------------------------------------------------------------------------


class PricePoint(BaseModel):
    """Un point de prix retourné par l'API Infracost.

    Attributes:
        usd: Prix unitaire en USD (alias "USD" pour le mapping GraphQL).
        unit: Unité de facturation (ex: "Hrs", "GB-Mo").
        description: Description du tarif (ex: "Linux/UNIX Usage").
    """

    model_config = ConfigDict(populate_by_name=True)

    usd: Decimal = Field(alias="USD")
    unit: str
    description: str


class Product(BaseModel):
    """Un produit retourné par la query `products` de l'API Infracost.

    Attributes:
        vendor_name: Nom du fournisseur cloud (ex: "aws", "gcp").
        service: Nom du service Infracost (ex: "AmazonEC2").
        product_family: Famille de produit (ex: "Compute Instance").
        region: Code de région cloud (ex: "us-east-1").
        prices: Liste des points de prix on-demand.
    """

    model_config = ConfigDict(populate_by_name=True)

    vendor_name: str = Field(alias="vendorName")
    service: str
    product_family: str = Field(alias="productFamily")
    region: str
    prices: list[PricePoint]


# ---------------------------------------------------------------------------
# Modèle de requête
# ---------------------------------------------------------------------------


class InfracostQuery(BaseModel):
    """Paramètres d'une requête de pricing Infracost.

    Attributes:
        provider: Fournisseur cloud ("aws", "gcp", "azure").
        service: Nom du service Infracost (ex: "AmazonEC2", "Cloud SQL").
        region: Code de région (ex: "us-east-1", "us-central1").
        attribute_filters: Filtres d'attributs spécifiques au service
            (ex: {"instanceType": "t3.medium", "operatingSystem": "Linux"}).
        description: Label lisible pour les logs et l'affichage
            (ex: "EC2 t3.medium"). N'affecte pas la requête.
    """

    provider: str
    service: str
    region: str
    product_family: str = ""
    attribute_filters: dict[str, str] = Field(default_factory=dict)
    description: str = ""

    @property
    def cache_key(self) -> str:
        """Clé de cache déterministe basée sur les paramètres de requête.

        Exclut `description` car c'est un label cosmétique qui ne change
        pas la requête GraphQL.
        """
        payload = self.model_dump_json(exclude={"description"})
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_graphql_variables(self) -> dict[str, Any]:
        """Convertit la query en variables GraphQL pour l'API Infracost.

        Returns:
            Dict prêt à être passé comme `variable_values` à gql.
        """
        filters: dict[str, Any] = {
            "vendorName": self.provider,
            "service": self.service,
            "region": self.region,
        }
        if self.product_family:
            filters["productFamily"] = self.product_family
        if self.attribute_filters:
            filters["attributeFilters"] = [
                {"key": k, "value": v}
                for k, v in self.attribute_filters.items()
            ]
        return {"filter": filters}


# ---------------------------------------------------------------------------
# Modèles de résultat normalisé
# ---------------------------------------------------------------------------


class ServicePricing(BaseModel):
    """Résultat normalisé de pricing — USD/mois.

    Attributes:
        provider: Fournisseur cloud ("aws", "gcp", "azure").
        service_name: Label lisible (ex: "EC2 t3.medium").
        region: Région cloud interrogée.
        monthly_cost: Coût mensuel estimé en USD.
        unit: Unité normalisée (toujours "USD/mo").
        raw_products: Produits bruts retournés par l'API pour traçabilité.
    """

    provider: str
    service_name: str
    region: str
    monthly_cost: Decimal
    unit: str = "USD/mo"
    raw_products: list[Product] = Field(default_factory=list)


class PricingComparison(BaseModel):
    """Regroupement de plusieurs options de pricing pour comparaison.

    Attributes:
        options: Liste des options de pricing comparées.
    """

    options: list[ServicePricing]

    @property
    def cheapest(self) -> ServicePricing:
        """Retourne l'option la moins chère.

        Raises:
            ValueError: Si la liste d'options est vide.
        """
        if not self.options:
            raise ValueError("Aucune option de pricing à comparer.")
        return min(self.options, key=lambda o: o.monthly_cost)

    @property
    def most_expensive(self) -> ServicePricing:
        """Retourne l'option la plus chère.

        Raises:
            ValueError: Si la liste d'options est vide.
        """
        if not self.options:
            raise ValueError("Aucune option de pricing à comparer.")
        return max(self.options, key=lambda o: o.monthly_cost)

    def sorted_by_cost(self) -> list[ServicePricing]:
        """Retourne les options triées par coût croissant."""
        return sorted(self.options, key=lambda o: o.monthly_cost)


# ---------------------------------------------------------------------------
# Helper de normalisation
# ---------------------------------------------------------------------------


def normalize_to_monthly(usd: Decimal, unit: str) -> tuple[Decimal, str]:
    """Convertit un prix unitaire en coût mensuel USD.

    Args:
        usd: Prix unitaire brut en USD.
        unit: Unité de facturation retournée par l'API (ex: "Hrs", "GB-Mo").

    Returns:
        Tuple (coût_mensuel, "USD/mo").
    """
    unit_lower = unit.lower()
    if unit_lower in ("hrs", "hours"):
        return usd * HOURS_PER_MONTH, "USD/mo"
    if unit_lower in ("gb-mo", "gb", "gb-month"):
        # Déjà un prix mensuel par GB — on retourne tel quel.
        return usd, "USD/mo"
    logger.warning(
        "Unité de facturation inconnue '%s' — prix retourné sans conversion.",
        unit,
    )
    return usd, "USD/mo"
