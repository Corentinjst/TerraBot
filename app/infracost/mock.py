"""Mock d'Infracost pour le développement et la démo hors quota.

Expose `MockInfracostClient` avec la même interface que `InfracostClient`.
Les prix sont des valeurs réalistes basées sur la grille tarifaire publique
des providers cloud (relevés manuellement, avril 2026).

Services couverts :
    - AWS   : EC2 (t3.medium), RDS MySQL (db.t3.medium), S3 standard
    - GCP   : Cloud SQL (db-n1-standard-2), Cloud Storage standard
    - Azure : Blob Storage (LRS Hot)
"""

from __future__ import annotations

import asyncio
import logging
import random
from decimal import Decimal

from app.infracost.models import (
    HOURS_PER_MONTH,
    InfracostAPIError,
    InfracostQuery,
    PricePoint,
    PricingComparison,
    Product,
    ServicePricing,
    normalize_to_monthly,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Catalogue de prix mock — valeurs réalistes (us-east-1 / us-central1)
# ---------------------------------------------------------------------------

_MockEntry = dict  # alias pour lisibilité

MOCK_CATALOG: dict[tuple[str, str], _MockEntry] = {
    # AWS EC2 t3.medium : $0.0416/hr → ~$30.37/mo
    ("aws", "AmazonEC2"): {
        "raw_price_usd": Decimal("0.0416"),
        "unit": "Hrs",
        "product_family": "Compute Instance",
        "description": "Linux/UNIX (Amazon VPC), t3.medium reserved",
        "default_region": "us-east-1",
    },
    # AWS RDS db.t3.medium MySQL : $0.0672/hr → ~$49.06/mo
    ("aws", "AmazonRDS"): {
        "raw_price_usd": Decimal("0.0672"),
        "unit": "Hrs",
        "product_family": "Database Instance",
        "description": "MySQL, db.t3.medium, Single-AZ",
        "default_region": "us-east-1",
    },
    # AWS S3 Standard : $0.023/GB-Mo
    ("aws", "AmazonS3"): {
        "raw_price_usd": Decimal("0.023"),
        "unit": "GB-Mo",
        "product_family": "Storage",
        "description": "S3 Standard storage, first 50 TB/month",
        "default_region": "us-east-1",
    },
    # GCP Cloud SQL db-n1-standard-2 : $0.0700/hr → ~$51.10/mo
    ("gcp", "Cloud SQL"): {
        "raw_price_usd": Decimal("0.0700"),
        "unit": "Hrs",
        "product_family": "Database Instance",
        "description": "Cloud SQL for MySQL, db-n1-standard-2",
        "default_region": "us-central1",
    },
    # GCP Cloud Storage Standard : $0.020/GB-Mo
    ("gcp", "Cloud Storage"): {
        "raw_price_usd": Decimal("0.020"),
        "unit": "GB-Mo",
        "product_family": "Storage",
        "description": "Standard Storage, US multi-region",
        "default_region": "us-central1",
    },
    # Azure Blob Storage (LRS Hot) : $0.018/GB-Mo
    ("azure", "Blob Storage"): {
        "raw_price_usd": Decimal("0.018"),
        "unit": "GB-Mo",
        "product_family": "Storage",
        "description": "Blob Storage, LRS, Hot tier",
        "default_region": "eastus",
    },
    # GCP Compute Engine n2-standard-2 : $0.0971/hr → ~$70.88/mo
    ("gcp", "Compute Engine"): {
        "raw_price_usd": Decimal("0.0971"),
        "unit": "Hrs",
        "product_family": "Compute Instance",
        "description": "N2 Instance Core + RAM, n2-standard-2",
        "default_region": "us-central1",
    },
    # Azure VM D2s v3 : $0.096/hr → ~$70.08/mo
    ("azure", "Virtual Machines"): {
        "raw_price_usd": Decimal("0.096"),
        "unit": "Hrs",
        "product_family": "Compute Instance",
        "description": "D2s v3, Linux, pay-as-you-go",
        "default_region": "eastus",
    },
    # Azure SQL Database S2 : $0.101/hr → ~$73.73/mo
    ("azure", "Azure SQL"): {
        "raw_price_usd": Decimal("0.101"),
        "unit": "Hrs",
        "product_family": "Database Instance",
        "description": "Azure SQL Database, Standard S2",
        "default_region": "eastus",
    },
    # AWS ElastiCache cache.t3.medium : $0.068/hr → ~$49.64/mo
    ("aws", "AmazonElastiCache"): {
        "raw_price_usd": Decimal("0.068"),
        "unit": "Hrs",
        "product_family": "Cache Instance",
        "description": "Redis, cache.t3.medium",
        "default_region": "us-east-1",
    },
    # GCP Memorystore Redis Basic M1 : $0.049/hr → ~$35.77/mo
    ("gcp", "Memorystore"): {
        "raw_price_usd": Decimal("0.049"),
        "unit": "Hrs",
        "product_family": "Cache Instance",
        "description": "Memorystore for Redis, Basic Tier, M1",
        "default_region": "us-central1",
    },
    # Azure Cache for Redis C1 : $0.055/hr → ~$40.15/mo
    ("azure", "Azure Cache"): {
        "raw_price_usd": Decimal("0.055"),
        "unit": "Hrs",
        "product_family": "Cache Instance",
        "description": "Azure Cache for Redis, Standard C1",
        "default_region": "eastus",
    },
}

# Facteurs de prix régionaux (simplification : seules quelques régions varient).
_REGION_COST_FACTORS: dict[str, Decimal] = {
    "us-east-1": Decimal("1.00"),
    "us-west-2": Decimal("1.00"),
    "eu-west-1": Decimal("1.08"),
    "eu-west-3": Decimal("1.10"),
    "ap-southeast-1": Decimal("1.12"),
    "us-central1": Decimal("1.00"),
    "europe-west1": Decimal("1.09"),
    "eastus": Decimal("1.00"),
    "westeurope": Decimal("1.07"),
}


def _region_factor(region: str) -> Decimal:
    """Retourne le facteur de coût pour une région (1.0 par défaut)."""
    return _REGION_COST_FACTORS.get(region, Decimal("1.05"))


class MockInfracostClient:
    """Implémentation mockée d'InfracostClient, sans appel réseau.

    Retourne des données statiques réalistes avec un délai simulé
    de 50-150 ms pour reproduire le comportement réseau.
    """

    def __init__(self, **kwargs: object) -> None:
        """Initialise le mock. Les paramètres sont ignorés (compat d'interface)."""
        logger.debug("MockInfracostClient initialisé (mode démo).")

    async def get_service_pricing(self, query: InfracostQuery) -> ServicePricing:
        """Retourne un pricing mocké pour le service demandé.

        Args:
            query: Paramètres de la requête de pricing.

        Returns:
            ServicePricing avec des prix réalistes.

        Raises:
            InfracostAPIError: Si le service n'est pas dans le catalogue mock.
        """
        # Simuler la latence réseau.
        await asyncio.sleep(random.uniform(0.05, 0.15))

        key = (query.provider, query.service)
        entry = MOCK_CATALOG.get(key)
        if entry is None:
            raise InfracostAPIError(
                f"Service inconnu dans le mock : {query.provider}/{query.service}. "
                f"Services disponibles : {[f'{p}/{s}' for p, s in MOCK_CATALOG]}"
            )

        raw_price = entry["raw_price_usd"]
        factor = _region_factor(query.region)
        adjusted_price = raw_price * factor

        monthly_cost, unit = normalize_to_monthly(adjusted_price, entry["unit"])

        price_point = PricePoint(
            usd=adjusted_price,
            unit=entry["unit"],
            description=entry["description"],
        )
        product = Product(
            vendor_name=query.provider,
            service=query.service,
            product_family=entry["product_family"],
            region=query.region,
            prices=[price_point],
        )
        pricing = ServicePricing(
            provider=query.provider,
            service_name=query.description or query.service,
            region=query.region,
            monthly_cost=monthly_cost,
            unit=unit,
            raw_products=[product],
        )

        logger.info(
            "Mock pricing | service=%s region=%s cost=%s",
            pricing.service_name,
            pricing.region,
            pricing.monthly_cost,
        )
        return pricing

    async def compare_options(
        self, queries: list[InfracostQuery]
    ) -> PricingComparison:
        """Compare le pricing de plusieurs services (version mock).

        Args:
            queries: Liste de requêtes à comparer.

        Returns:
            PricingComparison contenant toutes les options.
        """
        options = [await self.get_service_pricing(q) for q in queries]
        return PricingComparison(options=options)

    async def get_cheapest_region(
        self, query: InfracostQuery, regions: list[str]
    ) -> ServicePricing:
        """Retourne le pricing de la région la moins chère.

        Note: Le mock utilise des facteurs de coût simplifiés. En pratique,
        us-east-1 (AWS), us-central1 (GCP) et eastus (Azure) sont les moins
        chers — ce qui correspond au comportement réel dans la majorité des cas.

        Args:
            query: Requête de base (provider, service, filtres).
            regions: Liste de codes de région à comparer.

        Returns:
            ServicePricing de la région la moins chère.
        """
        queries = [
            query.model_copy(
                update={"region": region, "description": f"{query.description} ({region})"}
            )
            for region in regions
        ]
        comparison = await self.compare_options(queries)
        return comparison.cheapest

    async def health_check(self) -> bool:
        """Toujours True pour le mock (avec un léger délai simulé)."""
        await asyncio.sleep(random.uniform(0.01, 0.05))
        return True

    async def close(self) -> None:
        """No-op : rien à fermer côté mock."""
        logger.debug("MockInfracostClient fermé (no-op).")
