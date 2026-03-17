"""Client GraphQL asynchrone pour l'API Infracost.

Expose `InfracostClient` qui interroge l'endpoint GraphQL Infracost pour
récupérer les prix on-demand des services cloud (AWS, GCP, Azure).

Le client intègre :
- Un cache TTL de 1 heure pour limiter les appels réseau.
- Un logging structuré de chaque requête (service, région, prix, durée, cache).
- Une validation Pydantic systématique des réponses brutes.
"""

from __future__ import annotations

import logging
import time
from decimal import Decimal

from cachetools import TTLCache
from gql import Client, gql
from gql.transport.httpx import HTTPXAsyncTransport
from pydantic import SecretStr

from app.infracost.models import (
    InfracostAPIError,
    InfracostQuery,
    PricingComparison,
    Product,
    ServicePricing,
    normalize_to_monthly,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Query GraphQL (identique pour tous les services, seules les variables changent)
# ---------------------------------------------------------------------------

PRODUCTS_QUERY = gql("""
    query($filter: ProductFilter!) {
      products(filter: $filter) {
        vendorName
        service
        productFamily
        region
        prices(filter: { purchaseOption: "on_demand" }) {
          USD
          unit
          description
        }
      }
    }
""")


class InfracostClient:
    """Client GraphQL pour récupérer les prix Infracost en temps réel.

    Attributes:
        _api_key: Clé API Infracost (masquée via SecretStr).
        _api_url: Endpoint GraphQL Infracost.
        _timeout: Timeout HTTP par requête (secondes).
        _cache: Cache TTL (1 heure, 256 entrées max).
    """

    def __init__(self, api_key: SecretStr, api_url: str, timeout: int, cache_ttl: int = 3600) -> None:
        """Initialise le client avec transport httpx et cache TTL.

        Args:
            api_key: Clé API Infracost (injectée depuis `Settings`).
            api_url: URL de l'endpoint GraphQL Infracost.
            timeout: Timeout HTTP par requête, en secondes.
            cache_ttl: Durée du cache TTL en secondes (défaut: 3600 = 1h).
        """
        self._api_key = api_key
        self._api_url = api_url
        self._timeout = timeout
        self._cache: TTLCache[str, ServicePricing] = TTLCache(maxsize=256, ttl=cache_ttl)
        self._transport = HTTPXAsyncTransport(
            url=api_url,
            headers={"X-Api-Key": api_key.get_secret_value()},
            timeout=timeout,
        )
        self._gql_client = Client(
            transport=self._transport,
            fetch_schema_from_transport=False,
        )

    async def get_service_pricing(self, query: InfracostQuery) -> ServicePricing:
        """Récupère le prix mensuel normalisé pour un service cloud.

        Vérifie le cache TTL avant tout appel réseau. Les réponses brutes
        sont systématiquement validées via les modèles Pydantic.

        Args:
            query: Paramètres de la requête de pricing.

        Returns:
            ServicePricing normalisé en USD/mois.

        Raises:
            InfracostAPIError: Si l'API retourne une erreur, une réponse vide,
                ou si la connexion échoue.
        """
        # --- Cache hit ---
        cached = self._cache.get(query.cache_key)
        if cached is not None:
            logger.info(
                "Infracost cache HIT | service=%s region=%s cost=%s",
                query.description or query.service,
                query.region,
                cached.monthly_cost,
            )
            return cached

        # --- Appel réseau ---
        start = time.monotonic()
        try:
            async with self._gql_client as session:
                result = await session.execute(
                    PRODUCTS_QUERY,
                    variable_values=query.to_graphql_variables(),
                )
        except Exception as exc:
            raise InfracostAPIError(
                f"Erreur lors de l'appel Infracost pour {query.description or query.service} "
                f"({query.region}): {exc}",
                original_error=exc,
            ) from exc

        duration_ms = (time.monotonic() - start) * 1000

        # --- Parsing et validation Pydantic ---
        raw_products = result.get("products", [])
        if not raw_products:
            raise InfracostAPIError(
                f"Aucun produit trouvé pour {query.description or query.service} "
                f"({query.provider}, {query.region})."
            )

        products = [Product.model_validate(p) for p in raw_products]

        logger.debug(
            "Infracost raw | service=%s products=%d first_prices=%s",
            query.description or query.service,
            len(products),
            [
                {"usd": str(p.usd), "unit": p.unit, "desc": p.description[:60]}
                for prod in products[:3]
                for p in prod.prices[:3]
            ],
        )

        # Collecter tous les prix non nuls et prendre le minimum,
        # pour éviter de tomber sur une entrée free-tier à $0.
        candidates: list[tuple[Decimal, str]] = []
        for product in products:
            for price in product.prices:
                if price.usd > 0:
                    candidates.append(normalize_to_monthly(price.usd, price.unit))

        if candidates:
            monthly_cost, unit = min(candidates, key=lambda c: c[0])
        else:
            monthly_cost, unit = Decimal("0"), "USD/mo"

        pricing = ServicePricing(
            provider=query.provider,
            service_name=query.description or query.service,
            region=query.region,
            monthly_cost=monthly_cost,
            unit=unit,
            raw_products=products,
        )

        # --- Cache store ---
        self._cache[query.cache_key] = pricing

        logger.info(
            "Infracost cache MISS | service=%s region=%s cost=%s duration_ms=%.0f",
            pricing.service_name,
            pricing.region,
            pricing.monthly_cost,
            duration_ms,
        )

        return pricing

    async def compare_options(
        self, queries: list[InfracostQuery]
    ) -> PricingComparison:
        """Compare le pricing de plusieurs services ou configurations.

        Les appels sont séquentiels pour respecter les limites de l'API.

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
        """Trouve la région la moins chère pour un service donné.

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
        """Vérifie que l'API Infracost est accessible.

        Effectue une requête minimale (EC2 t3.micro us-east-1) et retourne
        True si elle aboutit, False sinon.
        """
        try:
            probe = InfracostQuery(
                provider="aws",
                service="AmazonEC2",
                region="us-east-1",
                product_family="Compute Instance",
                attribute_filters={
                    "instanceType": "t3.micro",
                    "operatingSystem": "Linux",
                    "tenancy": "Shared",
                    "capacitystatus": "Used",
                    "preInstalledSw": "NA",
                },
                description="health-check",
            )
            await self.get_service_pricing(probe)
            return True
        except InfracostAPIError:
            return False

    async def close(self) -> None:
        """Ferme le transport HTTP sous-jacent."""
        await self._transport.close()
        logger.debug("InfracostClient fermé.")
