"""Intégration Infracost : client GraphQL réel et mock de démo.

Point d'entrée unique pour obtenir un client Infracost :

    from app.infracost import get_infracost_client
    client = get_infracost_client()
    pricing = await client.get_service_pricing(query)

Le choix entre client réel et mock est piloté par `settings.use_mock_infracost`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.infracost.models import (
    InfracostAPIError,
    InfracostQuery,
    PricePoint,
    PricingComparison,
    Product,
    ServicePricing,
)

__all__ = [
    "InfracostAPIError",
    "InfracostClientProtocol",
    "InfracostQuery",
    "PricePoint",
    "PricingComparison",
    "Product",
    "ServicePricing",
    "get_infracost_client",
]


@runtime_checkable
class InfracostClientProtocol(Protocol):
    """Interface commune pour le client Infracost (réel et mock)."""

    async def get_service_pricing(self, query: InfracostQuery) -> ServicePricing: ...
    async def compare_options(self, queries: list[InfracostQuery]) -> PricingComparison: ...
    async def get_cheapest_region(self, query: InfracostQuery, regions: list[str]) -> ServicePricing: ...
    async def health_check(self) -> bool: ...
    async def close(self) -> None: ...


def get_infracost_client() -> InfracostClientProtocol:
    """Factory : retourne le client Infracost approprié selon la config.

    Retourne `MockInfracostClient` si `settings.use_mock_infracost` est True,
    sinon `InfracostClient` (réel). C'est le seul endroit du projet où ce
    switch existe.

    Returns:
        Instance conforme à `InfracostClientProtocol`.
    """
    # Imports lazy pour éviter les imports circulaires et le chargement
    # inutile de gql/httpx quand seul le mock est utilisé.
    from app.config import get_settings

    settings = get_settings()

    if settings.use_mock_infracost:
        from app.infracost.mock import MockInfracostClient

        return MockInfracostClient()

    from app.infracost.client import InfracostClient

    assert settings.infracost_api_key is not None  # Garanti par le validateur config
    return InfracostClient(
        api_key=settings.infracost_api_key,
        api_url=settings.infracost_api_url,
        timeout=settings.infracost_timeout_seconds,
        cache_ttl=settings.infracost_cache_ttl_seconds,
    )
