"""Tests unitaires et d'intégration pour le module Infracost.

Tests unitaires (mock uniquement, pas d'appel réseau) :
    - test_mock_ec2_pricing
    - test_mock_rds_pricing
    - test_mock_unknown_service_raises
    - test_pricing_comparison_cheapest
    - test_cache_hit
    - test_factory_returns_mock

Test d'intégration (appel réel, skippé sans clé API) :
    - test_real_ec2_pricing
"""

from __future__ import annotations

import os
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest

from app.infracost.models import (
    InfracostAPIError,
    InfracostQuery,
    PricingComparison,
    ServicePricing,
)
from app.infracost.mock import MockInfracostClient


# ---------------------------------------------------------------------------
# Fixtures locales
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client() -> MockInfracostClient:
    return MockInfracostClient()


@pytest.fixture
def s3_query() -> InfracostQuery:
    return InfracostQuery(
        provider="aws",
        service="AmazonS3",
        region="us-east-1",
        description="S3 Standard",
    )


# ---------------------------------------------------------------------------
# Tests unitaires (mock)
# ---------------------------------------------------------------------------


async def test_mock_ec2_pricing(
    mock_client: MockInfracostClient, ec2_query: InfracostQuery
) -> None:
    """Vérifie que le mock retourne un ServicePricing valide pour EC2."""
    pricing = await mock_client.get_service_pricing(ec2_query)

    assert isinstance(pricing, ServicePricing)
    assert pricing.provider == "aws"
    assert pricing.monthly_cost > 0
    assert pricing.unit == "USD/mo"
    assert len(pricing.raw_products) == 1
    assert pricing.raw_products[0].service == "AmazonEC2"


async def test_mock_rds_pricing(
    mock_client: MockInfracostClient, rds_query: InfracostQuery
) -> None:
    """Vérifie que le mock retourne un ServicePricing réaliste pour RDS."""
    pricing = await mock_client.get_service_pricing(rds_query)

    assert isinstance(pricing, ServicePricing)
    assert pricing.provider == "aws"
    assert Decimal("20") < pricing.monthly_cost < Decimal("200")
    assert pricing.unit == "USD/mo"


async def test_mock_unknown_service_raises(mock_client: MockInfracostClient) -> None:
    """Vérifie que le mock lève InfracostAPIError pour un service inconnu."""
    unknown_query = InfracostQuery(
        provider="aws",
        service="UnknownService",
        region="us-east-1",
        description="Service bidon",
    )
    with pytest.raises(InfracostAPIError, match="Service inconnu"):
        await mock_client.get_service_pricing(unknown_query)


async def test_mock_covers_full_service_map(
    mock_client: MockInfracostClient,
) -> None:
    """Chaque paire (provider, service) de SERVICE_MAP doit résoudre dans le mock.

    Garantit qu'un service valide côté agent ne peut pas échouer silencieusement
    sous le mock (régression vue avec gcp/Compute Engine et tout le cache).
    """
    from app.agent.nodes import SERVICE_MAP

    for category, providers in SERVICE_MAP.items():
        for provider, service in providers.items():
            query = InfracostQuery(
                provider=provider,
                service=service,
                region="us-east-1",
                description=f"{category} ({provider})",
            )
            pricing = await mock_client.get_service_pricing(query)
            assert pricing.monthly_cost > 0, f"{provider}/{service}"


async def test_pricing_comparison_cheapest(
    mock_client: MockInfracostClient,
    ec2_query: InfracostQuery,
    s3_query: InfracostQuery,
) -> None:
    """Vérifie que compare_options identifie l'option la moins chère."""
    comparison = await mock_client.compare_options([ec2_query, s3_query])

    assert isinstance(comparison, PricingComparison)
    assert len(comparison.options) == 2
    assert comparison.cheapest.monthly_cost <= comparison.most_expensive.monthly_cost
    # S3 (prix par GB) est forcément moins cher que EC2 (compute).
    assert comparison.cheapest.service_name == "S3 Standard"


async def test_cache_hit(ec2_query: InfracostQuery) -> None:
    """Vérifie que deux appels identiques au client réel ne génèrent qu'un seul appel réseau."""
    from app.infracost.client import InfracostClient
    from pydantic import SecretStr

    # Simuler une réponse GraphQL valide.
    fake_response = {
        "products": [
            {
                "vendorName": "aws",
                "service": "AmazonEC2",
                "productFamily": "Compute Instance",
                "region": "us-east-1",
                "prices": [
                    {
                        "USD": "0.0416",
                        "unit": "Hrs",
                        "description": "Linux/UNIX Usage",
                    }
                ],
            }
        ]
    }

    # Patcher le transport httpx pour intercepter tout appel réseau.
    # On remplace execute de la session gql par un mock.
    execute_mock = AsyncMock(return_value=fake_response)

    with patch(
        "gql.Client.__aenter__",
        return_value=AsyncMock(execute=execute_mock),
    ), patch(
        "gql.Client.__aexit__",
        return_value=None,
    ):
        client = InfracostClient(
            api_key=SecretStr("fake-key"),
            api_url="https://fake.test/graphql",
            timeout=10,
        )

        result1 = await client.get_service_pricing(ec2_query)
        result2 = await client.get_service_pricing(ec2_query)

    # Le 2e appel doit venir du cache (même objet).
    assert result1.monthly_cost == result2.monthly_cost
    assert result1 is result2  # Même référence = cache hit
    # Un seul appel réseau effectué (le 2e vient du cache).
    assert execute_mock.call_count == 1


async def test_factory_returns_mock(mock_settings: object) -> None:
    """Vérifie que get_infracost_client() retourne MockInfracostClient quand mock=True."""
    from app.infracost import get_infracost_client

    client = get_infracost_client()
    assert isinstance(client, MockInfracostClient)


# ---------------------------------------------------------------------------
# Test d'intégration (appel réel à l'API)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("INFRACOST_API_KEY"),
    reason="INFRACOST_API_KEY non définie — test d'intégration skippé.",
)
async def test_real_ec2_pricing() -> None:
    """Appel réel à l'API Infracost pour EC2 t3.medium en us-east-1.

    Vérifie que le prix retourné est dans une plage de sanité (> 0, < 200 USD/mo).
    """
    from pydantic import SecretStr

    from app.infracost.client import InfracostClient

    api_key = os.environ["INFRACOST_API_KEY"]
    client = InfracostClient(
        api_key=SecretStr(api_key),
        api_url="https://pricing.api.infracost.io/graphql",
        timeout=15,
    )

    query = InfracostQuery(
        provider="aws",
        service="AmazonEC2",
        region="us-east-1",
        product_family="Compute Instance",
        attribute_filters={
            "instanceType": "t3.medium",
            "operatingSystem": "Linux",
            "tenancy": "Shared",
            "capacitystatus": "Used",
            "preInstalledSw": "NA",
        },
        description="EC2 t3.medium (intégration)",
    )

    try:
        pricing = await client.get_service_pricing(query)
        assert pricing.monthly_cost > 0
        assert pricing.monthly_cost < 200
        assert pricing.provider == "aws"
        assert pricing.region == "us-east-1"
    finally:
        await client.close()
