"""Fixtures pytest partagées par tous les tests de TerraBot.

Les fixtures définies ici sont automatiquement disponibles dans tous les
sous-dossiers `tests/` sans import explicite.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Iterator

import pytest

from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    """Vide le cache `get_settings()` avant et après chaque test.

    Indispensable parce que `get_settings` utilise `@lru_cache` : sans ce
    reset, la première configuration chargée contaminerait tous les tests
    suivants (notamment ceux qui manipulent des env vars via `monkeypatch`).
    """
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def mock_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Retourne une instance `Settings` isolée de l'environnement réel.

    Toutes les variables sensibles sont renseignées avec des valeurs de test,
    et `use_mock_infracost` est activé pour qu'aucun appel réseau ne soit
    déclenché par inadvertance.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("INFRACOST_API_KEY", "test-infracost-key")
    monkeypatch.setenv("USE_MOCK_INFRACOST", "true")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("APP_ENV", "dev")
    return get_settings()


@pytest.fixture
def sample_infracost_response() -> dict[str, Any]:
    """Réponse Infracost factice, calquée sur le format GraphQL réel."""
    return {
        "products": [
            {
                "vendorName": "aws",
                "service": "AmazonEC2",
                "productFamily": "Compute Instance",
                "region": "eu-west-3",
                "prices": [
                    {
                        "unit": "Hrs",
                        "USD": "0.0116",
                        "description": "Linux/UNIX Usage",
                    }
                ],
            }
        ]
    }


@pytest.fixture
def ec2_query() -> "InfracostQuery":
    """Requête de pricing EC2 t3.medium us-east-1 pour les tests."""
    from app.infracost.models import InfracostQuery

    return InfracostQuery(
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
        description="EC2 t3.medium",
    )


@pytest.fixture
def rds_query() -> "InfracostQuery":
    """Requête de pricing RDS db.t3.medium MySQL us-east-1 pour les tests."""
    from app.infracost.models import InfracostQuery

    return InfracostQuery(
        provider="aws",
        service="AmazonRDS",
        region="us-east-1",
        product_family="Database Instance",
        attribute_filters={
            "instanceType": "db.t3.medium",
            "databaseEngine": "MySQL",
        },
        description="RDS db.t3.medium MySQL",
    )


@pytest.fixture
def sample_architecture() -> dict[str, Any]:
    """Architecture cible factice utilisée par les tests du générateur Terraform."""
    return {
        "provider": "aws",
        "region": "eu-west-3",
        "monthly_budget_usd": Decimal("100"),
        "high_availability": False,
        "services": [
            {"type": "ec2", "instance_type": "t3.micro", "count": 1},
            {"type": "s3", "bucket_name": "terrabot-demo"},
        ],
    }
