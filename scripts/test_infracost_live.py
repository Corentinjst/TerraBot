#!/usr/bin/env python3
"""Script de validation manuelle de l'intégration Infracost.

Lance des requêtes de pricing sur les 6 services supportés et affiche
les résultats dans un tableau formaté. Utile pour vérifier rapidement
que l'API répond correctement ou que le mock fonctionne.

Usage :
    # Avec l'API réelle (nécessite INFRACOST_API_KEY dans .env) :
    python scripts/test_infracost_live.py

    # Avec le mock :
    python scripts/test_infracost_live.py --mock
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

# Ajouter la racine du projet au PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from app.infracost.models import InfracostAPIError, InfracostQuery


# ---------------------------------------------------------------------------
# Requêtes de test pour les 6 services supportés
# ---------------------------------------------------------------------------

TEST_QUERIES = [
    InfracostQuery(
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
        description="AWS EC2 t3.medium",
    ),
    InfracostQuery(
        provider="aws",
        service="AmazonRDS",
        region="us-east-1",
        product_family="Database Instance",
        attribute_filters={
            "instanceType": "db.t3.medium",
            "databaseEngine": "MySQL",
        },
        description="AWS RDS db.t3.medium MySQL",
    ),
    InfracostQuery(
        provider="aws",
        service="AmazonS3",
        region="us-east-1",
        product_family="Storage",
        attribute_filters={
            "storageClass": "General Purpose",
        },
        description="AWS S3 Standard",
    ),
    InfracostQuery(
        provider="gcp",
        service="Cloud SQL",
        region="us-central1",
        attribute_filters={
            "resourceGroup": "SQLGen2Instances",
            "description": "DB custom CORE",
        },
        description="GCP Cloud SQL",
    ),
    InfracostQuery(
        provider="gcp",
        service="Cloud Storage",
        region="us-central1",
        attribute_filters={
            "resourceGroup": "GCSStandard",
            "description": "Standard Storage US",
        },
        description="GCP Cloud Storage",
    ),
    InfracostQuery(
        provider="azure",
        service="Storage",
        region="eastus",
        product_family="Storage",
        attribute_filters={
            "productName": "Blob Storage",
            "skuName": "Hot LRS",
            "meterName": "Hot LRS Data Stored",
        },
        description="Azure Blob Storage",
    ),
]


def _print_table(rows: list[tuple[str, str, str, str]]) -> None:
    """Affiche un tableau formaté dans le terminal."""
    headers = ("Service", "Région", "Coût/mois (USD)", "Statut")
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)


async def main(use_mock: bool) -> None:
    """Exécute les requêtes de test et affiche les résultats."""
    if use_mock:
        from app.infracost.mock import MockInfracostClient

        client = MockInfracostClient()
        print("Mode : MOCK (pas d'appel réseau)\n")
    else:
        from pydantic import SecretStr

        from app.infracost.client import InfracostClient

        api_key = __import__("os").environ.get("INFRACOST_API_KEY")
        if not api_key:
            print("ERREUR : INFRACOST_API_KEY non définie dans l'environnement.")
            print("Utilise --mock pour tester avec des données simulées.")
            sys.exit(1)

        client = InfracostClient(
            api_key=SecretStr(api_key),
            api_url="https://pricing.api.infracost.io/graphql",
            timeout=15,
        )
        print("Mode : API RÉELLE\n")

    # --- Health check ---
    print("Health check...", end=" ")
    healthy = await client.health_check()
    print("OK" if healthy else "ÉCHEC")
    print()

    # --- Requêtes individuelles ---
    rows: list[tuple[str, str, str, str]] = []
    start_total = time.monotonic()

    for query in TEST_QUERIES:
        try:
            start = time.monotonic()
            pricing = await client.get_service_pricing(query)
            duration = (time.monotonic() - start) * 1000
            rows.append((
                pricing.service_name,
                pricing.region,
                f"${pricing.monthly_cost:.4f}",
                f"OK ({duration:.0f}ms)",
            ))
        except InfracostAPIError as exc:
            rows.append((
                query.description,
                query.region,
                "—",
                f"ERREUR: {exc.message[:50]}",
            ))

    total_duration = (time.monotonic() - start_total) * 1000
    _print_table(rows)
    print(f"\nDurée totale : {total_duration:.0f}ms")

    # --- Comparaison ---
    print("\n--- Comparaison EC2 vs RDS ---")
    try:
        comparison = await client.compare_options(TEST_QUERIES[:2])
        cheapest = comparison.cheapest
        print(f"Option la moins chère : {cheapest.service_name} à ${cheapest.monthly_cost:.2f}/mo")
    except InfracostAPIError as exc:
        print(f"Erreur comparaison : {exc.message}")

    # --- Cheapest region ---
    print("\n--- Région la moins chère pour EC2 t3.medium ---")
    try:
        cheapest_region = await client.get_cheapest_region(
            TEST_QUERIES[0],
            ["us-east-1", "us-west-2", "eu-west-1"],
        )
        print(f"Région : {cheapest_region.region} à ${cheapest_region.monthly_cost:.2f}/mo")
    except InfracostAPIError as exc:
        print(f"Erreur : {exc.message}")

    await client.close()
    print("\nTerminé.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test live de l'intégration Infracost")
    parser.add_argument("--mock", action="store_true", help="Utiliser le mock au lieu de l'API réelle")
    parser.add_argument("--verbose", "-v", action="store_true", help="Activer les logs DEBUG")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    asyncio.run(main(use_mock=args.mock))
