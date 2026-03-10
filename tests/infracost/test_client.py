"""Tests d'importabilité pour `app.infracost.client`."""

from __future__ import annotations


def test_module_importable() -> None:
    from app.infracost import client

    assert client.InfracostClient is not None
    assert client.PRODUCTS_QUERY is not None
