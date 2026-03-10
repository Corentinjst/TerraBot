"""Tests d'importabilité pour `app.infracost.mock`."""

from __future__ import annotations


def test_module_importable() -> None:
    from app.infracost import mock

    assert mock.MockInfracostClient is not None


def test_mock_instantiable() -> None:
    from app.infracost.mock import MockInfracostClient

    client = MockInfracostClient()
    assert client is not None
