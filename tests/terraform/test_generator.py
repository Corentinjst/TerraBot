"""Tests d'importabilité pour `app.terraform.generator`."""

from __future__ import annotations


def test_module_importable() -> None:
    from app.terraform import generator

    assert generator.TerraformGenerator is not None
