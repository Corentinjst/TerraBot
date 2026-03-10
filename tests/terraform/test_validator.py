"""Tests d'importabilité pour `app.terraform.validator`."""

from __future__ import annotations


def test_module_importable() -> None:
    from app.terraform import validator

    assert validator.TerraformValidator is not None
