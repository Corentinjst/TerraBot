"""Génération de fichiers Terraform à partir d'une architecture structurée.

Stratégie prévue (étape 5) :
    1. Sélectionner un template Jinja2 par provider (`templates/aws/`, …).
    2. Hydrater le template avec les paramètres extraits du dialogue.
    3. Compléter les parties non-templatées via le LLM (ex: modules custom).
    4. S'assurer que chaque fichier produit contient bien le bloc
       `terraform { required_providers {} }` (règle CLAUDE.md §Terraform).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class TerraformGenerator:
    """Génère un fichier Terraform (.tf) à partir d'une architecture validée.

    Attributes:
        templates_dir: Racine des templates Jinja2, organisée par provider.
    """

    def __init__(self, templates_dir: Path) -> None:
        """Initialise le générateur.

        Args:
            templates_dir: Chemin vers le dossier racine des templates
                (ex: `app/terraform/templates/`). Doit contenir un
                sous-dossier par provider supporté.
        """
        # TODO: instancier jinja2.Environment avec FileSystemLoader(templates_dir).
        raise NotImplementedError("TerraformGenerator.__init__ sera implémenté à l'étape 5.")

    def generate(self, architecture: dict[str, Any], provider: str) -> str:
        """Produit le contenu d'un fichier Terraform pour une architecture donnée.

        Args:
            architecture: Dictionnaire décrivant les ressources à provisionner.
                Schéma attendu (évolutif) : `{"services": [...], "region": str, ...}`.
            provider: Provider cloud cible ("aws", "gcp" ou "azure").

        Returns:
            str: Contenu complet du fichier Terraform, incluant obligatoirement
            le bloc `terraform { required_providers {} }`.

        Raises:
            ValueError: Si le provider n'est pas supporté ou si l'architecture
                ne contient pas les champs minimums requis.
        """
        # TODO: rendre le template + injecter le bloc required_providers + retour string.
        raise NotImplementedError("TerraformGenerator.generate sera implémenté à l'étape 5.")
