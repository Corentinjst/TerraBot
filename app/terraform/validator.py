"""Validation programmatique de fichiers Terraform via `terraform validate`.

Règle projet (CLAUDE.md §Terraform) : toute génération doit passer par
`terraform validate` avant d'être proposée à l'utilisateur. En cas d'échec,
relancer la génération jusqu'à `max_retries` fois.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class TerraformValidator:
    """Wrapper subprocess autour de `terraform validate`.

    Attributes:
        binary_path: Chemin (ou nom) du binaire `terraform` sur le PATH.
        max_retries: Nombre maximum de tentatives avant d'abandonner.
    """

    def __init__(self, binary_path: str, max_retries: int) -> None:
        """Initialise le validateur.

        Args:
            binary_path: Chemin du binaire `terraform`. Si seulement le nom
                est fourni, il doit être résolvable via le PATH.
            max_retries: Nombre maximum d'itérations de la boucle
                génération → validation → correction.
        """
        # TODO: vérifier que le binaire est disponible (shutil.which) en __init__.
        raise NotImplementedError("TerraformValidator.__init__ sera implémenté à l'étape 5.")

    def validate(self, tf_content: str) -> tuple[bool, str]:
        """Valide un contenu Terraform via un subprocess isolé.

        Écrit `tf_content` dans un fichier temporaire, lance `terraform init`
        puis `terraform validate` dans le dossier temporaire, et retourne
        le résultat.

        Args:
            tf_content: Contenu texte du fichier `.tf` à valider.

        Returns:
            tuple[bool, str]: `(is_valid, output_or_error)`.
                - `is_valid` : True si `terraform validate` a réussi.
                - `output_or_error` : stdout en cas de succès, stderr sinon.

        Raises:
            FileNotFoundError: Si le binaire `terraform` est introuvable.
            subprocess.TimeoutExpired: Si la validation dépasse un délai raisonnable.
        """
        # TODO: subprocess.run dans un tempfile.TemporaryDirectory.
        raise NotImplementedError("TerraformValidator.validate sera implémenté à l'étape 5.")
