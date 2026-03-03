"""Configuration centralisée de TerraBot.

Charge les variables d'environnement via `pydantic-settings`, les valide
au démarrage, et expose une instance mise en cache via `get_settings()`.

Conventions:
    - Toutes les clés secrètes utilisent `SecretStr` pour éviter l'exposition dans les logs.
    - Une erreur de validation au démarrage est préférable à un bug silencieux à l'exécution.
    - Un seul point d'entrée (`get_settings()`) pour tout le reste de l'application.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Configuration applicative typée et validée.

    Toutes les valeurs sont chargées depuis les variables d'environnement
    (ou un fichier `.env` à la racine). Les champs sans valeur par défaut
    sont obligatoires et font échouer le démarrage s'ils sont absents.

    Attributes:
        anthropic_api_key: Clé API Claude (https://console.anthropic.com/).
        claude_model: Identifiant du modèle Claude utilisé pour la conversation.
        claude_max_tokens: Budget maximum de tokens par réponse du modèle.
        claude_temperature: Température d'échantillonnage (0.0 = déterministe).
        infracost_api_key: Clé API Infracost. Obligatoire sauf si `use_mock_infracost` est True.
        infracost_api_url: Endpoint GraphQL Infracost.
        use_mock_infracost: Active les données mockées pour le dev et la démo hors quota.
        conversation_memory_limit: Nombre maximum d'échanges gardés dans la mémoire du chatbot.
        http_timeout_seconds: Timeout par défaut des appels HTTP/GraphQL.
        max_terraform_validation_retries: Nombre maximum de tentatives de `terraform validate`.
        terraform_binary_path: Chemin (ou nom) du binaire `terraform` sur le PATH.
        log_level: Niveau de logging Python (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        app_env: Environnement d'exécution (dev, staging, prod).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Claude / LLM ---
    anthropic_api_key: SecretStr
    claude_model: str = "claude-sonnet-4-20250514"
    claude_max_tokens: int = 4096
    claude_temperature: float = 0.2

    # --- Infracost ---
    infracost_api_key: SecretStr | None = None
    infracost_api_url: str = "https://pricing.api.infracost.io/graphql"
    infracost_timeout_seconds: int = 10
    infracost_cache_ttl_seconds: int = 3600
    use_mock_infracost: bool = True

    # --- Agent / conversation ---
    conversation_memory_limit: int = 10

    # --- Réseau ---
    http_timeout_seconds: int = 30

    # --- Terraform ---
    max_terraform_validation_retries: int = 3
    terraform_binary_path: str = "terraform"

    # --- Observabilité / environnement ---
    log_level: str = "INFO"
    app_env: Literal["dev", "staging", "prod"] = "dev"

    @model_validator(mode="after")
    def _require_infracost_key_when_not_mocked(self) -> Settings:
        """Vérifie qu'une clé Infracost est fournie si le mock est désactivé.

        Raises:
            ValueError: Si `use_mock_infracost` est False et `infracost_api_key` est absente.
                Le message est actionnable (indique la variable d'env à définir).
        """
        if not self.use_mock_infracost and self.infracost_api_key is None:
            raise ValueError(
                "INFRACOST_API_KEY est requis quand USE_MOCK_INFRACOST=false. "
                "Définis-le dans ton .env ou active le mock avec USE_MOCK_INFRACOST=true."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne l'instance unique de `Settings`, chargée une seule fois.

    Le cache `lru_cache` garantit que le fichier `.env` et les variables
    d'environnement ne sont lus qu'une seule fois par processus. Pour forcer
    un rechargement (ex: dans les tests), appeler `get_settings.cache_clear()`.

    Returns:
        Settings: L'instance unique de configuration, validée.

    Raises:
        pydantic.ValidationError: Si une variable obligatoire est manquante
            ou invalide. L'erreur est explicite sur le champ fautif.
    """
    settings = Settings()  # type: ignore[call-arg]
    logger.debug("Settings loaded (env=%s, mock_infracost=%s)", settings.app_env, settings.use_mock_infracost)
    return settings


def configure_logging(level: str | None = None) -> None:
    """Configure le logger racine Python de manière idempotente.

    Args:
        level: Niveau de log explicite (ex: "DEBUG"). Si None, utilise
            `settings.log_level` chargé depuis l'environnement.
    """
    effective_level = level or get_settings().log_level
    logging.basicConfig(
        level=effective_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
