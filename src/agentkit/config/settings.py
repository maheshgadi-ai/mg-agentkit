"""Shared settings: credentials, model-routing overrides, transport, tracing, logging.

Apps subclass `Settings` to add their own fields; everything here stays available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "anthropic"]


class Settings(BaseSettings):
    """Runtime configuration read from environment variables and `.env`.

    Which model each role uses lives in the app's routing profile (a YAML file).
    The fields here only override it:

    - `MODELS_CONFIG_PATH` swaps in a different profile.
    - `MODEL__<ROLE>=provider:model-id` overrides one role (e.g. `MODEL__CRITIC`).
    - `LLM_PROVIDER` plus `OPENAI_MODEL` / `ANTHROPIC_MODEL` override the `default` entry.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Credentials
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # Model routing overrides (all optional)
    models_config_path: Path | None = None
    llm_provider: ProviderName | None = None
    openai_model: str | None = None
    anthropic_model: str | None = None
    model: dict[str, str] = Field(default_factory=dict)
    image_model: str | None = None  # IMAGE_MODEL picks the router's default image model

    # Transport behavior shared by all providers
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)

    # Observability
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # Logging
    log_level: str = "INFO"

    @property
    def tracing_enabled(self) -> bool:
        """Tracing is on only when both Langfuse keys are present and non-empty."""
        return bool(
            self.langfuse_public_key
            and self.langfuse_public_key.get_secret_value()
            and self.langfuse_secret_key
            and self.langfuse_secret_key.get_secret_value()
        )

    def api_key(self, provider: ProviderName) -> str | None:
        """Return the API key for `provider`, or None if it isn't set."""
        secret = self.openai_api_key if provider == "openai" else self.anthropic_api_key
        return (secret.get_secret_value() or None) if secret else None
