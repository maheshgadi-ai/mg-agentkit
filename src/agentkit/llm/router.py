"""Route each role to its configured provider and model.

Agents call `router.for_role("critic")` and never choose a model themselves. One
router serves a whole run, so providers can be mixed and usage is shared.

Roles belong to the app. Pass them as `roles=` and the router rejects any other
role name, in code, in the profile, or in a `MODEL__<ROLE>` override.

With `max_cost_usd`, every chat and image call made through the router is held
against one `BudgetCap`, and a call that could pass it is refused before it is sent.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from agentkit.config.images import IMAGE_CONFIG_PATH, load_image_config
from agentkit.config.models import (
    DEFAULT_ROLE,
    ConfigurationError,
    ModelsConfig,
    ModelSpec,
    check_roles,
    load_models_config,
    normalize_roles,
)
from agentkit.config.settings import ProviderName, Settings
from agentkit.llm.anthropic_provider import AnthropicProvider
from agentkit.llm.base import LLMProvider
from agentkit.llm.budget import BudgetCap
from agentkit.llm.images import ImageClient
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.llm.pricing import RunUsage
from agentkit.observability.tracing import Tracer

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ProviderName], Any]

_PROVIDER_CLASSES: dict[ProviderName, type[LLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
}


class ModelRouter:
    """Hand out role-bound `LLMProvider` instances that share tracing and usage."""

    def __init__(
        self,
        settings: Settings,
        models: ModelsConfig,
        *,
        roles: Collection[str] | None = None,
        tracer: Tracer | None = None,
        usage: RunUsage | None = None,
        client_factory: ClientFactory | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        """Create a router.

        Args:
            settings: Credentials, transport options, and env overrides.
            models: The loaded routing profile.
            roles: The app's roles. When given, any other role name is rejected.
                When None, unknown roles silently fall back to `default`.
            tracer: Shared tracer for every provider.
            usage: Shared usage totals for every provider.
            client_factory: Builds an SDK client per provider (fakes in tests).
            max_cost_usd: Hard cap on the run's spending; None means no cap.

        Raises:
            ConfigurationError: If the profile or a `MODEL__<ROLE>` override names
                an undeclared role.
        """
        self.roles = normalize_roles(roles) if roles is not None else None
        if roles is not None:
            check_roles(models.roles, roles, source="routing profile")
            check_roles(settings.model, roles, source="MODEL__<ROLE> overrides")
        self.settings = settings
        self.models = models
        self.tracer = tracer or Tracer()
        self.usage = usage or RunUsage()
        self.budget = None if max_cost_usd is None else BudgetCap(max_cost_usd, self.usage)
        self._client_factory = client_factory or self._sdk_client
        self._clients: dict[ProviderName, Any] = {}
        self._providers: dict[str, LLMProvider] = {}
        self._lock = threading.Lock()  # agents may run concurrently in worker threads

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        default_profile: Path,
        roles: Collection[str],
        tracer: Tracer | None = None,
        max_cost_usd: float | None = None,
    ) -> ModelRouter:
        """Build a router from the app's default profile, or `MODELS_CONFIG_PATH` if set.

        Args:
            settings: Credentials, transport options, and env overrides.
            default_profile: The app's routing profile, used unless
                `MODELS_CONFIG_PATH` is set.
            roles: The roles the app declares (required). Undeclared roles are
                rejected in the profile, in `MODEL__<ROLE>` overrides, and in
                `for_role()`.
            tracer: Shared tracer for every provider.
            max_cost_usd: Hard cap on the run's spending; None means no cap.

        Raises:
            ConfigurationError: If the profile is invalid or names an undeclared role.
        """
        path = settings.models_config_path or default_profile
        models = load_models_config(path, roles=roles)
        return cls(settings, models, roles=roles, tracer=tracer, max_cost_usd=max_cost_usd)

    def resolve(self, role: str) -> ModelSpec:
        """Return the model spec a role will use, after overrides.

        Raises:
            ConfigurationError: If roles were declared and `role` isn't one of them.
        """
        role = role.lower()
        if self.roles is not None and role not in self.roles:
            declared = sorted(self.roles - {DEFAULT_ROLE})
            raise ConfigurationError(f"Unknown role {role!r}; declared roles: {declared}")
        return self.models.resolve(role, self.settings)

    def for_role(self, role: str) -> LLMProvider:
        """Return the provider for `role`, creating it on first use.

        Raises:
            ConfigurationError: If the role's provider has no API key configured.
        """
        role = role.lower()
        with self._lock:
            if role not in self._providers:
                spec = self.resolve(role)
                self._providers[role] = _PROVIDER_CLASSES[spec.provider](
                    spec,
                    client=self._client(spec.provider),
                    role=role,
                    tracer=self.tracer,
                    usage=self.usage,
                    pricing=self.models.price_for(spec.model),
                    budget=self.budget,
                )
                logger.info(
                    "model routed",
                    extra={
                        "role": role,
                        "model": spec.label,
                        "validated": self.models.capabilities_for(spec.model) is not None,
                    },
                )
            return self._providers[role]

    def image_client(
        self, model: str | None = None, *, config_path: Path = IMAGE_CONFIG_PATH
    ) -> ImageClient:
        """Return an image client sharing this router's budget, usage, and tracing.

        Args:
            model: Image model ID; else `IMAGE_MODEL`, else the file's default model.
            config_path: The image model file; the packaged one unless the app has its own.

        Raises:
            ConfigurationError: If the model is unknown or deprecated, or the OpenAI
                API key is missing.
        """
        config = load_image_config(model or self.settings.image_model, path=config_path)
        with self._lock:
            client = self._client("openai")
        return ImageClient(config, client, budget=self.budget, tracer=self.tracer, usage=self.usage)

    def _client(self, provider: ProviderName) -> Any:
        if provider not in self._clients:
            self._clients[provider] = self._client_factory(provider)
        return self._clients[provider]

    def _sdk_client(self, provider: ProviderName) -> Any:
        key = self.settings.api_key(provider)
        if not key:
            env_name = f"{provider.upper()}_API_KEY"
            raise ConfigurationError(f"{env_name} is not set; add it to your environment or .env")
        timeout, retries = self.settings.llm_timeout_seconds, self.settings.llm_max_retries
        if provider == "openai":
            import openai

            return openai.OpenAI(api_key=key, timeout=timeout, max_retries=retries)
        import anthropic

        return anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=retries)
