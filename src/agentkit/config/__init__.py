"""Settings, the model catalogs, deprecation guard, and routing-profile loading."""

from agentkit.config.deprecations import (
    deprecated_references,
    load_deprecations,
    referenced_models,
)
from agentkit.config.images import (
    IMAGE_CONFIG_PATH,
    ImageModelConfig,
    ImagePricing,
    load_image_config,
)
from agentkit.config.models import (
    CATALOG_PATH,
    DEPRECATIONS_PATH,
    ConfigurationError,
    Deprecation,
    ModelCapabilities,
    ModelParams,
    ModelsConfig,
    ModelSpec,
    Pricing,
    check_roles,
    load_models_config,
)
from agentkit.config.settings import ProviderName, Settings

__all__ = [
    "CATALOG_PATH",
    "DEPRECATIONS_PATH",
    "IMAGE_CONFIG_PATH",
    "ConfigurationError",
    "Deprecation",
    "ImageModelConfig",
    "ImagePricing",
    "ModelCapabilities",
    "ModelParams",
    "ModelSpec",
    "ModelsConfig",
    "Pricing",
    "ProviderName",
    "Settings",
    "check_roles",
    "deprecated_references",
    "load_deprecations",
    "load_image_config",
    "load_models_config",
    "referenced_models",
]
