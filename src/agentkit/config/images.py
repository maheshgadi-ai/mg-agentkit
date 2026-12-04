"""Image generation model settings: which model, request defaults, prices, and reserves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentkit.config.models import CONFIG_DIR, DEPRECATIONS_PATH, ConfigurationError

IMAGE_CONFIG_PATH = CONFIG_DIR / "image_models.yaml"


class ImagePricing(BaseModel):
    """Prices in USD per one million tokens."""

    model_config = ConfigDict(extra="forbid")

    text_input_per_mtok: float = Field(ge=0)
    image_input_per_mtok: float = Field(ge=0)
    image_output_per_mtok: float = Field(gt=0)


class ImageModelConfig(BaseModel):
    """One image model with its request defaults, prices, and budget reserves.

    `pricing` is None when no price is published; each call is then charged its full
    reserve.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    size: str = Field(pattern=r"^(auto|\d+x\d+)$")
    quality: str = Field(min_length=1)
    output_format: str = Field(min_length=1)
    reserve_usd_per_image: float = Field(gt=0)
    reserve_usd_per_input_image: float = Field(ge=0)
    pricing: ImagePricing | None = None

    def reserve_for(self, input_images: int = 0) -> float:
        """The budget hold for one call with `input_images` reference images."""
        return self.reserve_usd_per_image + input_images * self.reserve_usd_per_input_image


def load_image_config(
    model: str | None = None, *, path: Path = IMAGE_CONFIG_PATH
) -> ImageModelConfig:
    """Return the settings for `model` (the file's `default_model` when None).

    Args:
        model: An image model ID listed in the file.
        path: The image model file; the packaged one unless an app ships its own.

    Raises:
        ConfigurationError: If the file is invalid, the model isn't listed, or the
            model is deprecated.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        model = model or data["default_model"]
        models: dict[str, Any] = data.get("models") or {}
        if model not in models:
            raise ConfigurationError(
                f"Image model {model!r} is not in {path.name}; listed: {sorted(models)}"
            )
        pricing = (data.get("pricing") or {}).get(model)
        config = ImageModelConfig(
            **{**(data.get("defaults") or {}), **(models[model] or {})},
            model=model,
            pricing=pricing,
        )
    except FileNotFoundError as exc:
        raise ConfigurationError(f"Image config not found: {exc.filename}") from exc
    except (KeyError, TypeError, AttributeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid image config {path}: {exc}") from exc
    deprecated = yaml.safe_load(DEPRECATIONS_PATH.read_text(encoding="utf-8"))["deprecated"]
    gone = deprecated.get(config.model)
    if gone:
        hint = f"; use {gone['replacement']}" if gone.get("replacement") else ""
        raise ConfigurationError(
            f"{config.model} is deprecated (shutdown {gone['shutdown']}){hint}"
        )
    return config
