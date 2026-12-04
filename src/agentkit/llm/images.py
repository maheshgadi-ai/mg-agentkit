"""Image generation and editing through the OpenAI Images API.

`ImageClient.generate` makes an image from a prompt; `ImageClient.edit` makes one from a
prompt and one or more reference images. Each call is traced, recorded in the run's
`RunUsage.images` totals, and held against the budget cap if there is one.
"""

from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from agentkit.config.images import ImageModelConfig
from agentkit.llm.budget import BudgetCap, BudgetExceeded
from agentkit.llm.pricing import RunUsage
from agentkit.llm.types import ImageInput, LLMError, Usage
from agentkit.observability.tracing import Tracer

logger = logging.getLogger(__name__)

ImageSource = ImageInput | bytes | str | Path
EDITABLE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})


class GeneratedImage(NamedTuple):
    """One generated image, the model that made it, and what it cost."""

    data: bytes
    model: str
    cost_usd: float
    usage: Usage


class ImageClient:
    """Generates or edits one image per call, inside the run's budget."""

    def __init__(
        self,
        config: ImageModelConfig,
        client: Any,
        *,
        budget: BudgetCap | None = None,
        tracer: Tracer | None = None,
        usage: RunUsage | None = None,
    ) -> None:
        self.config = config
        self._client = client
        self.budget = budget
        self.tracer = tracer or Tracer()
        self.usage = usage or RunUsage()

    @property
    def model(self) -> str:
        """The image model ID this client calls."""
        return self.config.model

    def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        quality: str | None = None,
        trace_name: str = "image.generate",
        **options: Any,
    ) -> GeneratedImage:
        """Generate an image from a prompt.

        Args:
            prompt: What to draw.
            size: e.g. "1536x1024"; the model's configured size when None.
            quality: e.g. "low" or "high"; the configured quality when None.
            trace_name: Name of the generation in the trace.
            **options: Passed to `images.generate` (e.g. `background`).

        Raises:
            BudgetExceeded: If the image could pass the budget cap.
            LLMError: If the provider fails or returns no usable image.
        """
        return self._run("generate", prompt, [], None, size, quality, trace_name, options)

    def edit(
        self,
        prompt: str,
        images: Sequence[ImageSource],
        *,
        mask: ImageSource | None = None,
        size: str | None = None,
        quality: str | None = None,
        trace_name: str = "image.edit",
        **options: Any,
    ) -> GeneratedImage:
        """Make an image from a prompt and reference images.

        Args:
            prompt: What to make from the references.
            images: Reference images: `ImageInput`, raw bytes, or a local file path.
                PNG, JPEG, or WebP.
            mask: Optional PNG with an alpha channel, applied to the first image.
            size: e.g. "1536x1024"; the model's configured size when None.
            quality: e.g. "low" or "high"; the configured quality when None.
            trace_name: Name of the generation in the trace.
            **options: Passed to `images.edit` (e.g. `background`).

        Raises:
            ValueError: If no image is given or one is not PNG, JPEG, or WebP.
            BudgetExceeded: If the image could pass the budget cap.
            LLMError: If the provider fails or returns no usable image.
        """
        if not images:
            raise ValueError("edit() needs at least one reference image")
        refs = [_as_input(image) for image in images]
        mask_input = _as_input(mask) if mask is not None else None
        return self._run("edit", prompt, refs, mask_input, size, quality, trace_name, options)

    def _run(
        self,
        method: str,
        prompt: str,
        refs: list[ImageInput],
        mask: ImageInput | None,
        size: str | None,
        quality: str | None,
        trace_name: str,
        options: dict[str, Any],
    ) -> GeneratedImage:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "size": size or self.config.size,
            "quality": quality or self.config.quality,
            "output_format": self.config.output_format,
            "n": 1,
            **options,
        }
        if refs:
            body["image"] = [_file(image, f"image_{i}") for i, image in enumerate(refs)]
        if mask is not None:
            body["mask"] = _file(mask, "mask")
        reserve = self.config.reserve_for(len(refs))
        if self.budget is not None:
            self.budget.reserve(reserve)
        try:
            with self.tracer.observe(
                trace_name,
                as_type="generation",
                model=self.model,
                input={"prompt": prompt, "images": [image.summary() for image in refs]},
                metadata={"provider": "openai", "model": self.model, "input_images": len(refs)},
            ) as obs:
                response = self._call(method, body)
                usage, cost = self._usage_and_cost(getattr(response, "usage", None), len(refs))
                self.usage.record_image(usage, cost, input_images=len(refs))
                obs.update(
                    model_parameters={k: body[k] for k in ("size", "quality", "output_format")},
                    usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
                    cost_details={"total": cost},
                )
                data = _decode(response)  # billed even when unusable, so recorded first
        finally:
            if self.budget is not None:
                self.budget.release(reserve)
        logger.info(
            "image call complete",
            extra={"model": self.model, "method": method, "input_images": len(refs)},
        )
        return GeneratedImage(data, self.model, cost, usage)

    def _call(self, method: str, body: dict[str, Any]) -> Any:
        try:
            return getattr(self._client.images, method)(**body)
        except (BudgetExceeded, LLMError):
            raise
        except Exception as exc:  # the SDK raises many types; report them all the same way
            raise LLMError(f"Image {method} failed: {type(exc).__name__}: {exc}") from exc

    def _usage_and_cost(self, raw: Any, input_images: int) -> tuple[Usage, float]:
        """The usage and billed cost. Without usage or prices, the full reserve is charged."""
        if raw is None:
            return Usage(), self.config.reserve_for(input_images)
        details = getattr(raw, "input_tokens_details", None)
        image_in = getattr(details, "image_tokens", 0) or 0
        text_in = getattr(details, "text_tokens", None)
        input_tokens = raw.input_tokens or 0
        text_in = input_tokens - image_in if text_in is None else text_in
        usage = Usage(input_tokens=input_tokens, output_tokens=raw.output_tokens or 0)
        prices = self.config.pricing
        if prices is None:
            return usage, self.config.reserve_for(input_images)
        total = (
            text_in * prices.text_input_per_mtok
            + image_in * prices.image_input_per_mtok
            + usage.output_tokens * prices.image_output_per_mtok
        )
        return usage, total / 1_000_000


def _as_input(image: ImageSource) -> ImageInput:
    if isinstance(image, ImageInput):
        result = image
    elif isinstance(image, bytes):
        result = ImageInput.from_bytes(image)
    else:
        result = ImageInput.from_path(image)
    if result.media_type not in EDITABLE_TYPES:
        raise ValueError(f"Image edits accept PNG, JPEG, or WebP, not {result.media_type}")
    return result


def _file(image: ImageInput, stem: str) -> tuple[str, bytes, str]:
    extension = image.media_type.removeprefix("image/")
    return (f"{stem}.{extension}", image.to_bytes(), image.media_type)


def _decode(response: Any) -> bytes:
    images = getattr(response, "data", None) or []
    encoded = getattr(images[0], "b64_json", None) if images else None
    if not encoded:
        raise LLMError("Image call returned no image data.")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise LLMError("Image call returned unreadable image data.") from exc
