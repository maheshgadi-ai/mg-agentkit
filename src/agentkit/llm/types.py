"""Provider-neutral data types for LLM requests and responses."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any, Generic, Literal, NamedTuple, TypeVar

from pydantic import BaseModel, Field, model_validator

T = TypeVar("T", bound=BaseModel)

Role = Literal["system", "user", "assistant", "tool"]
ImageMediaType = Literal["image/png", "image/jpeg", "image/gif", "image/webp"]
ImageDetail = Literal["auto", "low", "high", "original"]

# Magic bytes of the formats both providers accept as image input.
_SIGNATURES: tuple[tuple[bytes, ImageMediaType], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def sniff_media_type(data: bytes) -> ImageMediaType:
    """Return the media type of PNG, JPEG, GIF, or WebP bytes.

    Raises:
        ValueError: If the bytes are none of those formats.
    """
    for signature, media_type in _SIGNATURES:
        if data.startswith(signature):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Unsupported image format; use PNG, JPEG, GIF, or WebP")


class ImageInput(BaseModel):
    """An image sent to a model, held as base64 so messages stay JSON-serializable.

    Build one with `from_path` or `from_bytes`, which check the format. `detail` is
    passed to OpenAI (`auto` when unset) and ignored by Anthropic.
    """

    media_type: ImageMediaType
    data: str = Field(min_length=1, repr=False)
    detail: ImageDetail | None = None

    @classmethod
    def from_bytes(cls, data: bytes, *, detail: ImageDetail | None = None) -> ImageInput:
        """Wrap raw image bytes, detecting the format from its signature.

        Raises:
            ValueError: If the bytes are empty or not PNG, JPEG, GIF, or WebP.
        """
        if not data:
            raise ValueError("Image data is empty")
        encoded = base64.b64encode(data).decode("ascii")
        return cls(media_type=sniff_media_type(data), data=encoded, detail=detail)

    @classmethod
    def from_path(cls, path: str | Path, *, detail: ImageDetail | None = None) -> ImageInput:
        """Read a local image file.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If it is not PNG, JPEG, GIF, or WebP.
        """
        return cls.from_bytes(Path(path).read_bytes(), detail=detail)

    def to_bytes(self) -> bytes:
        """Decode the image back to raw bytes.

        Raises:
            ValueError: If `data` is not valid base64.
        """
        try:
            return base64.b64decode(self.data, validate=True)
        except binascii.Error as exc:
            raise ValueError("Image data is not valid base64") from exc

    @property
    def data_url(self) -> str:
        """The image as a `data:` URL."""
        return f"data:{self.media_type};base64,{self.data}"

    @property
    def size_bytes(self) -> int:
        """Decoded size, computed from the base64 length."""
        return len(self.data) * 3 // 4 - self.data[-2:].count("=")

    def summary(self) -> dict[str, Any]:
        """A short description for traces and logs, without the image data."""
        return {"media_type": self.media_type, "bytes": self.size_bytes}


class ToolCall(BaseModel):
    """A function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ProviderState(BaseModel):
    """Opaque output items a provider needs replayed on the next turn.

    OpenAI's Responses API requires reasoning items that came with tool calls to be
    sent back alongside the tool outputs. Only the provider named here uses these
    items; any other provider ignores them and falls back to the neutral fields.
    """

    provider: str
    items: list[dict[str, Any]] = Field(default_factory=list)


class Message(BaseModel):
    """One chat message in a provider-neutral format.

    - `user` messages may carry `images` (sent as base64 to either provider).
    - `assistant` messages may carry `tool_calls` and `provider_state`.
    - `tool` messages answer a call and must set `tool_call_id`.
    """

    role: Role
    content: str = ""
    images: list[ImageInput] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    provider_state: ProviderState | None = None

    @model_validator(mode="after")
    def _images_only_from_user(self) -> Message:
        if self.images and self.role != "user":
            raise ValueError("Only user messages may carry images")
        return self

    @classmethod
    def system(cls, content: str) -> Message:
        """Build a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str, images: list[ImageInput] | None = None) -> Message:
        """Build a user message, optionally with images."""
        return cls(role="user", content=content, images=images or [])

    @classmethod
    def assistant(
        cls,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
        provider_state: ProviderState | None = None,
    ) -> Message:
        """Build an assistant message, optionally with tool calls."""
        return cls(
            role="assistant",
            content=content,
            tool_calls=tool_calls or [],
            provider_state=provider_state,
        )

    @classmethod
    def tool(cls, tool_call_id: str, content: str) -> Message:
        """Build a tool-result message."""
        return cls(role="tool", content=content, tool_call_id=tool_call_id)

    def state_for(self, provider: str) -> list[dict[str, Any]] | None:
        """Return replay items if they were produced by `provider`, else None."""
        if self.provider_state and self.provider_state.provider == provider:
            return self.provider_state.items
        return None

    def trace_dump(self) -> dict[str, Any]:
        """This message for a trace: image data replaced by its type and size."""
        dumped = self.model_dump(exclude_defaults=True, exclude={"images"})
        if self.images:
            dumped["images"] = [image.summary() for image in self.images]
        return dumped


class ToolSpec(BaseModel):
    """A tool the model may call, described by a JSON Schema for its arguments."""

    name: str
    description: str
    parameters: dict[str, Any]


class Usage(BaseModel):
    """Token counts for one call.

    `input_tokens` is the whole prompt (text and images), cached or not, for every
    provider; `cache_read_tokens` and `cache_write_tokens` are the parts served from or
    written to a prompt cache. `output_tokens` includes any reasoning tokens.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def uncached_input_tokens(self) -> int:
        """Prompt tokens billed at the full input price."""
        return max(0, self.input_tokens - self.cache_read_tokens - self.cache_write_tokens)

    @property
    def total_tokens(self) -> int:
        """Sum of input and output tokens."""
        return self.input_tokens + self.output_tokens


class ResponseFormat(BaseModel):
    """Ask the model to reply with JSON matching `schema` (native structured outputs)."""

    name: str
    json_schema: dict[str, Any]


class CompletionRequest(BaseModel):
    """Everything a provider needs for one call, with defaults already applied."""

    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: str | None = None
    response_format: ResponseFormat | None = None
    max_tokens: int
    temperature: float | None = None
    reasoning_effort: str | None = None


class LLMResponse(BaseModel):
    """Normalized result of a completion call."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str
    stop_reason: str | None = None
    provider_state: ProviderState | None = None

    def to_message(self) -> Message:
        """Turn this response into the assistant message to append to the history."""
        return Message.assistant(self.content, self.tool_calls, self.provider_state)


class StructuredResult(NamedTuple, Generic[T]):
    """A validated structured output, with the usage and cost of the call that made it.

    `cost_usd` is 0.0 when the model has no configured price.
    """

    output: T
    usage: Usage
    cost_usd: float
    model: str


class LLMError(RuntimeError):
    """Raised when a provider call fails."""


class StructuredOutputError(LLMError):
    """Raised when the model's structured output is missing or fails validation."""
