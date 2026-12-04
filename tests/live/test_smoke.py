"""Smoke tests against the real APIs. Skipped unless run with `pytest -m live`.

Each test makes one or two small, cheap calls to check that the requests agentkit
builds are still accepted. A $0.50 budget cap bounds the whole run. Run before a release:

    pytest -m live
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest
from pydantic import BaseModel

from agentkit.llm import ImageInput, Message, ModelRouter
from agentkit.llm.types import sniff_media_type
from tests.live.conftest import require_key
from tests.live.profile import CAP_USD, ROLES, load_live_models

pytestmark = pytest.mark.live


def solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A solid-color PNG, built without any imaging library."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


RED = solid_png(64, 64, (220, 20, 20))


class Color(BaseModel):
    color: str


def make_router(settings, directory: Path) -> ModelRouter:
    """A router on the live profile, loaded with the packaged catalog like a real app's."""
    return ModelRouter(settings, load_live_models(directory), roles=ROLES, max_cost_usd=CAP_USD)


@pytest.mark.parametrize(
    ("role", "provider"), [("vision_openai", "openai"), ("vision_anthropic", "anthropic")]
)
def test_vision_reads_a_base64_image(live_settings, tmp_path, role: str, provider: str) -> None:
    require_key(live_settings, provider)
    router = make_router(live_settings, tmp_path)
    prompt = "What single color fills this image? Answer with one lowercase word."
    answer = router.for_role(role).structured(
        [Message.user(prompt, [ImageInput.from_bytes(RED)])], Color, max_tokens=2000
    )
    assert "red" in answer.color.lower()
    assert router.usage.input_images == 1
    assert router.usage.cost_usd > 0


def test_image_generate_and_edit_with_reference(live_settings, tmp_path) -> None:
    require_key(live_settings, "openai")
    router = make_router(live_settings, tmp_path)
    images = router.image_client()

    generated = images.generate("A plain blue square, flat color, no text.", quality="low")
    assert sniff_media_type(generated.data) == "image/png"

    edited = images.edit(
        "Draw a small white circle in the center of this image.", [RED], quality="low"
    )
    assert sniff_media_type(edited.data) == "image/png"
    assert router.usage.images.calls == 2
    assert router.usage.images.input_images == 1
    assert 0 < router.usage.cost_usd <= CAP_USD
