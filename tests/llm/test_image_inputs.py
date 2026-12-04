"""Image inputs on messages: building them, and how each provider sends them."""

import base64

import pytest
from pydantic import ValidationError

from agentkit.config import ModelSpec, Pricing
from agentkit.llm import ImageInput, LLMError, Message, RunUsage
from agentkit.llm.anthropic_provider import AnthropicProvider, to_anthropic_messages
from agentkit.llm.openai_provider import OpenAIProvider, to_openai_input
from agentkit.observability import Tracer
from agentkit.testing import (
    TINY_PNG,
    FakeLangfuse,
    anthropic_response,
    fake_anthropic_client,
    fake_openai_client,
    openai_response,
)

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
GIF = b"GIF89a" + b"\x00" * 16
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 8


@pytest.mark.parametrize(
    ("data", "media_type"),
    [(TINY_PNG, "image/png"), (JPEG, "image/jpeg"), (GIF, "image/gif"), (WEBP, "image/webp")],
)
def test_from_bytes_detects_format(data: bytes, media_type: str) -> None:
    image = ImageInput.from_bytes(data)
    assert image.media_type == media_type
    assert image.to_bytes() == data
    assert image.size_bytes == len(data)


def test_from_path_reads_a_local_file(tmp_path) -> None:
    path = tmp_path / "ref.png"
    path.write_bytes(TINY_PNG)
    image = ImageInput.from_path(path, detail="high")
    assert (image.media_type, image.detail) == ("image/png", "high")
    assert image.data == base64.b64encode(TINY_PNG).decode()
    assert image.data_url.startswith("data:image/png;base64,iVBOR")


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 not an image", b"BM\x00\x00"])
def test_unsupported_bytes_are_rejected(data: bytes) -> None:
    with pytest.raises(ValueError, match=r"empty|Unsupported"):
        ImageInput.from_bytes(data)


def test_only_user_messages_carry_images() -> None:
    image = ImageInput.from_bytes(TINY_PNG)
    assert Message.user("look", [image]).images == [image]
    with pytest.raises(ValidationError, match="Only user messages"):
        Message(role="assistant", content="x", images=[image])


def test_trace_dump_never_contains_image_data() -> None:
    msg = Message.user("look", [ImageInput.from_bytes(TINY_PNG)])
    dumped = msg.trace_dump()
    assert dumped == {
        "role": "user",
        "content": "look",
        "images": [{"media_type": "image/png", "bytes": len(TINY_PNG)}],
    }
    assert Message.user("plain").trace_dump() == {"role": "user", "content": "plain"}


# --- OpenAI -------------------------------------------------------------------


def test_openai_sends_images_as_input_image_data_urls() -> None:
    png = ImageInput.from_bytes(TINY_PNG)
    jpeg = ImageInput.from_bytes(JPEG, detail="low")
    _, items = to_openai_input([Message.user("compare these", [png, jpeg])])

    (item,) = items
    assert item["role"] == "user"
    assert item["content"] == [
        {"type": "input_text", "text": "compare these"},
        {"type": "input_image", "image_url": png.data_url, "detail": "auto"},
        {"type": "input_image", "image_url": jpeg.data_url, "detail": "low"},
    ]


def test_openai_text_only_user_message_is_unchanged() -> None:
    _, items = to_openai_input([Message.user("hi")])
    assert items == [{"role": "user", "content": "hi"}]


def test_openai_image_call_records_usage_cost_and_image_count() -> None:
    usage, langfuse = RunUsage(), FakeLangfuse()
    client = fake_openai_client(openai_response("a red dot", input_tokens=900, output_tokens=10))
    provider = OpenAIProvider(
        ModelSpec(provider="openai", model="test-model"),
        client=client,
        role="vision",
        usage=usage,
        tracer=Tracer(langfuse),
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0),
    )
    provider.complete([Message.user("describe", [ImageInput.from_bytes(TINY_PNG)])])

    sent = client.responses.create.calls[0]["input"][0]["content"]
    assert sent[1]["type"] == "input_image"
    assert usage.input_images == usage.by_role["vision"].input_images == 1
    assert usage.cost_usd == pytest.approx((900 * 1 + 10 * 2) / 1e6)
    (gen,) = langfuse.observations
    assert gen.start_kwargs["metadata"]["input_images"] == 1
    assert "images" in gen.start_kwargs["input"][0]
    assert base64.b64encode(TINY_PNG).decode() not in str(gen.start_kwargs["input"])


# --- Anthropic ----------------------------------------------------------------


def test_anthropic_sends_base64_image_blocks_before_text() -> None:
    png = ImageInput.from_bytes(TINY_PNG)
    _, out = to_anthropic_messages([Message.system("s"), Message.user("what is this?", [png])])

    (turn,) = out
    assert turn["role"] == "user"
    assert turn["content"] == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": png.data},
        },
        {"type": "text", "text": "what is this?"},
    ]


def test_anthropic_rejects_an_oversized_image_before_sending() -> None:
    huge = ImageInput(media_type="image/png", data="A" * (10 * 1024 * 1024 + 4))
    with pytest.raises(LLMError, match="at most"):
        to_anthropic_messages([Message.user("x", [huge])])


def test_anthropic_image_call_records_usage_and_cost() -> None:
    usage = RunUsage()
    client = fake_anthropic_client(anthropic_response("a dot", input_tokens=1300, output_tokens=8))
    provider = AnthropicProvider(
        ModelSpec(provider="anthropic", model="test-model"),
        client=client,
        role="vision",
        usage=usage,
        pricing=Pricing(input_per_mtok=2.0, output_per_mtok=10.0),
    )
    image = ImageInput.from_bytes(TINY_PNG)
    response = provider.complete([Message.user("describe", [image, image])])

    blocks = client.messages.create.calls[0]["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert response.usage.input_tokens == 1300
    assert usage.by_role["vision"].input_images == 2
    assert usage.cost_usd == pytest.approx((1300 * 2 + 8 * 10) / 1e6)
