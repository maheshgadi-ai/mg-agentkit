"""The image generation/edit client. No real API calls."""

import pytest

from agentkit.config import ImageModelConfig, ImagePricing, load_image_config
from agentkit.llm import BudgetCap, BudgetExceeded, ImageClient, ImageInput, LLMError, RunUsage
from agentkit.observability import Tracer
from agentkit.testing import TINY_PNG, FakeLangfuse, fake_image_client, image_response

PRICES = ImagePricing(text_input_per_mtok=5.0, image_input_per_mtok=8.0, image_output_per_mtok=30.0)


def config(**overrides) -> ImageModelConfig:
    values = {
        "model": "img-model",
        "size": "1024x1024",
        "quality": "medium",
        "output_format": "png",
        "reserve_usd_per_image": 0.25,
        "reserve_usd_per_input_image": 0.05,
        "pricing": PRICES,
        **overrides,
    }
    return ImageModelConfig(**values)


def test_generate_sends_defaults_and_returns_bytes_cost_and_usage() -> None:
    client = fake_image_client(generate=(image_response(text_tokens=100, output_tokens=4000),))
    usage = RunUsage()
    result = ImageClient(config(), client, usage=usage).generate("a lighthouse at dusk")

    (body,) = client.images.generate.calls
    assert body == {
        "model": "img-model",
        "prompt": "a lighthouse at dusk",
        "size": "1024x1024",
        "quality": "medium",
        "output_format": "png",
        "n": 1,
    }
    assert result.data == TINY_PNG
    assert result.model == "img-model"
    assert result.cost_usd == pytest.approx((100 * 5 + 4000 * 30) / 1e6)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (100, 4000)
    assert usage.images.calls == 1
    assert usage.cost_usd == pytest.approx(result.cost_usd)
    assert usage.by_role == {}  # image calls are not a chat role


def test_call_options_override_config() -> None:
    client = fake_image_client(generate=(image_response(),))
    ImageClient(config(), client).generate(
        "x", size="1536x1024", quality="low", background="opaque"
    )
    body = client.images.generate.calls[0]
    assert (body["size"], body["quality"], body["background"]) == ("1536x1024", "low", "opaque")


def test_edit_sends_reference_images_from_any_source(tmp_path) -> None:
    path = tmp_path / "logo.png"
    path.write_bytes(TINY_PNG)
    client = fake_image_client(edit=(image_response(text_tokens=50, image_tokens=600),))
    usage = RunUsage()
    result = ImageClient(config(), client, usage=usage).edit(
        "put the logo on a mug",
        [ImageInput.from_bytes(TINY_PNG), TINY_PNG, path],
        mask=TINY_PNG,
    )

    (body,) = client.images.edit.calls
    assert [f[0] for f in body["image"]] == ["image_0.png", "image_1.png", "image_2.png"]
    assert all(f[1] == TINY_PNG and f[2] == "image/png" for f in body["image"])
    assert body["mask"] == ("mask.png", TINY_PNG, "image/png")
    assert result.cost_usd == pytest.approx((50 * 5 + 600 * 8 + 1000 * 30) / 1e6)
    assert usage.images.input_images == 3


def test_edit_needs_editable_reference_images() -> None:
    client = ImageClient(config(), fake_image_client())
    with pytest.raises(ValueError, match="at least one"):
        client.edit("x", [])
    with pytest.raises(ValueError, match="PNG, JPEG, or WebP"):
        client.edit("x", [b"GIF89a" + b"\x00" * 10])


def test_missing_usage_charges_the_full_reserve() -> None:
    client = fake_image_client(edit=(image_response(with_usage=False),))
    result = ImageClient(config(), client).edit("x", [TINY_PNG, TINY_PNG])
    assert result.cost_usd == pytest.approx(0.25 + 2 * 0.05)


def test_model_without_published_price_charges_the_reserve() -> None:
    client = fake_image_client(generate=(image_response(),))
    result = ImageClient(config(pricing=None), client).generate("x")
    assert result.cost_usd == pytest.approx(0.25)
    assert result.usage.output_tokens == 1000  # usage is still recorded


def test_budget_holds_the_reserve_and_refuses_when_it_cannot_fit() -> None:
    usage = RunUsage()
    cap = BudgetCap(0.30, usage)
    client = fake_image_client(generate=(image_response(output_tokens=1000),))
    images = ImageClient(config(), client, budget=cap, usage=usage)

    images.generate("first")  # holds 0.25, really costs ~0.03
    assert cap.spent_usd == pytest.approx((20 * 5 + 1000 * 30) / 1e6)
    assert cap._holds == 0
    with pytest.raises(BudgetExceeded):
        images.edit("second", [TINY_PNG])  # 0.30 hold no longer fits
    assert client.images.edit.calls == []


def test_provider_errors_become_llm_errors_and_release_the_hold() -> None:
    cap = BudgetCap(1.0)
    client = fake_image_client(generate=(RuntimeError("rate limited"),))
    with pytest.raises(LLMError, match="Image generate failed: RuntimeError"):
        ImageClient(config(), client, budget=cap).generate("x")
    assert cap._holds == 0


def test_unreadable_image_is_an_error_but_still_billed() -> None:
    bad = image_response()
    bad.data[0].b64_json = "not base64!"
    usage = RunUsage()
    with pytest.raises(LLMError, match="unreadable"):
        ImageClient(config(), fake_image_client(generate=(bad,)), usage=usage).generate("x")
    assert usage.images.calls == 1


def test_call_is_traced_without_image_data() -> None:
    langfuse = FakeLangfuse()
    client = fake_image_client(edit=(image_response(),))
    ImageClient(config(), client, tracer=Tracer(langfuse)).edit("x", [TINY_PNG])

    (gen,) = langfuse.observations
    assert gen.start_kwargs["as_type"] == "generation"
    assert gen.start_kwargs["model"] == "img-model"
    assert gen.start_kwargs["input"] == {
        "prompt": "x",
        "images": [{"media_type": "image/png", "bytes": len(TINY_PNG)}],
    }
    update = gen.updates[0]
    assert update["usage_details"] == {"input": 20, "output": 1000}
    assert update["cost_details"]["total"] > 0


def test_packaged_config_builds_a_working_client() -> None:
    client = fake_image_client(generate=(image_response(),))
    images = ImageClient(load_image_config(), client)
    images.generate("x")
    assert client.images.generate.calls[0]["model"] == "gpt-image-2.6-flare"
