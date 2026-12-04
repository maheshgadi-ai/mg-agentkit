"""Image model config: the packaged file, app-supplied files, and the deprecation guard."""

import pytest

from agentkit.config import (
    IMAGE_CONFIG_PATH,
    ConfigurationError,
    deprecated_references,
    load_deprecations,
    load_image_config,
    referenced_models,
)


def test_packaged_default_model() -> None:
    cfg = load_image_config()
    assert cfg.model == "gpt-image-2.6-flare"
    assert (cfg.size, cfg.quality, cfg.output_format) == ("1024x1024", "medium", "png")
    assert cfg.pricing is not None and cfg.pricing.image_output_per_mtok == 30.0
    assert cfg.reserve_for(0) == pytest.approx(0.25)
    assert cfg.reserve_for(3) == pytest.approx(0.25 + 3 * 0.05)


@pytest.mark.parametrize(
    "model",
    [
        "gpt-image-2.6-flare",
        "gpt-image-2.6-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2.5-sunburst",
    ],
)
def test_every_packaged_model_loads_with_a_price(model: str) -> None:
    cfg = load_image_config(model)
    assert cfg.model == model
    assert cfg.pricing is not None


def test_packaged_file_references_no_deprecated_model() -> None:
    assert deprecated_references(IMAGE_CONFIG_PATH) == {}
    assert "gpt-image-2.6-flare" in referenced_models(IMAGE_CONFIG_PATH)


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match=r"not in image_models\.yaml"):
        load_image_config("gpt-image-9")


def write(tmp_path, text: str):
    path = tmp_path / "images.yaml"
    path.write_text(text)
    return path


def test_app_file_with_overrides_and_no_price(tmp_path) -> None:
    path = write(
        tmp_path,
        "default_model: in-house-img\n"
        "defaults: {size: 1024x1024, quality: medium, output_format: png,"
        " reserve_usd_per_image: 0.25, reserve_usd_per_input_image: 0.05}\n"
        "models:\n"
        "  in-house-img: {quality: high, size: 1536x1024, reserve_usd_per_image: 0.6}\n",
    )
    cfg = load_image_config(path=path)
    assert (cfg.model, cfg.quality, cfg.size) == ("in-house-img", "high", "1536x1024")
    assert cfg.pricing is None
    assert cfg.reserve_for(1) == pytest.approx(0.65)


@pytest.mark.parametrize("model", ["gpt-image-1", "gpt-image-2", "dall-e-3"])
def test_deprecated_image_model_is_refused(tmp_path, model: str) -> None:
    path = write(
        tmp_path,
        f"default_model: {model}\n"
        "defaults: {size: 1024x1024, quality: medium, output_format: png,"
        " reserve_usd_per_image: 0.25, reserve_usd_per_input_image: 0}\n"
        f"models:\n  {model}: {{}}\n",
    )
    with pytest.raises(ConfigurationError, match=f"{model} is deprecated.*use gpt-image-2"):
        load_image_config(path=path)
    assert model in deprecated_references(path)


@pytest.mark.parametrize(
    "text",
    [
        "models: {}\n",  # no default_model
        "default_model: m\nmodels:\n  m: {size: big}\n",  # bad size, missing fields
        "default_model: m\nmodels:\n  m: {}\ndefaults: {reserve_usd_per_image: 0}\n",
        ": not yaml : [\n",
    ],
)
def test_invalid_files_raise_configuration_error(tmp_path, text: str) -> None:
    with pytest.raises(ConfigurationError):
        load_image_config(path=write(tmp_path, text))


def test_missing_file(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_image_config(path=tmp_path / "nope.yaml")


def test_image_deprecations_point_at_current_models() -> None:
    deprecated = load_deprecations()
    assert deprecated["gpt-image-2"].shutdown == "2027-02-10"
    assert deprecated["gpt-image-1"].replacement == "gpt-image-2.5-flare"
    for model in ("gpt-image-1.5", "gpt-image-1-mini", "chatgpt-image-latest"):
        assert deprecated[model].replacement == "gpt-image-2.6-flare"
