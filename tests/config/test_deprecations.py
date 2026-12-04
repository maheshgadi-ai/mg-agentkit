"""The deprecation guard: the packaged list, the loader, and the public helpers."""

from pathlib import Path

import pytest

from agentkit.config import (
    CATALOG_PATH,
    IMAGE_CONFIG_PATH,
    ConfigurationError,
    Settings,
    deprecated_references,
    load_deprecations,
    load_models_config,
    referenced_models,
)
from tests.data import PROFILE

DEPRECATED = load_deprecations()


def test_packaged_list_loads() -> None:
    assert len(DEPRECATED) > 10
    assert DEPRECATED["gpt-4o-mini"].replacement == "gpt-6-luna"


@pytest.mark.parametrize("path", [CATALOG_PATH, IMAGE_CONFIG_PATH, PROFILE], ids=lambda p: p.name)
def test_shipped_configs_reference_no_deprecated_model(path: Path) -> None:
    assert referenced_models(path), f"{path.name} references no models; did the format change?"
    assert deprecated_references(path) == {}


@pytest.mark.parametrize("model", ["gpt-5-mini", "gpt-5-nano", "gpt-4o-mini", "gpt-4.1-mini"])
def test_list_covers_known_deprecations(model: str) -> None:
    assert model in DEPRECATED


def test_replacements_are_not_themselves_deprecated() -> None:
    replacements = {d.replacement for d in DEPRECATED.values()} - {None}
    assert not replacements & set(DEPRECATED)


def test_referenced_models_covers_routing_and_catalog_keys(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text(
        "default: {provider: openai, model: a}\n"
        "roles:\n  x: {provider: openai, model: b}\n"
        "capabilities:\n  c: {provider: openai}\n"
        "pricing:\n  d: {input_per_mtok: 1}\n"
    )
    assert referenced_models(path) == {"a", "b", "c", "d"}


def test_deprecated_references_finds_catalog_overrides(tmp_path: Path) -> None:
    """The loader only checks routed models; the helper also catches catalog keys."""
    path = tmp_path / "p.yaml"
    path.write_text(
        "default: {provider: openai, model: gpt-6-sol}\n"
        "pricing:\n  gpt-4o: {input_per_mtok: 1, output_per_mtok: 1}\n"
    )
    load_models_config(path)  # loads fine
    assert list(deprecated_references(path)) == ["gpt-4o"]


def test_loader_rejects_profile_using_deprecated_model(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("default: {provider: openai, model: gpt-4o-mini}\n")
    with pytest.raises(ConfigurationError, match=r"gpt-4o-mini is deprecated.*use gpt-6-luna"):
        load_models_config(path)


def test_env_override_to_deprecated_model_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__SUMMARIZER", "openai:gpt-5-nano")
    with pytest.raises(ConfigurationError, match="gpt-5-nano is deprecated"):
        load_models_config(PROFILE).resolve("summarizer", Settings())


@pytest.mark.parametrize(
    ("model", "replacement"),
    [
        ("gpt-5", "gpt-6.2-sol"),
        ("o3", "gpt-6.2-sol"),
        ("gpt-5-mini", "gpt-6.1-terra"),
        ("gpt-5.1", "gpt-6.2-sol"),
        ("gpt-5.3-codex", "gpt-6.2-sol"),
        ("claude-opus-4-5-20251101", "claude-opus-5-5"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-5-5"),
    ],
)
def test_replacements_match_the_providers_pages(model: str, replacement: str) -> None:
    """Checked 2026-12-04 against the OpenAI and Anthropic deprecation pages."""
    assert DEPRECATED[model].replacement == replacement


def test_every_replacement_in_the_catalog_is_not_itself_deprecated() -> None:
    assert not {d.replacement for d in DEPRECATED.values()} & set(DEPRECATED)
