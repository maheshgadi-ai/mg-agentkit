from pathlib import Path

import pytest

from agentkit.config import ConfigurationError, ModelsConfig, Settings, load_models_config
from tests.data import PROFILE, ROLES

CONFIG = ModelsConfig.model_validate(
    {
        "default": {"provider": "openai", "model": "base-model", "max_tokens": 1000},
        "roles": {
            "writer": {
                "provider": "openai",
                "model": "big-model",
                "reasoning_effort": "high",
            },
            "critic": {"provider": "anthropic", "model": "claude-x", "max_tokens": 5000},
        },
    }
)


def resolve(role: str, monkeypatch: pytest.MonkeyPatch | None = None, **env: str):
    if monkeypatch:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
    return CONFIG.resolve(role, Settings())


# --- Role routing -----------------------------------------------------------


def test_role_uses_its_own_entry() -> None:
    spec = resolve("critic")
    assert (spec.provider, spec.model, spec.max_tokens) == ("anthropic", "claude-x", 5000)


def test_role_inherits_unset_params_from_default() -> None:
    spec = resolve("writer")
    assert spec.model == "big-model"
    assert spec.reasoning_effort == "high"
    assert spec.max_tokens == 1000


def test_unknown_role_falls_back_to_default() -> None:
    assert resolve("judge").label == "openai:base-model"


def test_role_lookup_is_case_insensitive() -> None:
    assert resolve("CRITIC").model == "claude-x"


# --- Override precedence ------------------------------------------------------


def test_role_env_override_beats_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = resolve("critic", monkeypatch, MODEL__CRITIC="openai:gpt-override")
    assert spec.label == "openai:gpt-override"
    assert spec.max_tokens == 5000  # params kept from the role entry


def test_role_env_override_beats_default_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = resolve(
        "judge",
        monkeypatch,
        MODEL__JUDGE="anthropic:judge-model",
        LLM_PROVIDER="openai",
        OPENAI_MODEL="env-default",
    )
    assert spec.label == "anthropic:judge-model"


def test_provider_env_overrides_default_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-env")
    assert resolve("judge").label == "anthropic:claude-env"  # falls back to default
    assert resolve("critic").model == "claude-x"  # explicit roles keep their entry
    assert resolve("default").max_tokens == 1000


def test_model_env_without_provider_applies_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve("judge", monkeypatch, OPENAI_MODEL="gpt-env").label == "openai:gpt-env"


def test_model_default_env_beats_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = resolve(
        "default",
        monkeypatch,
        MODEL__DEFAULT="anthropic:claude-d",
        LLM_PROVIDER="openai",
        OPENAI_MODEL="gpt-env",
    )
    assert spec.label == "anthropic:claude-d"


def test_switching_provider_without_model_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigurationError, match="ANTHROPIC_MODEL"):
        resolve("judge", monkeypatch, LLM_PROVIDER="anthropic")


@pytest.mark.parametrize("bad", ["claude-x", "google:gemini", "openai:", ":model"])
def test_malformed_role_override_rejected(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    with pytest.raises(ConfigurationError, match="MODEL__CRITIC"):
        resolve("critic", monkeypatch, MODEL__CRITIC=bad)


# --- Loading ----------------------------------------------------------------


def test_custom_config_path(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("default:\n  provider: anthropic\n  model: only-model\n")
    assert load_models_config(path).default.model == "only-model"


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_models_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    "content",
    [
        "roles: {}\n",  # no default
        "default: {provider: mistral, model: m}\n",  # unknown provider
        "default: {provider: openai, model: m, temprature: 1}\n",  # typo'd param
        "default: [unclosed\n",  # bad YAML
    ],
)
def test_invalid_config_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(content)
    with pytest.raises(ConfigurationError, match="Invalid models config"):
        load_models_config(path)


def test_pricing_lookup() -> None:
    cfg = ModelsConfig.model_validate(
        {
            "default": {"provider": "openai", "model": "m"},
            "pricing": {"m": {"input_per_mtok": 1.5, "output_per_mtok": 6}},
        }
    )
    assert cfg.price_for("m").input_per_mtok == 1.5
    assert not cfg.price_for("unknown").known


# --- Capability validation ----------------------------------------------------

CAPS = {
    "astra": {
        "provider": "openai",
        "efforts": ["low", "medium", "high", "xhigh", "max"],
        "temperature_efforts": [],
    },
    "sol": {
        "provider": "openai",
        "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
        "default_effort": "medium",
        "temperature_efforts": ["none"],
    },
}


def config_with(default: dict, roles: dict | None = None) -> ModelsConfig:
    return ModelsConfig.model_validate(
        {"default": default, "roles": roles or {}, "capabilities": CAPS}
    )


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_documented_efforts_accepted(effort: str) -> None:
    cfg = config_with({"provider": "openai", "model": "astra", "reasoning_effort": effort})
    assert cfg.resolve("default", Settings()).reasoning_effort == effort


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"model": "astra", "reasoning_effort": "none"}, "not supported"),
        ({"model": "sol", "reasoning_effort": "minimal"}, "not supported"),
        ({"model": "astra", "temperature": 0.2}, "never"),
        ({"model": "astra", "temperature": 0.2, "reasoning_effort": "low"}, "never"),
        ({"model": "sol", "temperature": 0.2}, "effective effort: 'medium'"),
        ({"model": "sol", "temperature": 0.2, "reasoning_effort": "low"}, "temperature"),
    ],
)
def test_invalid_combinations_rejected_at_load(spec: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config_with({"provider": "openai", **spec})


def test_temperature_allowed_with_effort_none() -> None:
    cfg = config_with(
        {"provider": "openai", "model": "sol", "reasoning_effort": "none", "temperature": 0.2}
    )
    assert cfg.resolve("default", Settings()).temperature == 0.2


def test_provider_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="is served by openai, not anthropic"):
        config_with({"provider": "anthropic", "model": "sol"})


def test_role_checked_with_inherited_params() -> None:
    with pytest.raises(ValueError, match="role 'writer'"):
        config_with(
            {"provider": "openai", "model": "sol", "reasoning_effort": "none"},
            {"writer": {"provider": "openai", "model": "astra"}},  # inherits effort=none
        )


def test_env_override_validated_at_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config_with(
        {"provider": "openai", "model": "sol"},
        {"summarizer": {"provider": "openai", "model": "sol", "reasoning_effort": "none"}},
    )
    monkeypatch.setenv("MODEL__SUMMARIZER", "openai:astra")
    with pytest.raises(ConfigurationError, match=r"role 'summarizer'.*not supported"):
        cfg.resolve("summarizer", Settings())


def test_unlisted_models_not_validated() -> None:
    cfg = config_with({"provider": "openai", "model": "future-model", "reasoning_effort": "x"})
    assert cfg.resolve("default", Settings()).reasoning_effort == "x"


def test_packaged_capabilities_match_openai_docs() -> None:
    caps = load_models_config(PROFILE).capabilities
    assert caps["gpt-6-astra"].efforts == ["low", "medium", "high", "xhigh", "max"]
    for model in ("gpt-6-sol", "gpt-6-luna"):
        assert caps[model].efforts == ["none", "low", "medium", "high", "xhigh", "max"]
        assert caps[model].default_effort == "medium"
        assert caps[model].temperature_efforts == ["none"]


def test_packaged_anthropic_capabilities() -> None:
    caps = load_models_config(PROFILE).capabilities
    for model in ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        assert caps[model].provider == "anthropic"
        assert caps[model].temperature_efforts == []
    assert caps["claude-opus-5-5"].default_effort == "medium"
    assert caps["claude-fable-5-2"].default_effort == "high"


def test_gpt_6_2_line_rejects_effort_none_and_temperature() -> None:
    caps = load_models_config(PROFILE).capabilities
    for model in ("gpt-6.2-astra", "gpt-6.2-sol"):
        assert caps[model].efforts == ["low", "medium", "high", "xhigh", "max"]
        assert caps[model].temperature_efforts == []
    assert caps["gpt-6.1-terra"].default_effort == "medium"


@pytest.mark.parametrize(
    ("model", "prices"),
    [
        ("gpt-6.2-astra", (8.0, 40.0, 0.40, 10.0)),
        ("gpt-6.2-sol", (2.0, 10.0, 0.10, 2.5)),
        ("gpt-6.1-terra", (1.0, 5.0, 0.05, 1.25)),
        ("gpt-6-luna", (0.10, 0.50, 0.01, 0.125)),
        ("claude-fable-5-2", (8.0, 40.0, 0.20, 10.0)),
        ("claude-opus-5-5", (4.0, 20.0, 0.20, 5.0)),
        ("claude-sonnet-5-5", (2.0, 10.0, 0.10, 2.5)),
        ("claude-haiku-5-5", (0.10, 0.50, 0.01, 0.125)),
    ],
)
def test_packaged_prices_match_pricing_pages(model: str, prices: tuple) -> None:
    """Standard tier, checked 2026-12-04."""
    p = load_models_config(PROFILE).price_for(model)
    assert (p.input_per_mtok, p.output_per_mtok, p.cache_read_per_mtok, p.cache_write_per_mtok) == (
        prices
    )


def test_profile_cannot_shadow_catalog_with_bad_capabilities(tmp_path: Path) -> None:
    """A profile may override a catalog entry, and the override is what gets checked."""
    path = tmp_path / "p.yaml"
    path.write_text(
        "default: {provider: openai, model: gpt-6-sol, reasoning_effort: low}\n"
        "capabilities:\n  gpt-6-sol: {provider: openai, efforts: [high]}\n"
    )
    with pytest.raises(ValueError, match="reasoning_effort='low' not supported"):
        load_models_config(path)


def test_profile_can_add_its_own_model_facts(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text(
        "default: {provider: openai, model: in-house-model}\n"
        "pricing:\n  in-house-model: {input_per_mtok: 1, output_per_mtok: 2}\n"
    )
    cfg = load_models_config(path)
    assert cfg.price_for("in-house-model").output_per_mtok == 2
    assert cfg.price_for("gpt-6-sol").known  # catalog entries still merged in


# --- App-declared roles -------------------------------------------------------


def test_example_profile_loads_with_its_declared_roles() -> None:
    cfg = load_models_config(PROFILE, roles=ROLES)
    assert set(cfg.roles) == set(ROLES)
    assert cfg.resolve("writer", Settings()).label == "anthropic:claude-opus-5-5"


def test_profile_may_leave_declared_roles_to_default() -> None:
    cfg = load_models_config(PROFILE, roles=[*ROLES, "judge"])
    assert cfg.resolve("judge", Settings()).label == "openai:gpt-6-sol"


def test_profile_naming_undeclared_role_rejected() -> None:
    with pytest.raises(ConfigurationError, match=r"undeclared role\(s\) \['summarizer'\]"):
        load_models_config(PROFILE, roles=["writer", "critic"])


def test_declared_roles_are_case_insensitive() -> None:
    assert load_models_config(PROFILE, roles=["WRITER", "Critic", "summarizer"])


def test_roles_not_checked_when_not_declared() -> None:
    assert load_models_config(PROFILE).roles
