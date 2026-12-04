import pytest
from pydantic import ValidationError

from agentkit.config import Settings


def test_defaults() -> None:
    s = Settings()
    assert s.llm_provider is None
    assert s.model == {}
    assert s.models_config_path is None
    assert not s.tracing_enabled


def test_role_overrides_parsed_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__CRITIC", "anthropic:some-model")
    monkeypatch.setenv("MODEL__Judge", "openai:other")
    assert Settings().model == {"critic": "anthropic:some-model", "judge": "openai:other"}


def test_dotenv_file_is_loaded(tmp_path) -> None:
    (tmp_path / ".env").write_text("OPENAI_MODEL=from-dotenv\nMODEL__CRITIC=openai:x\n")
    s = Settings()
    assert s.openai_model == "from-dotenv"
    assert s.model == {"critic": "openai:x"}


def test_api_key_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    s = Settings()
    assert s.api_key("anthropic") == "sk-ant"
    assert s.api_key("openai") is None


def test_tracing_requires_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    assert not Settings().tracing_enabled
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    assert not Settings().tracing_enabled
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert Settings().tracing_enabled


def test_invalid_provider_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValidationError):
        Settings()


def test_secrets_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    assert "sk-very-secret" not in repr(Settings())


def test_apps_extend_settings_with_their_own_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    class AppSettings(Settings):
        database_url: str = "app.db"

    monkeypatch.setenv("DATABASE_URL", "other.db")
    monkeypatch.setenv("MODEL__CRITIC", "openai:x")
    s = AppSettings()
    assert s.database_url == "other.db"
    assert s.model == {"critic": "openai:x"}


def test_library_settings_carry_no_app_fields() -> None:
    assert "database_url" not in Settings.model_fields
