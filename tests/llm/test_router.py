import pytest

from agentkit.config import ConfigurationError, ModelsConfig, Settings
from agentkit.llm import Message, ModelRouter
from agentkit.llm.anthropic_provider import AnthropicProvider
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.observability import Tracer
from agentkit.testing import (
    FakeLangfuse,
    anthropic_response,
    fake_anthropic_client,
    fake_image_client,
    fake_openai_client,
    image_response,
    openai_response,
)
from tests.data import PROFILE, ROLES

MODELS = ModelsConfig.model_validate(
    {
        "default": {"provider": "openai", "model": "gpt-default"},
        "roles": {
            "critic": {"provider": "anthropic", "model": "claude-critic"},
            "judge": {"provider": "openai", "model": "gpt-judge"},
        },
        "pricing": {"claude-critic": {"input_per_mtok": 10, "output_per_mtok": 20}},
    }
)


class ClientFactory:
    """Hands out one fake client per provider and counts how often it's asked."""

    def __init__(self, openai_responses=(), anthropic_responses=()) -> None:
        self.clients = {
            "openai": fake_openai_client(*openai_responses),
            "anthropic": fake_anthropic_client(*anthropic_responses),
        }
        self.requests: list[str] = []

    def __call__(self, provider: str):
        self.requests.append(provider)
        return self.clients[provider]


def make_router(factory: ClientFactory, **kwargs) -> ModelRouter:
    return ModelRouter(Settings(), MODELS, client_factory=factory, **kwargs)


def test_routes_roles_to_mixed_providers() -> None:
    router = make_router(ClientFactory())
    critic, judge, writer = (router.for_role(r) for r in ("critic", "judge", "writer"))

    assert isinstance(critic, AnthropicProvider)
    assert critic.model == "claude-critic"
    assert isinstance(judge, OpenAIProvider)
    assert judge.model == "gpt-judge"
    assert writer.model == "gpt-default"  # fallback
    assert (critic.role, judge.role, writer.role) == (
        "critic",
        "judge",
        "writer",
    )


def test_providers_and_clients_are_cached() -> None:
    factory = ClientFactory()
    router = make_router(factory)
    assert router.for_role("judge") is router.for_role("JUDGE")
    router.for_role("writer")
    router.for_role("critic")
    assert sorted(factory.requests) == ["anthropic", "openai"]  # one client per provider


def test_env_override_switches_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__JUDGE", "anthropic:claude-judge")
    router = make_router(ClientFactory())
    judge = router.for_role("judge")
    assert isinstance(judge, AnthropicProvider)
    assert judge.model == "claude-judge"


def test_mixed_run_shares_usage_and_trace_tags_each_call() -> None:
    langfuse = FakeLangfuse()
    factory = ClientFactory(
        openai_responses=[openai_response("critique", input_tokens=7, output_tokens=3)],
        anthropic_responses=[anthropic_response("draft", input_tokens=100, output_tokens=50)],
    )
    router = make_router(factory, tracer=Tracer(langfuse))

    router.for_role("critic").complete([Message.user("write")])
    router.for_role("judge").complete([Message.user("review")])

    usage = router.usage
    assert usage.calls == 2
    assert usage.by_role["critic"].total_tokens == 150
    assert usage.by_role["judge"].total_tokens == 10
    assert usage.cost_usd == pytest.approx(100 * 10 / 1e6 + 50 * 20 / 1e6)
    tags = [
        (o.start_kwargs["metadata"]["role"], o.start_kwargs["metadata"]["provider"])
        for o in langfuse.observations
    ]
    assert tags == [("critic", "anthropic"), ("judge", "openai")]


def test_missing_key_for_used_provider_raises() -> None:
    router = ModelRouter(Settings(), MODELS)
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        router.for_role("critic")


def test_key_only_needed_for_providers_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    router = ModelRouter(Settings(), MODELS)
    assert isinstance(router.for_role("judge"), OpenAIProvider)  # real SDK client, no call made


def test_from_settings_uses_app_default_profile() -> None:
    router = ModelRouter.from_settings(Settings(), default_profile=PROFILE, roles=ROLES)
    assert router.resolve("writer").label == "anthropic:claude-opus-5-5"
    assert router.roles == {"default", *ROLES}


def test_models_config_path_beats_app_default(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("default: {provider: anthropic, model: custom}\n")
    monkeypatch.setenv("MODELS_CONFIG_PATH", str(path))
    router = ModelRouter.from_settings(Settings(), default_profile=PROFILE, roles=ROLES)
    assert router.resolve("writer").label == "anthropic:custom"


def test_from_settings_requires_roles() -> None:
    with pytest.raises(TypeError, match="roles"):
        ModelRouter.from_settings(Settings(), default_profile=PROFILE)  # type: ignore[call-arg]


def test_from_settings_checks_swapped_profile_against_roles(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(
        "default: {provider: openai, model: m}\nroles:\n  ghost: {provider: openai, model: m2}\n"
    )
    monkeypatch.setenv("MODELS_CONFIG_PATH", str(path))
    with pytest.raises(ConfigurationError, match="ghost"):
        ModelRouter.from_settings(Settings(), default_profile=PROFILE, roles=ROLES)


# --- App-declared roles -------------------------------------------------------


def test_declared_roles_reject_unknown_role() -> None:
    router = make_router(ClientFactory(), roles=["critic", "judge", "writer"])
    assert router.for_role("Judge").model == "gpt-judge"
    assert router.for_role("default").model == "gpt-default"
    with pytest.raises(ConfigurationError, match=r"Unknown role 'jduge'.*'critic', 'judge'"):
        router.for_role("jduge")


def test_declared_roles_reject_profile_with_other_roles() -> None:
    with pytest.raises(ConfigurationError, match=r"routing profile.*\['judge'\]"):
        make_router(ClientFactory(), roles=["critic"])


def test_declared_roles_reject_override_for_unknown_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__CRTIIC", "openai:x")
    with pytest.raises(ConfigurationError, match=r"MODEL__<ROLE> overrides.*\['crtiic'\]"):
        make_router(ClientFactory(), roles=["critic", "judge"])


def test_model_default_override_allowed_with_declared_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODEL__DEFAULT", "anthropic:claude-d")
    router = make_router(ClientFactory(), roles=["critic", "judge", "writer"])
    assert router.resolve("writer").label == "anthropic:claude-d"


# --- Budget cap and image client ---------------------------------------------


def test_budget_cap_is_shared_by_every_role(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = ClientFactory(
        openai_responses=[openai_response(input_tokens=100, output_tokens=10)],
        anthropic_responses=[anthropic_response(input_tokens=100, output_tokens=10)],
    )
    router = make_router(factory, max_cost_usd=0.5)
    priced = MODELS.model_copy(deep=True)
    priced.pricing["gpt-judge"] = priced.pricing["claude-critic"]
    router.models = priced
    critic, judge = router.for_role("critic"), router.for_role("judge")
    assert critic.budget is judge.budget is router.budget
    critic.complete([Message.user("x")], max_tokens=100)
    judge.complete([Message.user("x")], max_tokens=100)
    assert router.budget.spent_usd == pytest.approx(router.usage.cost_usd)
    assert router.usage.cost_usd == pytest.approx(2 * (100 * 10 + 10 * 20) / 1e6)


def test_no_budget_by_default() -> None:
    assert make_router(ClientFactory()).budget is None


def test_from_settings_passes_the_cap() -> None:
    router = ModelRouter.from_settings(
        Settings(), default_profile=PROFILE, roles=ROLES, max_cost_usd=2.0
    )
    assert router.budget is not None and router.budget.limit_usd == 2.0


def test_image_client_shares_budget_usage_and_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = ClientFactory()
    factory.clients["openai"].images = fake_image_client(generate=(image_response(),)).images
    tracer = Tracer(FakeLangfuse())
    router = make_router(factory, tracer=tracer, max_cost_usd=1.0)

    images = router.image_client()
    assert images.model == "gpt-image-2.6-flare"
    assert (images.budget, images.usage, images.tracer) == (router.budget, router.usage, tracer)
    images.generate("x")
    assert router.usage.images.calls == 1
    assert factory.requests == ["openai"]


def test_image_model_from_argument_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    router = make_router(ClientFactory())
    assert router.image_client("gpt-image-2.5-sunburst").model == "gpt-image-2.5-sunburst"
    monkeypatch.setenv("IMAGE_MODEL", "gpt-image-2.6-sunburst")
    router = ModelRouter(Settings(), MODELS, client_factory=ClientFactory())
    assert router.image_client().model == "gpt-image-2.6-sunburst"


def test_image_client_needs_openai_key() -> None:
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        ModelRouter(Settings(), MODELS).image_client()


def test_for_role_creates_one_provider_under_concurrency() -> None:
    import threading

    router = make_router(ClientFactory())
    seen = []
    threads = [
        threading.Thread(target=lambda: seen.append(router.for_role("judge"))) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(p) for p in seen}) == 1
