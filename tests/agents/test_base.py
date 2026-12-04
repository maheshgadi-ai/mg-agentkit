from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel

from agentkit.agents import BaseAgent
from agentkit.config import Settings, load_models_config
from agentkit.llm import ModelRouter
from agentkit.observability import Tracer
from agentkit.testing import FakeLangfuse, anthropic_response, fake_anthropic_client
from tests.data import PROFILE, PROMPTS_DIR, ROLES

PROMPT = (PROMPTS_DIR / "echo.md").read_text().strip()


class Echo(BaseModel):
    text: str


class EchoAgent(BaseAgent[Echo, Echo]):
    """Uses the example profile's `writer` role, which is routed to Anthropic."""

    name: ClassVar[str] = "echo"
    role: ClassVar[str] = "writer"
    prompt_file: ClassVar[str] = "echo"
    input_schema: ClassVar[type[BaseModel]] = Echo
    output_schema: ClassVar[type[BaseModel]] = Echo
    prompts_package: ClassVar[str | None] = "tests.data.prompts"


def fake_router(*texts: str, tracer: Tracer | None = None) -> tuple[ModelRouter, list]:
    client = fake_anthropic_client(*[anthropic_response(t) for t in texts])
    router = ModelRouter(
        Settings(),
        load_models_config(PROFILE, roles=ROLES),
        roles=ROLES,
        tracer=tracer,
        client_factory=lambda _provider: client,
    )
    return router, client.messages.create.calls


def test_run_makes_one_structured_call_with_system_prompt() -> None:
    router, calls = fake_router('{"text": "pong"}')
    out = EchoAgent(router).run(Echo(text="ping"))

    assert out == Echo(text="pong")
    (body,) = calls
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == PROMPT
    assert '"text": "ping"' in body["messages"][0]["content"][0]["text"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert router.usage.by_role["writer"].calls == 1


def test_run_validates_dict_input() -> None:
    router, _ = fake_router('{"text": "ok"}')
    assert EchoAgent(router).run({"text": "hi"}).text == "ok"


def test_prompts_dir_overrides_package(tmp_path: Path) -> None:
    (tmp_path / "echo.md").write_text("  Custom prompt.\n")
    router, calls = fake_router('{"text": "ok"}')
    EchoAgent(router, prompts_dir=tmp_path).run({"text": "hi"})
    assert calls[0]["system"] == "Custom prompt."


def test_run_is_traced_as_agent_span_around_the_generation() -> None:
    langfuse = FakeLangfuse()
    router, _ = fake_router('{"text": "pong"}', tracer=Tracer(langfuse))
    EchoAgent(router).run(Echo(text="ping"))

    agent, generation = langfuse.observations
    assert (agent.start_kwargs["name"], agent.start_kwargs["as_type"]) == ("agent.echo", "agent")
    assert agent.start_kwargs["metadata"] == {
        "role": "writer",
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "prompt": "echo",
    }
    assert agent.updates[-1]["output"] == {"text": "pong"}
    assert generation.start_kwargs["name"] == "echo.llm"


def test_custom_run_output_is_validated() -> None:
    class Loose(EchoAgent):
        def _run(self, data: Echo) -> Echo:
            return {"text": data.text.upper()}  # type: ignore[return-value]

    router, _ = fake_router()
    assert Loose(router).run({"text": "hi"}) == Echo(text="HI")


def test_missing_class_attributes_rejected() -> None:
    class Incomplete(BaseAgent[Echo, Echo]):
        name = "incomplete"

    router, _ = fake_router()
    with pytest.raises(TypeError, match="must define: role, prompt_file"):
        Incomplete(router)


def test_missing_prompt_source_rejected() -> None:
    class NoPrompts(EchoAgent):
        prompts_package = None

    router, _ = fake_router()
    with pytest.raises(TypeError, match="prompt source"):
        NoPrompts(router)


def test_agent_with_undeclared_role_fails_on_first_use() -> None:
    class Stray(EchoAgent):
        role = "planner"

    router, _ = fake_router()
    with pytest.raises(Exception, match="Unknown role 'planner'"):
        Stray(router).run({"text": "hi"})
