"""The public test doubles in `agentkit.testing`."""

import pytest

from agentkit.config import ModelSpec
from agentkit.llm import Message
from agentkit.llm.anthropic_provider import AnthropicProvider
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.observability import Tracer
from agentkit.testing import (
    FakeLangfuse,
    RecordingCreate,
    anthropic_response,
    fake_anthropic_client,
    fake_openai_client,
    openai_response,
)


def test_recording_create_records_and_replays_in_order() -> None:
    create = RecordingCreate("a", "b")
    assert (create(x=1), create(x=2)) == ("a", "b")
    assert create.calls == [{"x": 1}, {"x": 2}]


def test_recording_create_raises_queued_exceptions() -> None:
    create = RecordingCreate(TimeoutError("slow"))
    with pytest.raises(TimeoutError, match="slow"):
        create()


def test_recording_create_reports_unexpected_calls() -> None:
    create = RecordingCreate("only")
    create()
    with pytest.raises(AssertionError, match="Unexpected call #2"):
        create()


def test_fake_clients_drive_real_providers() -> None:
    openai_client = fake_openai_client(openai_response("hi from openai"))
    anthropic_client = fake_anthropic_client(anthropic_response("hi from claude"))
    gpt = OpenAIProvider(ModelSpec(provider="openai", model="m"), client=openai_client)
    claude = AnthropicProvider(ModelSpec(provider="anthropic", model="c"), client=anthropic_client)

    assert gpt.complete([Message.user("q")]).content == "hi from openai"
    assert claude.complete([Message.user("q")]).content == "hi from claude"
    assert openai_client.responses.create.calls[0]["model"] == "m"
    assert anthropic_client.messages.create.calls[0]["model"] == "c"


def test_fake_langfuse_records_observations_scores_and_flush() -> None:
    langfuse = FakeLangfuse()
    tracer = Tracer(langfuse)
    with tracer.observe("step", input="x") as obs:
        obs.update(output="y")
    tracer.score("quality", 1.0)
    tracer.flush()

    (recorded,) = langfuse.observations
    assert recorded.start_kwargs["name"] == "step"
    assert recorded.updates == [{"output": "y"}]
    assert langfuse.scores[0]["name"] == "quality"
    assert langfuse.flushed
    assert tracer.current_trace_id() == "trace-123"
