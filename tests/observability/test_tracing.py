import pytest

from agentkit.config import ModelSpec, Pricing, Settings
from agentkit.llm import Message
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.observability import Tracer, build_tracer
from agentkit.testing import FakeLangfuse, fake_openai_client, openai_response


def test_disabled_tracer_is_noop() -> None:
    tracer = Tracer()
    with tracer.observe("step", input={"a": 1}) as obs:
        obs.update(output="x")
    tracer.score("relevance", 4)
    tracer.flush()
    assert not tracer.enabled
    assert tracer.current_trace_id() is None


def test_build_tracer_without_keys_is_disabled() -> None:
    tracer = build_tracer(Settings(), app_name="demoapp")
    assert not tracer.enabled
    assert tracer.app_name == "demoapp"


@pytest.mark.parametrize("name", ["", "  "])
def test_build_tracer_requires_app_name(name: str) -> None:
    with pytest.raises(ValueError, match="app_name"):
        build_tracer(Settings(), app_name=name)


def test_build_tracer_with_keys_is_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    seen: dict = {}

    def fake_langfuse(**kwargs):
        seen.update(kwargs)
        return FakeLangfuse()

    monkeypatch.setattr("langfuse.Langfuse", fake_langfuse)
    tracer = build_tracer(Settings(), app_name="demoapp")
    assert tracer.enabled
    assert seen["public_key"] == "pk-test"
    assert seen["base_url"] == "https://cloud.langfuse.com"


def test_observe_records_and_marks_errors() -> None:
    client = FakeLangfuse()
    tracer = Tracer(client)

    with tracer.observe("writer", as_type="agent", input="q") as obs:
        obs.update(output="plan")
    with pytest.raises(ValueError), tracer.observe("summarizer"):
        raise ValueError("bad step")

    writer, summarizer = client.observations
    assert writer.start_kwargs == {"name": "writer", "as_type": "agent", "input": "q"}
    assert writer.updates == [{"output": "plan"}]
    assert summarizer.updates[0]["level"] == "ERROR"


def test_scores_and_flush() -> None:
    client = FakeLangfuse()
    tracer = Tracer(client)
    tracer.score("groundedness", 5)
    tracer.score("relevance", 4, trace_id="abc", comment="good")
    tracer.flush()

    assert client.scores[0] == {"name": "groundedness", "value": 5, "comment": None}
    assert client.scores[1]["trace_id"] == "abc"
    assert client.flushed


def test_broken_client_never_breaks_app() -> None:
    class Broken:
        def start_as_current_observation(self, **_):
            raise RuntimeError("langfuse down")

        def score_current_trace(self, **_):
            raise RuntimeError("langfuse down")

        def flush(self):
            raise RuntimeError("langfuse down")

    tracer = Tracer(Broken())
    with tracer.observe("step") as obs:
        obs.update(output="still fine")
    tracer.score("x", 1)
    tracer.flush()


SPEC = ModelSpec(provider="openai", model="test-model")


def test_llm_call_emits_generation_with_role_usage_and_cost() -> None:
    client = FakeLangfuse()
    provider = OpenAIProvider(
        SPEC,
        client=fake_openai_client(
            openai_response("ok", input_tokens=100, output_tokens=50, cached_tokens=40)
        ),
        role="critic",
        tracer=Tracer(client),
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0, cache_read_per_mtok=0.5),
    )
    provider.complete([Message.user("hi")], trace_name="critic.draft")

    (gen,) = client.observations
    assert gen.start_kwargs["name"] == "critic.draft"
    assert gen.start_kwargs["as_type"] == "generation"
    assert gen.start_kwargs["model"] == "test-model"
    meta = gen.start_kwargs["metadata"]
    assert (meta["role"], meta["provider"], meta["model"]) == ("critic", "openai", "test-model")
    update = gen.updates[0]
    # Langfuse sums usage_details, so "input" is only the uncached part.
    assert update["usage_details"] == {
        "input": 60,
        "input_cache_read": 40,
        "input_cache_creation": 0,
        "output": 50,
    }
    assert update["cost_details"]["total"] == pytest.approx((60 * 1 + 40 * 0.5 + 50 * 2) / 1e6)


def test_llm_call_omits_cost_when_pricing_unknown() -> None:
    client = FakeLangfuse()
    provider = OpenAIProvider(
        SPEC, client=fake_openai_client(openai_response()), tracer=Tracer(client)
    )
    provider.complete([Message.user("hi")])
    assert "cost_details" not in client.observations[0].updates[0]


class RecordingPropagate:
    """Stands in for langfuse.propagate_attributes and records call order."""

    def __init__(self, events: list) -> None:
        self.events = events

    def __call__(self, **attributes):
        from contextlib import contextmanager

        @contextmanager
        def ctx():
            self.events.append(("enter", attributes))
            yield
            self.events.append(("exit", None))

        return ctx()


def test_every_observation_carries_app_tag_and_metadata() -> None:
    """The app name given to the tracer, not a fixed one, tags every trace."""
    events: list = []
    client = FakeLangfuse()
    original = client.start_as_current_observation

    def start(**kwargs):
        events.append(("start", kwargs["name"]))
        return original(**kwargs)

    client.start_as_current_observation = start
    tracer = Tracer(client, propagate=RecordingPropagate(events), app_name="demoapp")
    with tracer.observe("pipeline", as_type="chain"), tracer.observe("step.validate"):
        pass

    attrs = {"tags": ["app:demoapp"], "metadata": {"app": "demoapp"}}
    assert events[:4] == [
        ("enter", attrs),
        ("start", "pipeline"),
        ("enter", attrs),
        ("start", "step.validate"),
    ]
    assert [e[0] for e in events].count("exit") == 2


def test_no_trace_attributes_without_app_name() -> None:
    events: list = []
    client = FakeLangfuse()
    with Tracer(client, propagate=RecordingPropagate(events)).observe("step"):
        pass
    assert events == []
    assert len(client.observations) == 1


def test_broken_propagate_never_breaks_tracing() -> None:
    def broken(**_):
        raise RuntimeError("no otel context")

    client = FakeLangfuse()
    with Tracer(client, propagate=broken, app_name="demoapp").observe("step") as obs:
        obs.update(output="fine")
    assert client.observations[0].updates == [{"output": "fine"}]


def test_build_tracer_wires_propagate_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    import langfuse

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setattr("langfuse.Langfuse", lambda **_: FakeLangfuse())
    tracer = build_tracer(Settings(), app_name="demoapp")
    assert tracer._propagate is langfuse.propagate_attributes
    assert tracer.trace_attributes == {"tags": ["app:demoapp"], "metadata": {"app": "demoapp"}}


def test_build_tracer_exports_only_langfuse_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spans other libraries emit in-process (e.g. provider SDKs) must not be exported."""
    import langfuse

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    seen: dict = {}

    def fake_langfuse(**kwargs):
        seen.update(kwargs)
        return FakeLangfuse()

    monkeypatch.setattr("langfuse.Langfuse", fake_langfuse)
    build_tracer(Settings(), app_name="demoapp", extra={"flush_at": 1})
    assert seen["should_export_span"] is langfuse.is_langfuse_span
    assert seen["flush_at"] == 1


def test_only_langfuse_spans_reach_the_exporter() -> None:
    """End to end with the real Langfuse client and an in-memory exporter."""
    from langfuse import Langfuse, is_langfuse_span
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://127.0.0.1:9",
        tracer_provider=provider,
        should_export_span=is_langfuse_span,
        span_exporter=exporter,
    )
    tracer = Tracer(client, app_name="demoapp")
    with tracer.observe("app.step"):
        provider.get_tracer("some.provider.sdk").start_span("sdk.request").end()
    client.flush()

    names = [span.name for span in exporter.get_finished_spans()]
    assert names == ["app.step"]
