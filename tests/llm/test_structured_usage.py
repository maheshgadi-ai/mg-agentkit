"""structured_with_usage(): the output plus that one call's usage and cost."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from agentkit.config import ModelSpec, Pricing
from agentkit.llm import (
    BudgetCap,
    Message,
    RunUsage,
    StructuredOutputError,
    StructuredResult,
    Usage,
)
from agentkit.llm.anthropic_provider import AnthropicProvider
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.testing import (
    anthropic_response,
    fake_anthropic_client,
    fake_openai_client,
    openai_response,
)

PRICING = Pricing(input_per_mtok=2.0, output_per_mtok=10.0, cache_read_per_mtok=0.5)


class Plan(BaseModel):
    steps: list[str]


class Count(BaseModel):
    n: int


def openai(*responses, **kwargs) -> OpenAIProvider:
    spec = ModelSpec(provider="openai", model="test-model")
    return OpenAIProvider(spec, client=fake_openai_client(*responses), **kwargs)


def anthropic(*responses, **kwargs) -> AnthropicProvider:
    spec = ModelSpec(provider="anthropic", model="test-model")
    return AnthropicProvider(spec, client=fake_anthropic_client(*responses), **kwargs)


def test_openai_returns_output_usage_and_cost() -> None:
    usage = RunUsage()
    provider = openai(
        openai_response(
            None,
            tool_calls=[("c1", "submit_plan", '{"steps": ["a"]}')],
            input_tokens=1_000,
            output_tokens=200,
            reasoning_tokens=50,
            cached_tokens=400,
        ),
        pricing=PRICING,
        usage=usage,
    )
    result = provider.structured_with_usage([Message.user("plan it")], Plan)

    assert isinstance(result, StructuredResult)
    assert result.output == Plan(steps=["a"])
    assert result.usage == Usage(
        input_tokens=1_000, output_tokens=200, reasoning_tokens=50, cache_read_tokens=400
    )
    # 600 uncached at $2, 400 cached at $0.50, 200 output at $10 (per million)
    assert result.cost_usd == pytest.approx((600 * 2 + 400 * 0.5 + 200 * 10) / 1e6)
    assert result.model == "test-model"
    assert usage.calls == 1
    assert usage.cost_usd == pytest.approx(result.cost_usd)


def test_anthropic_returns_output_usage_and_cost() -> None:
    provider = anthropic(
        anthropic_response('{"n": 3}', input_tokens=100, output_tokens=20), pricing=PRICING
    )
    output, usage, cost_usd, model = provider.structured_with_usage([Message.user("count")], Count)

    assert output == Count(n=3)
    assert (usage.input_tokens, usage.output_tokens) == (100, 20)
    assert cost_usd == pytest.approx((100 * 2 + 20 * 10) / 1e6)
    assert model == "test-model"


def test_cost_is_zero_without_pricing() -> None:
    provider = anthropic(anthropic_response('{"n": 1}'))
    result = provider.structured_with_usage([Message.user("count")], Count)
    assert result.cost_usd == 0.0
    assert result.usage.total_tokens == 15


def test_structured_still_returns_only_the_output() -> None:
    provider = anthropic(anthropic_response('{"n": 2}'), pricing=PRICING)
    assert provider.structured([Message.user("count")], Count) == Count(n=2)


def test_errors_are_unchanged_and_the_call_is_still_counted() -> None:
    usage = RunUsage()
    provider = anthropic(anthropic_response("not json"), pricing=PRICING, usage=usage)
    with pytest.raises(StructuredOutputError, match="Invalid Count"):
        provider.structured_with_usage([Message.user("count")], Count)
    assert usage.calls == 1


def test_works_under_a_budget_cap() -> None:
    usage = RunUsage()
    budget = BudgetCap(1.0, usage)
    provider = anthropic(
        anthropic_response('{"n": 1}'), pricing=PRICING, usage=usage, budget=budget
    )
    result = provider.structured_with_usage([Message.user("count")], Count)
    assert result.cost_usd > 0
    assert budget.remaining_usd == pytest.approx(1.0 - result.cost_usd)


class SizedByPrompt:
    """Thread-safe fake `messages.create`: reply n and use n*100 input tokens for prompt n.

    Every call waits at a barrier, so all calls are in flight at the same time.
    """

    def __init__(self, parties: int) -> None:
        self.barrier = threading.Barrier(parties, timeout=10)

    def __call__(self, **kwargs):
        n = int(kwargs["messages"][-1]["content"][-1]["text"])
        self.barrier.wait()
        return anthropic_response(f'{{"n": {n}}}', input_tokens=n * 100, output_tokens=n)


def test_concurrent_calls_each_get_their_own_usage_and_cost() -> None:
    calls = 8
    usage = RunUsage()
    spec = ModelSpec(provider="anthropic", model="test-model")
    client = NS(messages=NS(create=SizedByPrompt(calls)))
    provider = AnthropicProvider(spec, client=client, pricing=PRICING, usage=usage)

    with ThreadPoolExecutor(max_workers=calls) as pool:
        results = list(
            pool.map(
                lambda n: provider.structured_with_usage([Message.user(str(n))], Count),
                range(1, calls + 1),
            )
        )

    for n, result in enumerate(results, start=1):
        assert result.output == Count(n=n)
        assert result.usage.input_tokens == n * 100
        assert result.usage.output_tokens == n
        assert result.cost_usd == pytest.approx((n * 100 * 2 + n * 10) / 1e6)
    assert usage.calls == calls
    assert usage.cost_usd == pytest.approx(sum(r.cost_usd for r in results))


def test_still_goes_through_complete_so_overrides_apply() -> None:
    seen: list[str] = []

    class Wrapped(AnthropicProvider):
        def complete(self, messages, **kwargs):
            seen.append(kwargs["trace_name"])
            return super().complete(messages, **kwargs)

    spec = ModelSpec(provider="anthropic", model="test-model")
    provider = Wrapped(spec, client=fake_anthropic_client(anthropic_response('{"n": 1}')))
    provider.structured_with_usage([Message.user("count")], Count)
    assert seen == ["llm.structured.Count"]
