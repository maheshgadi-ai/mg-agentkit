import pytest

from agentkit.config import Pricing
from agentkit.llm import RunUsage, Usage
from agentkit.llm.pricing import cost_of


def test_cost_of() -> None:
    pricing = Pricing(input_per_mtok=1.0, output_per_mtok=4.0)
    assert cost_of(Usage(input_tokens=2_000_000, output_tokens=500_000), pricing) == (2.0, 2.0)
    assert cost_of(Usage(input_tokens=10, output_tokens=10), Pricing()) == (0.0, 0.0)


def test_run_usage_totals_and_breakdown() -> None:
    run = RunUsage()
    run.record(Usage(input_tokens=100, output_tokens=50), 0.5, role="critic")
    run.record(Usage(input_tokens=10, output_tokens=5), 0.1, role="judge")
    run.record(Usage(input_tokens=1, output_tokens=1), role="critic")

    assert (run.calls, run.total_tokens) == (3, 167)
    assert run.cost_usd == 0.6
    assert run.by_role["critic"].calls == 2
    assert run.by_role["judge"].cost_usd == 0.1


def test_cache_reads_and_writes_use_their_own_prices() -> None:
    pricing = Pricing(
        input_per_mtok=2.0, output_per_mtok=10.0, cache_read_per_mtok=0.1, cache_write_per_mtok=2.5
    )
    usage = Usage(
        input_tokens=1_000_000,
        cache_read_tokens=600_000,
        cache_write_tokens=100_000,
        output_tokens=0,
    )
    assert usage.uncached_input_tokens == 300_000
    input_cost, _ = cost_of(usage, pricing)
    assert input_cost == pytest.approx(0.3 * 2.0 + 0.6 * 0.1 + 0.1 * 2.5)


def test_unpriced_cache_tokens_cost_full_input() -> None:
    usage = Usage(input_tokens=1_000_000, cache_read_tokens=500_000, cache_write_tokens=500_000)
    assert cost_of(usage, Pricing(input_per_mtok=2.0, output_per_mtok=1.0))[0] == 2.0


def test_image_calls_count_in_run_totals_but_not_roles() -> None:
    run = RunUsage()
    run.record(Usage(input_tokens=100, output_tokens=10), 0.01, role="critic", input_images=2)
    run.record_image(Usage(input_tokens=50, output_tokens=1000), 0.03, input_images=1)

    assert run.calls == 2
    assert run.cost_usd == pytest.approx(0.04)
    assert run.input_images == 3
    assert set(run.by_role) == {"critic"}
    assert run.by_role["critic"].input_images == 2
    assert (run.images.calls, run.images.cost_usd) == (1, 0.03)
