"""The budget cap: holds, refusals, and how chat calls use it."""

import threading

import pytest

from agentkit.config import ModelSpec, Pricing
from agentkit.llm import BudgetCap, BudgetExceeded, ImageInput, Message, RunUsage, Usage
from agentkit.llm.anthropic_provider import AnthropicProvider
from agentkit.llm.base import CHARS_PER_TOKEN_FLOOR
from agentkit.llm.openai_provider import OpenAIProvider
from agentkit.testing import (
    anthropic_response,
    fake_anthropic_client,
    fake_openai_client,
    openai_response,
)


def test_cap_must_be_positive() -> None:
    with pytest.raises(ValueError):
        BudgetCap(0)


def test_reserve_refuses_what_cannot_fit() -> None:
    usage = RunUsage()
    cap = BudgetCap(1.0, usage)
    usage.record(Usage(), 0.7)
    cap.charge(0.1)
    assert cap.spent_usd == pytest.approx(0.8)
    assert cap.other_usd == pytest.approx(0.1)
    assert cap.remaining_usd == pytest.approx(0.2)
    with pytest.raises(BudgetExceeded, match=r"\$1.00"):
        cap.reserve(0.3)
    cap.reserve(0.2)
    cap.release(0.2)


def test_reserve_waits_for_calls_in_flight() -> None:
    usage = RunUsage()
    cap = BudgetCap(1.0, usage)
    cap.reserve(0.8)  # a call in flight
    done = threading.Event()

    def second_call() -> None:
        cap.reserve(0.5)  # fits only once the first call settles below its hold
        done.set()

    worker = threading.Thread(target=second_call)
    worker.start()
    assert not done.wait(0.1)
    usage.record(Usage(), 0.3)  # the first call really cost 0.3
    cap.release(0.8)
    worker.join(2)
    assert done.is_set()


def test_reserve_refuses_once_in_flight_calls_cannot_make_room() -> None:
    usage = RunUsage()
    cap = BudgetCap(1.0, usage)
    cap.reserve(0.8)
    errors: list[Exception] = []

    def second_call() -> None:
        try:
            cap.reserve(0.5)
        except BudgetExceeded as exc:
            errors.append(exc)

    worker = threading.Thread(target=second_call)
    worker.start()
    usage.record(Usage(), 0.8)  # the first call spent everything it held
    cap.release(0.8)
    worker.join(2)
    assert len(errors) == 1


PRICED = Pricing(input_per_mtok=1.0, output_per_mtok=2.0)


def test_provider_holds_then_releases_and_records_real_cost() -> None:
    usage = RunUsage()
    cap = BudgetCap(1.0, usage)
    provider = OpenAIProvider(
        ModelSpec(provider="openai", model="m", max_tokens=1000),
        client=fake_openai_client(openai_response(input_tokens=100, output_tokens=10)),
        usage=usage,
        pricing=PRICED,
        budget=cap,
    )
    provider.complete([Message.user("hi")])
    assert cap.spent_usd == pytest.approx((100 + 20) / 1e6)
    assert cap._holds == 0 and cap._held_usd == 0


def test_provider_refuses_a_call_that_could_pass_the_cap() -> None:
    client = fake_openai_client()
    provider = OpenAIProvider(
        ModelSpec(provider="openai", model="m", max_tokens=100_000),
        client=client,
        pricing=PRICED,
        budget=BudgetCap(0.1),  # 100k output tokens could cost $0.20
    )
    with pytest.raises(BudgetExceeded):
        provider.complete([Message.user("hi")])
    assert client.responses.create.calls == []


def test_provider_without_price_cannot_run_under_a_cap() -> None:
    provider = OpenAIProvider(
        ModelSpec(provider="openai", model="m"),
        client=fake_openai_client(),
        budget=BudgetCap(10),
    )
    with pytest.raises(BudgetExceeded, match="no configured price"):
        provider.complete([Message.user("hi")])


def test_hold_is_released_when_the_call_fails() -> None:
    cap = BudgetCap(1.0)
    provider = OpenAIProvider(
        ModelSpec(provider="openai", model="m"),
        client=fake_openai_client(RuntimeError("boom")),
        pricing=PRICED,
        budget=cap,
    )
    with pytest.raises(RuntimeError):
        provider.complete([Message.user("hi")])
    assert cap._holds == 0


class CapturingCap(BudgetCap):
    def __init__(self) -> None:
        super().__init__(100.0)
        self.holds: list[float] = []

    def reserve(self, amount_usd: float) -> None:
        self.holds.append(amount_usd)
        super().reserve(amount_usd)


@pytest.mark.parametrize(
    ("provider_cls", "client", "per_image"),
    [
        (OpenAIProvider, lambda: fake_openai_client(openai_response()), 30_000),
        (AnthropicProvider, lambda: fake_anthropic_client(anthropic_response()), 4_784),
    ],
)
def test_images_are_held_at_the_provider_ceiling_not_their_base64_size(
    provider_cls, client, per_image
) -> None:
    """A large base64 payload must not inflate the hold; the per-image ceiling is used."""
    price = Pricing(input_per_mtok=1.0, output_per_mtok=1.0)
    holds = {}
    for images in (0, 2):
        cap = CapturingCap()
        provider = provider_cls(
            ModelSpec(provider=provider_cls.name, model="m", max_tokens=10),
            client=client(),
            pricing=price,
            budget=cap,
        )
        big = ImageInput(media_type="image/png", data="A" * 3_000_000)
        provider.complete([Message.user("hi", [big] * images)])
        holds[images] = cap.holds[0]
    # The images add their token ceiling plus a little JSON; not 6M chars / 3.
    extra_tokens = (holds[2] - holds[0]) * 1e6
    assert 2 * per_image - 1e-6 <= extra_tokens < 2 * per_image + 200 / CHARS_PER_TOKEN_FLOOR
