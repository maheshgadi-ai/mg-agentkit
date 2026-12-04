"""Offline checks of the live smoke tests' configuration. These run in CI, with no API calls.

The live tests run under a budget cap, and a call to a model with no price is refused.
Checking that here makes a misconfigured live profile fail in CI rather than in a paid run.
"""

from agentkit.config import Settings, load_image_config
from agentkit.llm import ModelRouter
from agentkit.testing import fake_anthropic_client, fake_openai_client
from tests.live.profile import CAP_USD, ROLES, load_live_models


def test_every_live_role_resolves_to_a_priced_model(tmp_path) -> None:
    models = load_live_models(tmp_path)
    for role in ("default", *ROLES):
        spec = models.resolve(role, Settings())
        assert models.price_for(spec.model).known, f"{role} -> {spec.label} has no price"
        assert models.capabilities_for(spec.model) is not None, f"{spec.label} is not in catalog"


def test_live_router_providers_can_run_under_the_cap(tmp_path) -> None:
    """The providers the live tests get carry the price and budget the cap needs."""
    clients = {"openai": fake_openai_client(), "anthropic": fake_anthropic_client()}
    router = ModelRouter(
        Settings(),
        load_live_models(tmp_path),
        roles=ROLES,
        max_cost_usd=CAP_USD,
        client_factory=clients.__getitem__,
    )
    for role in ROLES:
        provider = router.for_role(role)
        assert provider.pricing.known
        assert provider.budget is router.budget


def test_live_image_model_is_priced() -> None:
    assert load_image_config().pricing is not None
