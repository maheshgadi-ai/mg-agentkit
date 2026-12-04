"""The routing profile the live smoke tests use, loaded the way a real app loads one.

It is written to a YAML file and read with `load_models_config()`, so the packaged
catalog (prices, capabilities) and deprecation list are merged in. Building a
`ModelsConfig` directly would skip that merge, leave every model unpriced, and make
the budget cap refuse each call. This module has no `live` marker:
`tests/live/test_profile.py` checks the profile offline.
"""

from __future__ import annotations

from pathlib import Path

from agentkit.config import ModelsConfig, load_models_config

ROLES = ("vision_openai", "vision_anthropic")
CAP_USD = 0.50

PROFILE_YAML = """\
default:
  provider: openai
  model: gpt-6-luna
  reasoning_effort: low

roles:
  vision_openai:
    provider: openai
    model: gpt-6-luna
  vision_anthropic:
    provider: anthropic
    model: claude-haiku-5-5
    reasoning_effort: low
"""


def load_live_models(directory: Path) -> ModelsConfig:
    """Write the live profile into `directory` and load it with the packaged catalog."""
    path = directory / "live_models.yaml"
    path.write_text(PROFILE_YAML, encoding="utf-8")
    return load_models_config(path, roles=ROLES)
