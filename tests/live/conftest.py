"""Live smoke tests: real API calls, run only with `pytest -m live`.

The root conftest strips API keys from the environment for every test, so the keys are
captured here at import time (from the environment or the repo's `.env`) and put back
only for live tests. A test whose key is missing is skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentkit.config import Settings

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
_CAPTURED = {k: os.environ[k] for k in KEYS if os.environ.get(k)}


@pytest.fixture
def live_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings with the real API keys, from the environment or the repo's `.env`."""
    for name, value in _CAPTURED.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=ROOT / ".env")  # type: ignore[call-arg]


def require_key(settings: Settings, provider: str) -> None:
    """Skip the test when the provider's API key is not configured."""
    if not settings.api_key(provider):  # type: ignore[arg-type]
        pytest.skip(f"{provider.upper()}_API_KEY not set")
