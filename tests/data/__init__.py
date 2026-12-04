"""Test data: an example routing profile and prompt files."""

from pathlib import Path

DATA_DIR = Path(__file__).parent
PROFILE = DATA_DIR / "profile.yaml"
PROMPTS_DIR = DATA_DIR / "prompts"
ROLES = ("writer", "critic", "summarizer")
