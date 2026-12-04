from pathlib import Path

import pytest

from agentkit.prompts import load_prompt
from tests.data import PROMPTS_DIR


def test_load_from_package_and_directory_agree() -> None:
    from_pkg = load_prompt("echo", package="tests.data.prompts")
    assert from_pkg == load_prompt("echo.md", directory=PROMPTS_DIR)
    assert from_pkg.startswith("You echo text back.")


def test_explicit_suffix_kept(tmp_path: Path) -> None:
    (tmp_path / "p.txt").write_text("plain\n")
    assert load_prompt("p.txt", directory=tmp_path) == "plain"


@pytest.mark.parametrize(
    "kwargs", [{"package": "tests.data.prompts"}, {"directory": PROMPTS_DIR}], ids=["pkg", "dir"]
)
def test_missing_prompt_raises(kwargs: dict) -> None:
    with pytest.raises(FileNotFoundError, match=r"nope\.md"):
        load_prompt("nope", **kwargs)


@pytest.mark.parametrize(
    "kwargs", [{}, {"package": "tests.data.prompts", "directory": PROMPTS_DIR}]
)
def test_exactly_one_source_required(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        load_prompt("echo", **kwargs)
