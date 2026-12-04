"""Load prompt files that an app ships, from a package or a directory."""

from __future__ import annotations

from importlib import resources
from pathlib import Path


def load_prompt(name: str, *, package: str | None = None, directory: Path | None = None) -> str:
    """Return the stripped text of prompt file `name` (".md" is added if no suffix).

    Give exactly one source: `package` (an importable package, e.g. "myapp.prompts",
    read with importlib.resources so it works from an installed wheel) or `directory`.

    Raises:
        ValueError: If not exactly one source is given.
        FileNotFoundError: If the prompt file doesn't exist.
    """
    if (package is None) == (directory is None):
        raise ValueError("Pass exactly one of `package` or `directory`")
    filename = name if Path(name).suffix else f"{name}.md"
    if directory is not None:
        path = Path(directory) / filename
        if not path.is_file():
            raise FileNotFoundError(f"No prompt file {filename} in {directory}")
        return path.read_text(encoding="utf-8").strip()
    resource = resources.files(package).joinpath(filename)
    if not resource.is_file():
        raise FileNotFoundError(f"No prompt file {filename} in package {package}")
    return resource.read_text(encoding="utf-8").strip()
