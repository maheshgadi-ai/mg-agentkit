"""Enforce the library's layering, and that it never depends on an app."""

import ast
import sys
from pathlib import Path

import agentkit

SRC = Path(__file__).resolve().parents[1] / "src" / "agentkit"

# Higher layers may import lower ones; same-rank packages may not import each other.
LAYER = {
    "config": 0,
    "prompts": 0,
    "observability": 1,
    "llm": 2,
    "tools": 2,
    "agents": 3,
    "testing": 4,  # test doubles for apps; nothing in the library may import it
}

# The only third-party packages the library may import (pyproject `dependencies`).
THIRD_PARTY = {"anthropic", "langfuse", "openai", "pydantic", "pydantic_settings", "yaml"}


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0].removesuffix(".py")


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
    return found


def _sources() -> list[Path]:
    return [p for p in SRC.rglob("*.py") if p.relative_to(SRC) != Path("__init__.py")]


def test_every_module_has_a_layer() -> None:
    assert {_module_name(p) for p in _sources()} == set(LAYER)


def test_imports_only_flow_downward() -> None:
    bad = []
    for path in _sources():
        src = _module_name(path)
        for module in _imports(path):
            parts = module.split(".")
            if parts[0] != "agentkit" or len(parts) < 2 or parts[1] == src:
                continue
            if LAYER[parts[1]] >= LAYER[src]:
                bad.append(f"{path.relative_to(SRC)} imports {module}")
    assert bad == []


def test_only_stdlib_and_declared_dependencies_imported() -> None:
    """No app package (or any undeclared dependency) may leak into the library."""
    allowed = set(sys.stdlib_module_names) | THIRD_PARTY | {"agentkit", "__future__"}
    bad = {
        f"{p.relative_to(SRC)}: {m}"
        for p in SRC.rglob("*.py")
        for m in _imports(p)
        if m.split(".")[0] not in allowed
    }
    assert bad == set()


def test_tools_never_import_llm() -> None:
    for path in (SRC / "tools").rglob("*.py"):
        assert not any(m.startswith("agentkit.llm") for m in _imports(path)), path


def test_no_routing_profile_shipped() -> None:
    """Profiles and roles belong to apps; the library ships only model facts."""
    yamls = {p.name for p in SRC.rglob("*.yaml")}
    assert yamls == {"model_catalog.yaml", "deprecated_models.yaml", "image_models.yaml"}


def test_modules_stay_small() -> None:
    long = [
        str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if len(p.read_text().splitlines()) > 300
    ]
    assert long == []


def test_version() -> None:
    assert agentkit.__version__ == "0.3.1"
