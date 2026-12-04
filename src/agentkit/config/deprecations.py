"""Deprecation guard: find deprecated model IDs referenced anywhere in a config file.

`load_models_config` already rejects a profile that routes a role to a deprecated
model. This module also catches deprecated IDs in a profile's `capabilities` and
`pricing` overrides, so an app's test suite can fail as soon as a provider's
deprecations page (mirrored in `deprecated_models.yaml`) catches up with its config.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from agentkit.config.models import DEPRECATIONS_PATH, Deprecation


def load_deprecations(path: Path = DEPRECATIONS_PATH) -> dict[str, Deprecation]:
    """Return the deprecated models, keyed by model ID."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        model: Deprecation.model_validate(entry)
        for model, entry in (data.get("deprecated") or {}).items()
    }


def referenced_models(path: Path) -> set[str]:
    """Every model ID a profile or catalog file mentions: routing entries and catalog keys.

    Image model files are covered too: their `models` keys and `default_model`.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = set(data.get("capabilities") or {}) | set(data.get("pricing") or {})
    models |= set(data.get("models") or {})
    if isinstance(data.get("default_model"), str):
        models.add(data["default_model"])
    if isinstance(data.get("default"), dict) and "model" in data["default"]:
        models.add(data["default"]["model"])
    models |= {spec["model"] for spec in (data.get("roles") or {}).values() if "model" in spec}
    return models


def deprecated_references(path: Path) -> dict[str, Deprecation]:
    """Return the deprecated models `path` references (empty when the file is clean)."""
    deprecated = load_deprecations()
    return {m: deprecated[m] for m in sorted(referenced_models(path)) if m in deprecated}
