from __future__ import annotations

from typing import Iterable, Mapping

DISALLOWED_ALIAS_KEYS = ("coal_gsk", "coal_stain")

# Aliases are disabled to keep stage-specific features (e.g. p3/p5/p8) independent.
_ALIAS_PREFIXES: tuple[str, ...] = ()


def build_alias_map(feature_names: Iterable[str]) -> dict[str, list[str]]:
    names = list(feature_names)
    alias_map: dict[str, list[str]] = {}
    for alias in _ALIAS_PREFIXES:
        prefix = f"{alias}_"
        matches = [name for name in names if name.startswith(prefix)]
        if matches:
            alias_map[alias] = matches
    return alias_map


def apply_alias_values(
    features: dict[str, float],
    alias_map: dict[str, list[str]],
) -> dict[str, float]:
    expanded = dict(features)
    for alias, targets in alias_map.items():
        if alias not in expanded:
            continue
        value = float(expanded[alias])
        for target in targets:
            expanded[target] = value
    return expanded


def align_alias_targets(
    features: dict[str, float],
    alias_map: dict[str, list[str]],
    active_aliases: set[str] | None = None,
) -> dict[str, float]:
    expanded = dict(features)
    for alias, targets in alias_map.items():
        if active_aliases is not None and alias not in active_aliases:
            continue
        if alias in expanded:
            value = float(expanded[alias])
        else:
            value = None
            for target in targets:
                if target in expanded:
                    value = float(expanded[target])
                    break
        if value is None:
            continue
        expanded[alias] = value
        for target in targets:
            expanded[target] = value
    return expanded


def find_disallowed_aliases(payload: Mapping[str, object]) -> list[str]:
    return [key for key in DISALLOWED_ALIAS_KEYS if key in payload]
