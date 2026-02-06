from __future__ import annotations

from typing import Iterable

_ALIAS_PREFIXES = ("coal_gsk", "coal_stain")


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
