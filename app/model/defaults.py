import json
import os
from pathlib import Path

_SCRAP_PREFIX = "scrap"


def is_scrap_feature(name: str) -> bool:
    return name.lower().startswith(_SCRAP_PREFIX)


def load_scrap_defaults() -> dict[str, float]:
    defaults: dict[str, float] = {}

    path = os.getenv("SCRAP_DEFAULTS_PATH")
    if path and Path(path).exists():
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                defaults.update({str(k): float(v) for k, v in raw.items()})
        except Exception:
            pass

    raw_env = os.getenv("SCRAP_DEFAULTS")
    if raw_env:
        raw_env = raw_env.strip()
        if raw_env.startswith("{"):
            try:
                raw = json.loads(raw_env)
                if isinstance(raw, dict):
                    defaults.update({str(k): float(v) for k, v in raw.items()})
            except Exception:
                pass
        else:
            for part in raw_env.split(","):
                part = part.strip()
                if not part or "=" not in part:
                    continue
                key, value = part.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                try:
                    defaults[key] = float(value)
                except ValueError:
                    continue

    return defaults


def apply_scrap_defaults(feature_names: list[str], features: dict) -> dict:
    merged = dict(features)
    if not feature_names:
        return merged

    defaults = load_scrap_defaults()
    raw_fallback = os.getenv("SCRAP_DEFAULT_VALUE", "0")
    try:
        fallback = float(raw_fallback)
    except ValueError:
        fallback = 0.0

    for name in feature_names:
        if is_scrap_feature(name) and name not in merged:
            merged[name] = float(defaults.get(name, fallback))

    return merged
