import os
import json
import functools
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # .../eaf-back
MODELS_DIR = BASE_DIR / "models"
MODEL_FILES = {
    "melting_wattage": os.getenv(
        "MODEL_MELTING_PATH", str(MODELS_DIR / "xgb_gmm_melting_wattage_tmp.pkl")
    ),
    "refining_wattage": os.getenv(
        "MODEL_REFINING_PATH", str(MODELS_DIR / "xgb_gmm_refining_wattage_tmp.pkl")
    ),
    "wattage_tmp": (
        os.getenv("MODEL_TOTAL_PATH")
        or os.getenv("MODEL_WATTAGE_TMP_PATH")
        or str(MODELS_DIR / "xgb_gmm_wattage_tmp.pkl")
    ),
    "tot_result1": (
        os.getenv("MODEL_TOT_RESULT1_PATH")
        or os.getenv("MODEL_TOT_RESULT_PATH")
        or str(MODELS_DIR / "xgb_gmm_tot_result1.pkl")
    ),
}
DEFAULT_TARGETS = ["melting_wattage", "refining_wattage"]
OPTIONAL_TARGETS = ["tot_result1"]
DERIVED_TARGETS = {"wattage_tmp"}
DEFAULT_CONTROLLABLE_FEATURES = [
    "oxygen_len_p8",
    "coal_stain_p8",
    "coal_gsk_p8",
    "precipitator_gun_p8",
    "oxygen_len_p5",
    "oxygen_bu_p5",
    "small_lump",
    "coal_stain_p5",
    "coal_gsk_p5",
    "Briquette_HP1",
    "Weight_Sum",
]
DEFAULT_CONTROLLABLE_FILES = [
    MODELS_DIR / "controllable_features.json",
    MODELS_DIR / "control_vars_stats.json",
]

def _extract_targets(obj):
    if isinstance(obj, dict):
        targets = obj.get("targets")
        if targets:
            return list(targets)
    return None

def _extract_features(obj):
    if isinstance(obj, dict):
        feats = obj.get("features") or obj.get("feature_names")
        if feats is not None:
            return list(feats)
    feats = getattr(obj, "feature_names_in_", None)
    if feats is not None:
        return list(feats)
    try:
        return list(obj.get_booster().feature_names)
    except Exception:
        return None

def _resolve_features(obj):
    feats = _extract_features(obj)
    if feats is None and isinstance(obj, dict) and isinstance(obj.get("model"), object):
        feats = _extract_features(obj.get("model"))
    return feats

def _merge_features(feature_lists: list[list[str] | None]) -> list[str]:
    merged: list[str] = []
    seen = set()
    for feats in feature_lists:
        if not feats:
            continue
        for f in feats:
            if f not in seen:
                seen.add(f)
                merged.append(f)
    return merged


def _resolve_default_targets() -> list[str]:
    targets = list(DEFAULT_TARGETS)
    for target in OPTIONAL_TARGETS:
        path = MODEL_FILES.get(target)
        if not path:
            continue
        if Path(path).exists():
            targets.append(target)
    return targets


def _parse_controllable_features(raw: object) -> list[str]:
    source = raw
    if isinstance(raw, dict):
        for key in (
            "controllable_features",
            "tunable_features",
            "search_features",
            "features",
            "params",
        ):
            value = raw.get(key)
            if isinstance(value, list):
                source = value
                break
    if not isinstance(source, list):
        return []

    names: list[str] = []
    seen: set[str] = set()
    for item in source:
        name = None
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            raw_name = item.get("name") or item.get("key") or item.get("feature")
            if isinstance(raw_name, str):
                name = raw_name.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names

@functools.lru_cache(maxsize=1)
def _get_bundle():
    bundle_path = os.getenv("MODEL_BUNDLE_PATH")
    env_targets = os.getenv("MODEL_TARGETS")
    if env_targets:
        targets = [t.strip() for t in env_targets.split(",") if t.strip()]
    else:
        targets = _resolve_default_targets()
    targets = [t for t in targets if t not in DERIVED_TARGETS]
    models = {}
    features_map = {}

    if bundle_path:
        path = Path(bundle_path)
        if not path.exists():
            raise RuntimeError(f"Missing model bundle file: {bundle_path}")

        obj = joblib.load(path)
        file_targets = _extract_targets(obj)
        if env_targets:
            targets = [t.strip() for t in env_targets.split(",") if t.strip()]
        elif file_targets:
            targets = list(file_targets)
        targets = [t for t in targets if t not in DERIVED_TARGETS]

        if file_targets:
            missing = [t for t in targets if t not in file_targets]
            if missing:
                raise RuntimeError(
                    f"Targets not found in model bundle {bundle_path}: {missing}"
                )

        feats = _resolve_features(obj)
        for t in targets:
            models[t] = obj
            features_map[t] = feats
    else:
        loaded_by_path = {}

        for t in targets:
            if t not in MODEL_FILES:
                raise RuntimeError(f"Unknown target in MODEL_TARGETS: {t}")

            path = MODEL_FILES[t]
            if not Path(path).exists():
                raise RuntimeError(f"Missing model file for target={t}: {path}")

            if path in loaded_by_path:
                obj = loaded_by_path[path]
            else:
                obj = joblib.load(path)
                loaded_by_path[path] = obj

            file_targets = _extract_targets(obj)
            if file_targets and t not in file_targets:
                if len(file_targets) > 1:
                    raise RuntimeError(
                        f"Target {t} not found in model bundle: {path}"
                    )

            models[t] = obj
            feats = _resolve_features(obj)
            features_map[t] = feats

    all_feats = _merge_features([f for f in features_map.values() if f])
    if not all_feats:
        env_features = os.getenv("MODEL_FEATURES")
        if env_features:
            all_feats = [f.strip() for f in env_features.split(",") if f.strip()]
        else:
            raise RuntimeError("Model features not found in any model. Set MODEL_FEATURES or save features in model bundles.")

    return models, list(all_feats), targets, features_map

def get_models():
    return _get_bundle()[0]

def get_features():
    return _get_bundle()[1]

def get_targets():
    return _get_bundle()[2]

def get_features_map():
    return _get_bundle()[3]


@functools.lru_cache(maxsize=1)
def get_controllable_features() -> list[str]:
    configured = os.getenv("CONTROLLABLE_FEATURES_PATH")
    if configured:
        candidate_paths = [Path(configured)]
    else:
        candidate_paths = list(DEFAULT_CONTROLLABLE_FILES)

    merged: list[str] = []
    seen: set[str] = set()
    for path in candidate_paths:
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            parsed = _parse_controllable_features(raw)
            for name in parsed:
                if name in seen:
                    continue
                seen.add(name)
                merged.append(name)
        except Exception:
            continue

    if merged:
        return merged

    return list(DEFAULT_CONTROLLABLE_FEATURES)
