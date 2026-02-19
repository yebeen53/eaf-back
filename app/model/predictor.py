import os
import numpy as np
import pandas as pd
import xgboost as xgb

from app.model.loader import get_models, get_features, get_targets, get_features_map
from app.model.defaults import apply_scrap_defaults, is_scrap_feature


def _apply_device_config(model) -> None:
    device = os.getenv("XGB_DEVICE")
    if not device:
        return

    device = device.lower()
    gpu_id_raw = os.getenv("XGB_GPU_ID")
    try:
        gpu_id = int(gpu_id_raw) if gpu_id_raw is not None else None
    except ValueError:
        gpu_id = None

    try:
        if hasattr(model, "set_params"):
            params = {"device": device}
            if gpu_id is not None:
                params["gpu_id"] = gpu_id
            model.set_params(**params)
    except Exception:
        pass

    booster = model if isinstance(model, xgb.Booster) else None
    if booster is None and hasattr(model, "get_booster"):
        try:
            booster = model.get_booster()
        except Exception:
            booster = None

    if booster is None:
        return

    params = {"device": device}
    if gpu_id is not None:
        params["gpu_id"] = gpu_id
    if device in ("cuda", "gpu"):
        params.setdefault("predictor", "gpu_predictor")
    booster.set_param(params)

def _unwrap_model(obj):
    if isinstance(obj, dict):
        if obj.get("model") is not None:
            return obj["model"]
    return obj

def _select_output(pred, model_entry, target: str | None) -> float:
    arr = np.asarray(pred)
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 1:
        if arr.size == 1:
            return float(arr[0])
        targets = None
        if isinstance(model_entry, dict):
            targets = model_entry.get("targets")
        if target and targets and target in targets:
            return float(arr[targets.index(target)])
        return float(arr[0])
    return float(arr.reshape(-1)[0])

def _predict_with_model(
    model,
    feature_names: list[str],
    features: dict,
    target: str | None = None,
    target_info=None,
) -> float:
    _apply_device_config(model)

    if isinstance(model, xgb.Booster):
        values = [features[f] for f in feature_names]
        dm = xgb.DMatrix(np.array([values], dtype=float), feature_names=feature_names)
        pred = model.predict(dm)
        return _select_output(pred, target_info or model, target)

    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        values = [features[f] for f in feature_names]
        dm = xgb.DMatrix(np.array([values], dtype=float), feature_names=feature_names)
        pred = booster.predict(dm)
        return _select_output(pred, target_info or model, target)

    row = {f: features[f] for f in feature_names}
    X = pd.DataFrame([row], columns=feature_names)
    pred = model.predict(X)
    return _select_output(pred, target_info or model, target)

def _predict_single(model_entry, feature_names: list[str], features: dict, target: str | None = None) -> float:
    if isinstance(model_entry, dict) and "models" in model_entry and "gmm" in model_entry:
        gmm = model_entry["gmm"]
        models = model_entry["models"]
        values = [features[f] for f in feature_names]
        cluster = int(gmm.predict(np.array([values], dtype=float))[0])
        model = models.get(cluster)
        if model is None:
            model = models.get(min(models.keys()))
        return _predict_with_model(
            model,
            feature_names,
            features,
            target=target,
            target_info=model_entry,
        )

    model = _unwrap_model(model_entry)
    return _predict_with_model(model, feature_names, features, target=target, target_info=model_entry)


def _missing_features(required: list[str], features: dict) -> list[str]:
    return [f for f in required if f not in features and not is_scrap_feature(f)]


def _union_features(feature_sets: list[list[str] | None]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for feats in feature_sets:
        if not feats:
            continue
        for f in feats:
            if f not in seen:
                seen.add(f)
                merged.append(f)
    return merged


def predict(features: dict) -> dict[str, float]:
    all_features = get_features()
    targets = get_targets()
    features_map = get_features_map()
    models = get_models()

    base_targets = [t for t in targets if t in ("melting_wattage", "refining_wattage")]
    if len(base_targets) != 2:
        raise RuntimeError(
            "Required targets missing from model bundle: "
            f"expected melting_wattage/refining_wattage, got {targets}"
        )

    extra_targets = [t for t in targets if t not in ("melting_wattage", "refining_wattage", "wattage_tmp")]
    predict_targets = base_targets + extra_targets

    required_features = _union_features([features_map.get(t) for t in predict_targets]) or all_features
    missing = _missing_features(required_features, features)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    features = apply_scrap_defaults(all_features, features)

    y: dict[str, float] = {}
    for t in predict_targets:
        if t not in models:
            raise RuntimeError(f"Missing model file for target: {t}")
        target_features = features_map.get(t) or all_features
        missing_t = _missing_features(target_features, features)
        if missing_t:
            raise ValueError(f"Missing features for target {t}: {missing_t}")
        y[t] = _predict_single(models[t], target_features, features, target=t)

    y["wattage_tmp"] = y["melting_wattage"] + y["refining_wattage"]
    return y
