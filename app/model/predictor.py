import os
import numpy as np
import pandas as pd
import xgboost as xgb

from app.model.loader import get_model, get_features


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
    try:
        booster.set_param(params)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to apply XGBoost device settings (XGB_DEVICE={device})."
        ) from exc


def predict(features: dict) -> float:
    feature_names = get_features()

    missing = [f for f in feature_names if f not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    model = get_model()
    _apply_device_config(model)

    if isinstance(model, xgb.Booster):
        values = [features[f] for f in feature_names]
        dm = xgb.DMatrix(np.array([values], dtype=float), feature_names=feature_names)
        y = model.predict(dm)[0]
        return float(y)

    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        values = [features[f] for f in feature_names]
        dm = xgb.DMatrix(np.array([values], dtype=float), feature_names=feature_names)
        y = booster.predict(dm)[0]
        return float(y)

    row = {f: features[f] for f in feature_names}
    X = pd.DataFrame([row], columns=feature_names)
    y = model.predict(X)[0]
    return float(y)
