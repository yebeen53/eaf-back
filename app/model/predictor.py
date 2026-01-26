import pandas as pd
import xgboost as xgb

from app.model.loader import get_model, get_features


def predict(features: dict) -> float:
    feature_names = get_features()

    missing = [f for f in feature_names if f not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    row = {f: features[f] for f in feature_names}
    X = pd.DataFrame([row], columns=feature_names)

    model = get_model()

    dm = xgb.DMatrix(X, feature_names=feature_names)

    if isinstance(model, xgb.Booster):
        y = model.predict(dm)[0]
        return float(y)

    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        y = booster.predict(dm)[0]
        return float(y)

    y = model.predict(X)[0]
    return float(y)
