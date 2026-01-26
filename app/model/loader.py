import os
import functools
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # .../EAF-BACK
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "models", "xgb_model_38_features.pkl"),
)


@functools.lru_cache(maxsize=1)
def _get_bundle():
    bundle = joblib.load(MODEL_PATH)

    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        features = bundle.get("features")
    else:
        model = bundle
        features = getattr(model, "feature_names_in_", None)
        if features is None:
            try:
                features = model.get_booster().feature_names
            except Exception:
                features = None

    if features is None:
        env_features = os.getenv("MODEL_FEATURES")
        if env_features:
            features = [f.strip() for f in env_features.split(",") if f.strip()]
        else:
            raise RuntimeError(
                "Model features not found. Set MODEL_FEATURES or save a bundle with features."
            )
    else:
        features = list(features)

    return model, features


def get_model():
    return _get_bundle()[0]

def get_features():
    return _get_bundle()[1]
