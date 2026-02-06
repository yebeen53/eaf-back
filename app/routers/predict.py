from typing import Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from app.model.aliases import apply_alias_values, build_alias_map
from app.model.loader import get_controllable_features, get_features
from app.model.predictor import predict

router = APIRouter(prefix="/predict", tags=["predict"])


class PredictInput(BaseModel):
    features: Dict[str, float]

class FeaturesResponse(BaseModel):
    features: List[str]
    model_config = ConfigDict(
        json_schema_extra={"example": {"features": ["feature_a", "feature_b"]}}
    )

class PredictResponse(BaseModel):
    melting_wattage: float
    refining_wattage: float
    wattage_tmp: float
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "melting_wattage": 1000.0,
                "refining_wattage": 500.0,
                "wattage_tmp": 1500.0,
            }
        }
    )


@router.get("/features", response_model=FeaturesResponse)
def features_api() -> FeaturesResponse:
    try:
        return {"features": get_features()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load features: {e}")


@router.get("/controllable-features", response_model=FeaturesResponse)
def controllable_features_api() -> FeaturesResponse:
    try:
        available = set(get_features())
        selected = [f for f in get_controllable_features() if f in available]
        return {"features": selected}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load controllable features: {e}")


@router.post("", response_model=PredictResponse)
def predict_api(data: PredictInput) -> PredictResponse:
    try:
        feature_names = get_features()
        alias_map = build_alias_map(feature_names)
        features = apply_alias_values(data.features, alias_map)
        y = predict(features)
        required = ["melting_wattage", "refining_wattage"]
        missing = [t for t in required if t not in y]
        if missing:
            raise ValueError(f"Missing targets from model predictions: {missing}")
        total = y["melting_wattage"] + y["refining_wattage"]
        return {
            "melting_wattage": y["melting_wattage"],
            "refining_wattage": y["refining_wattage"],
            "wattage_tmp": total,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict failed: {e}")
