from typing import Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from app.model.loader import get_features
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
    consume_rate: float
    model_config = ConfigDict(
        json_schema_extra={"example": {"consume_rate": 12.34}}
    )


@router.get("/features", response_model=FeaturesResponse)
def features_api() -> FeaturesResponse:
    return {"features": get_features()}


@router.post("", response_model=PredictResponse)
def predict_api(data: PredictInput) -> PredictResponse:
    try:
        y = predict(data.features)
        return {"consume_rate": y}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict failed: {e}")
