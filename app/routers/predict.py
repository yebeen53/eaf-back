from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.model.loader import get_features
from app.model.predictor import predict

router = APIRouter(prefix="/predict", tags=["predict"])


class PredictInput(BaseModel):
    features: Dict[str, float]


@router.get("/features")
def features_api():
    return {"features": get_features()}


@router.post("")
def predict_api(data: PredictInput):
    try:
        y = predict(data.features)
        return {"consume_rate": y}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict failed: {e}")
