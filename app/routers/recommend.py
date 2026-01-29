from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from app.recommender.schema import SearchSpec

router = APIRouter(prefix="/recommend", tags=["recommend"])

class RecommendInput(BaseModel):
    base_input: Dict[str, float]
    search_space: Dict[str, SearchSpec]
    n_trials: int = 200
    early_stop_patience: int = 50
    timeout_seconds: float = 10.0

class RecommendResponse(BaseModel):
    recommended_setting: Dict[str, float]
    consume_rate: float
    num_candidates: int
    num_trials: int
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "recommended_setting": {"feature_a": 1.2, "feature_b": 3.4},
                "consume_rate": 12.34,
                "num_candidates": 200,
                "num_trials": 200,
            }
        }
    )


@router.post("", response_model=RecommendResponse)
def recommend_api(data: RecommendInput) -> RecommendResponse:
    try:
        from app.recommender.optimizer import optimize

        best_setting, best_value, num_trials = optimize(
            base_input=data.base_input,
            search_space=data.search_space,
            n_trials=data.n_trials,
            early_stop_patience=data.early_stop_patience,
            timeout_seconds=data.timeout_seconds,
        )
        return {
            "recommended_setting": best_setting,
            "consume_rate": best_value,
            "num_candidates": num_trials,
            "num_trials": num_trials,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommend failed: {e}")
