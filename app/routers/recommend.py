from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.recommender.schema import SearchSpec

router = APIRouter(prefix="/recommend", tags=["recommend"])

class RecommendInput(BaseModel):
    base_input: Dict[str, float]
    search_space: Dict[str, SearchSpec]
    n_trials: int = 200


@router.post("")
def recommend_api(data: RecommendInput):
    try:
        from app.recommender.optimizer import optimize

        best_setting, best_value, num_trials = optimize(
            base_input=data.base_input,
            search_space=data.search_space,
            n_trials=data.n_trials,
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
