from typing import Dict
import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from app.recommender.schema import SearchSpec
from app.model.loader import get_targets

router = APIRouter(prefix="/recommend", tags=["recommend"])

class RecommendInput(BaseModel):
    base_input: Dict[str, float]
    search_space: Dict[str, SearchSpec]
    n_trials: int = 80
    early_stop_patience: int = 15
    timeout_seconds: float | None = None
    objective_target: str = "pareto_sum"
    n_jobs: int | None = None

class RecommendResponse(BaseModel):
    recommended_setting: Dict[str, float]
    melting_wattage: float
    refining_wattage: float
    wattage_tmp: float
    objective_target: str
    objective_value: float
    num_candidates: int
    num_trials: int
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "recommended_setting": {"feature_a": 1.2, "feature_b": 3.4},
                "melting_wattage": 1000.0,
                "refining_wattage": 500.0,
                "wattage_tmp": 1500.0,
                "objective_target": "wattage_tmp",
                "objective_value": 1500.0,
                "num_candidates": 200,
                "num_trials": 200,
            }
        }
    )


@router.post("", response_model=RecommendResponse)
def recommend_api(data: RecommendInput) -> RecommendResponse:
    try:
        from app.recommender.optimizer import optimize
        from app.model.predictor import predict

        max_trials = int(os.getenv("MAX_TRIALS", "80"))
        max_early_stop = int(os.getenv("MAX_EARLY_STOP", "20"))
        max_timeout = float(os.getenv("MAX_TIMEOUT_SECONDS", "5.0"))
        cpu_count = os.cpu_count() or 1
        max_jobs = int(os.getenv("MAX_OPT_JOBS", str(min(cpu_count, 4))))
        default_jobs = int(os.getenv("DEFAULT_OPT_JOBS", "1"))

        n_trials = min(max(data.n_trials, 1), max_trials)
        early_stop = min(max(data.early_stop_patience, 1), max_early_stop)
        if data.timeout_seconds is None:
            timeout = None
        else:
            timeout = min(max(float(data.timeout_seconds), 1.0), max_timeout)
        n_jobs = data.n_jobs if data.n_jobs is not None else default_jobs
        n_jobs = max(1, min(int(n_jobs), max_jobs))

        objective_target = data.objective_target.strip()
        targets = get_targets()
        derived_targets = {"wattage_tmp", "melting_then_refining", "pareto_sum"}
        if objective_target not in targets and objective_target not in derived_targets:
            allowed = targets + sorted(derived_targets)
            raise ValueError(f"Invalid objective_target: {objective_target}. Available: {allowed}")

        best_setting, best_value, num_trials = optimize(
            base_input=data.base_input,
            search_space=data.search_space,
            n_trials=n_trials,
            early_stop_patience=early_stop,
            timeout_seconds=timeout,
            objective_target=objective_target,
            n_jobs=n_jobs,
        )
        precomputed_melting = best_setting.get("__precomputed_melting_wattage")
        precomputed_refining = best_setting.get("__precomputed_refining_wattage")
        precomputed_total = best_setting.get("__precomputed_wattage_tmp")
        if precomputed_melting is not None and precomputed_refining is not None:
            melting = float(precomputed_melting)
            refining = float(precomputed_refining)
            total = float(precomputed_total) if precomputed_total is not None else (melting + refining)
        else:
            y = predict(best_setting)
            required = ["melting_wattage", "refining_wattage"]
            missing = [t for t in required if t not in y]
            if missing:
                raise ValueError(f"Missing targets from model predictions: {missing}")
            melting = float(y["melting_wattage"])
            refining = float(y["refining_wattage"])
            total = melting + refining
        response_setting = {
            key: value for key, value in best_setting.items() if not key.startswith("__precomputed_")
        }
        response_objective = objective_target
        if objective_target in {"pareto_sum", "melting_then_refining"}:
            response_objective = "wattage_tmp"
        return {
            "recommended_setting": response_setting,
            "melting_wattage": melting,
            "refining_wattage": refining,
            "wattage_tmp": total,
            "objective_target": response_objective,
            "objective_value": best_value,
            "num_candidates": num_trials,
            "num_trials": num_trials,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommend failed: {e}")
