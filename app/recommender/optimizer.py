from __future__ import annotations

from typing import Dict, Tuple

import optuna

from app.model.loader import get_features
from app.model.predictor import predict
from app.recommender.schema import SearchSpec


def _validate_inputs(base_input: Dict[str, float], search_space: Dict[str, SearchSpec]) -> None:
    model_features = set(get_features())
    space_keys = set(search_space.keys())

    unknown = [k for k in space_keys if k not in model_features]
    if unknown:
        raise ValueError(f"Unknown search_space params: {unknown}")

    missing = [f for f in model_features if f not in base_input and f not in space_keys]
    if missing:
        raise ValueError(f"Missing base_input params: {missing}")

    for name, spec in search_space.items():
        if spec.min > spec.max:
            raise ValueError(f"Invalid range for {name}: min > max")
        if spec.step is not None and spec.step <= 0:
            raise ValueError(f"Invalid step for {name}: step must be > 0")
        if spec.fixed and name not in base_input:
            raise ValueError(f"Fixed param missing in base_input: {name}")


def _snap_to_step(value: float, spec: SearchSpec) -> float:
    if spec.step is None:
        return value
    steps = round((value - spec.min) / spec.step)
    snapped = spec.min + (steps * spec.step)
    return max(spec.min, min(spec.max, snapped))


def optimize(
    base_input: Dict[str, float],
    search_space: Dict[str, SearchSpec],
    n_trials: int = 200,
) -> Tuple[Dict[str, float], float, int]:
    _validate_inputs(base_input, search_space)

    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")

    def objective(trial: optuna.Trial) -> float:
        params = dict(base_input)
        for name, spec in search_space.items():
            if spec.fixed:
                params[name] = base_input[name]
                continue
            if spec.step is None:
                value = trial.suggest_float(name, spec.min, spec.max)
            else:
                value = trial.suggest_float(name, spec.min, spec.max, step=spec.step)
            params[name] = value
        return predict(params)

    study = optuna.create_study(direction="minimize")

    initial = {}
    for name, spec in search_space.items():
        if spec.fixed or name not in base_input:
            continue
        value = max(spec.min, min(spec.max, base_input[name]))
        initial[name] = _snap_to_step(value, spec)
    if initial:
        study.enqueue_trial(initial)

    study.optimize(objective, n_trials=n_trials)

    best_setting = dict(base_input)
    for name, spec in search_space.items():
        if spec.fixed:
            best_setting[name] = base_input[name]
        else:
            best_setting[name] = study.best_params.get(name, base_input.get(name, spec.min))

    return best_setting, float(study.best_value), len(study.trials)
