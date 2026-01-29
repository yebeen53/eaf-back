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
    early_stop_patience: int = 50,
    timeout_seconds: float = 10.0,
) -> Tuple[Dict[str, float], float, int]:
    _validate_inputs(base_input, search_space)

    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if early_stop_patience <= 0:
        raise ValueError("early_stop_patience must be > 0")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    def _objective(trial: optuna.Trial, space: Dict[str, SearchSpec]) -> float:
        params = dict(base_input)
        for name, spec in space.items():
            if spec.fixed:
                params[name] = base_input[name]
                continue
            if spec.step is None:
                value = trial.suggest_float(name, spec.min, spec.max)
            else:
                value = trial.suggest_float(name, spec.min, spec.max, step=spec.step)
            params[name] = value
        return predict(params)

    def _make_sampler() -> optuna.samplers.BaseSampler:
        return optuna.samplers.TPESampler(
            multivariate=True,
            group=True,
        )

    def _enqueue_base(study: optuna.Study, space: Dict[str, SearchSpec]) -> None:
        initial = {}
        for name, spec in space.items():
            if spec.fixed or name not in base_input:
                continue
            value = max(spec.min, min(spec.max, base_input[name]))
            initial[name] = _snap_to_step(value, spec)
        if initial:
            study.enqueue_trial(initial)

    def _run_study(
        space: Dict[str, SearchSpec],
        trials: int,
        timeout: float | None,
        extra_enqueue: Dict[str, float] | None = None,
    ) -> optuna.Study:
        study = optuna.create_study(direction="minimize", sampler=_make_sampler())
        _enqueue_base(study, space)
        if extra_enqueue:
            study.enqueue_trial(extra_enqueue)

        best_value = None
        no_improve = 0

        def _early_stop_callback(study: optuna.Study, trial: optuna.Trial) -> None:
            nonlocal best_value, no_improve
            current = trial.value
            if best_value is None or current < best_value:
                best_value = current
                no_improve = 0
                return
            no_improve += 1
            if no_improve >= early_stop_patience:
                study.stop()

        study.optimize(
            lambda t: _objective(t, space),
            n_trials=trials,
            timeout=timeout,
            callbacks=[_early_stop_callback],
        )
        return study

    if n_trials == 1 or timeout_seconds is None:
        first_trials = n_trials
        second_trials = 0
    else:
        first_trials = max(1, int(n_trials * 0.6))
        second_trials = max(0, n_trials - first_trials)

    first_timeout = timeout_seconds * 0.6 if timeout_seconds is not None else None
    second_timeout = (timeout_seconds - first_timeout) if timeout_seconds is not None else None

    first_study = _run_study(search_space, first_trials, first_timeout)

    narrowed_space: Dict[str, SearchSpec] = {}
    if second_trials > 0 and len(first_study.trials) > 0:
        for name, spec in search_space.items():
            if spec.fixed:
                narrowed_space[name] = spec
                continue
            center = first_study.best_params.get(name, base_input.get(name, spec.min))
            span = (spec.max - spec.min) * 0.2
            min_val = max(spec.min, center - span)
            max_val = min(spec.max, center + span)
            if spec.step is not None:
                min_val = _snap_to_step(min_val, spec)
                max_val = _snap_to_step(max_val, spec)
                if min_val == max_val:
                    min_val = max(spec.min, min_val - spec.step)
                    max_val = min(spec.max, max_val + spec.step)
            narrowed_space[name] = SearchSpec(
                min=min_val,
                max=max_val,
                step=spec.step,
                fixed=spec.fixed,
            )
    else:
        narrowed_space = search_space

    if second_trials > 0 and narrowed_space is not None:
        second_study = _run_study(
            narrowed_space,
            second_trials,
            second_timeout,
            extra_enqueue=first_study.best_params if len(first_study.trials) > 0 else None,
        )
        best_study = second_study if second_study.best_value < first_study.best_value else first_study
        total_trials = len(first_study.trials) + len(second_study.trials)
    else:
        best_study = first_study
        total_trials = len(first_study.trials)

    best_setting = dict(base_input)
    for name, spec in search_space.items():
        if spec.fixed:
            best_setting[name] = base_input[name]
        else:
            best_setting[name] = best_study.best_params.get(name, base_input.get(name, spec.min))

    return best_setting, float(best_study.best_value), total_trials
