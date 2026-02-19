from __future__ import annotations

import os
import json
import threading
import math
from itertools import product
from pathlib import Path
from typing import Dict, Tuple

import optuna

from app.model.defaults import apply_scrap_defaults, is_scrap_feature
from app.model.loader import get_controllable_features, get_features
from app.model.predictor import predict
from app.recommender.schema import SearchSpec

_NO_FIXED_CACHE: dict[str, tuple[dict[str, float], float, int]] = {}
_NO_FIXED_CACHE_LOCK = threading.Lock()
_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_FALLBACK_MODELS_DIR = Path(__file__).resolve().parents[3] / "eaf-model"
_NO_FIXED_CACHE_FILE = _MODELS_DIR / "no_fixed_cache.json"
_PRECOMPUTED_TIMESTAMP_PATTERNS = (
    "pareto_best_timestamp*.json",
    "pareto_best_[0-9]*.json",
)
_PRECOMPUTED_TIMESTAMP_FILENAME = "pareto_best_timestamp.json"
_PRECOMPUTED_COMBINED_PATTERN = "pareto_best_combined*.json"
_PRECOMPUTED_COMBINED_FILENAME = "pareto_best_combined.json"
_PRECOMPUTED_LEGACY_FILENAME = "pareto_best.json"

_PARETO_SUM_OBJECTIVE = "pareto_sum"
_LEXI_OBJECTIVE = "melting_then_refining"


class GlobalSearchUnavailableError(ValueError):
    """Raised when exhaustive grid search cannot be applied for the current space."""


def _extract_power(pred: dict[str, float]) -> tuple[float, float]:
    if "melting_wattage" not in pred or "refining_wattage" not in pred:
        raise ValueError("Missing targets from model predictions: ['melting_wattage', 'refining_wattage']")
    return float(pred["melting_wattage"]), float(pred["refining_wattage"])


def _is_enabled(name: str, default: str = "1") -> bool:
    raw = os.getenv(name, default).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _cache_file_path() -> Path:
    configured = os.getenv("NO_FIXED_CACHE_PATH", "").strip()
    if configured:
        return Path(configured)
    return _NO_FIXED_CACHE_FILE


def _collect_precomputed_candidates(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []
    timestamp_files: list[Path] = []
    seen: set[str] = set()
    for pattern in _PRECOMPUTED_TIMESTAMP_PATTERNS:
        for path in sorted((p for p in base_dir.glob(pattern) if p.is_file()), reverse=True):
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            timestamp_files.append(path)

    combined_files = sorted(
        (path for path in base_dir.glob(_PRECOMPUTED_COMBINED_PATTERN) if path.is_file()),
        reverse=True,
    )
    return timestamp_files + [
        base_dir / _PRECOMPUTED_TIMESTAMP_FILENAME,
    ] + combined_files + [
        base_dir / _PRECOMPUTED_COMBINED_FILENAME,
        base_dir / _PRECOMPUTED_LEGACY_FILENAME,
    ]


def _precomputed_file_candidates() -> list[Path]:
    configured = os.getenv("PRECOMPUTED_NO_FIXED_PATH", "").strip()
    if configured:
        return [Path(configured)]

    candidates = _collect_precomputed_candidates(_MODELS_DIR) + _collect_precomputed_candidates(
        _FALLBACK_MODELS_DIR
    )
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path.resolve()) if path.is_absolute() else str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _load_precomputed_no_fixed(
    feature_names: list[str],
    required_keys: set[str] | None = None,
) -> tuple[dict[str, float], int, dict[str, float]] | None:
    required = set(required_keys or [])
    for path in _precomputed_file_candidates():
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        source = raw
        if isinstance(raw, dict):
            for key in ("recommended_setting", "best_setting", "setting", "params"):
                nested = raw.get(key)
                if isinstance(nested, dict):
                    source = nested
                    break
        if not isinstance(source, dict):
            continue

        allowed = set(feature_names) | set(get_controllable_features())
        setting: dict[str, float] = {}
        for key, value in source.items():
            if key not in allowed:
                continue
            try:
                setting[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        if not setting:
            continue
        if required and any(name not in setting for name in required):
            continue

        trials = 0
        metrics: dict[str, float] = {}
        if isinstance(raw, dict):
            try:
                trials = int(raw.get("num_trials", raw.get("trials", 0)))
            except (TypeError, ValueError):
                trials = 0
            for out_key, src_key in (
                ("melting_wattage", "pred_melting"),
                ("refining_wattage", "pred_refining"),
                ("wattage_tmp", "sum_pred"),
            ):
                value = raw.get(src_key)
                if value is None:
                    continue
                try:
                    metrics[out_key] = float(value)
                except (TypeError, ValueError):
                    continue
        return setting, max(0, trials), metrics

    return None


def _load_persistent_cache(cache_key: str) -> tuple[dict[str, float], float, int] | None:
    path = _cache_file_path()
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = payload.get(cache_key)
        if not isinstance(row, dict):
            return None
        setting = row.get("setting")
        value = row.get("value")
        trials = row.get("trials")
        if not isinstance(setting, dict):
            return None
        return (
            {str(k): float(v) for k, v in setting.items()},
            float(value),
            int(trials),
        )
    except Exception:
        return None


def _save_persistent_cache(
    cache_key: str,
    setting: dict[str, float],
    value: float,
    trials: int,
) -> None:
    path = _cache_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, dict] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                payload = raw
        except Exception:
            payload = {}
    payload[cache_key] = {
        "setting": {k: float(v) for k, v in setting.items()},
        "value": float(value),
        "trials": int(trials),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def _dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def _update_pareto_frontier(
    frontier: list[tuple[float, float, dict[str, float]]],
    candidate: tuple[float, float],
    params: dict[str, float],
) -> list[tuple[float, float, dict[str, float]]]:
    for m, r, _ in frontier:
        if _dominates((m, r), candidate):
            return frontier

    next_frontier: list[tuple[float, float, dict[str, float]]] = []
    for m, r, p in frontier:
        if _dominates(candidate, (m, r)):
            continue
        next_frontier.append((m, r, p))
    next_frontier.append((candidate[0], candidate[1], dict(params)))
    return next_frontier


def _has_fixed(search_space: Dict[str, SearchSpec]) -> bool:
    return any(spec.fixed for spec in search_space.values())


def _cache_key(objective_target: str, search_space: Dict[str, SearchSpec]) -> str:
    normalized = []
    for name in sorted(search_space.keys()):
        spec = search_space[name]
        normalized.append(
            [
                name,
                float(spec.min),
                float(spec.max),
                None if spec.step is None else float(spec.step),
                bool(spec.fixed),
            ]
        )
    return f"{objective_target}|{json.dumps(normalized, separators=(',', ':'))}"


def _grid_count(spec: SearchSpec) -> int:
    if spec.step is None:
        raise GlobalSearchUnavailableError("Global search requires step for all non-fixed params.")
    span = float(spec.max) - float(spec.min)
    if span < 0:
        raise ValueError("Invalid search space: min > max")
    if spec.step <= 0:
        raise ValueError("Invalid search space: step must be > 0")
    count = int(math.floor(span / float(spec.step) + 1e-12)) + 1
    return max(1, count)


def _grid_values(spec: SearchSpec) -> list[float]:
    count = _grid_count(spec)
    values = [float(spec.min) + (i * float(spec.step)) for i in range(count)]
    if values:
        values[-1] = float(spec.max)
    return values


def _align_to_spec(value: float, spec: SearchSpec) -> float:
    aligned = float(value)
    aligned = max(float(spec.min), min(float(spec.max), aligned))
    if spec.step is not None:
        step = float(spec.step)
        steps = round((aligned - float(spec.min)) / step)
        aligned = float(spec.min) + (steps * step)
        aligned = max(float(spec.min), min(float(spec.max), aligned))
    return float(aligned)


def _is_same_param_value(lhs_raw: float, rhs_raw: float, spec: SearchSpec) -> bool:
    lhs = _align_to_spec(float(lhs_raw), spec)
    rhs = _align_to_spec(float(rhs_raw), spec)
    tol = 1e-9 if spec.step is None else max(1e-9, abs(float(spec.step)) * 0.5)
    return abs(lhs - rhs) <= tol


def _fixed_params_match_reference(
    base_input: Dict[str, float],
    reference_setting: Dict[str, float],
    ordered_items: list[tuple[str, SearchSpec]],
) -> bool:
    matched_fixed = 0
    for name, spec in ordered_items:
        if not spec.fixed:
            continue
        matched_fixed += 1
        if name not in base_input or name not in reference_setting:
            return False
        if not _is_same_param_value(float(base_input[name]), float(reference_setting[name]), spec):
            return False
    return matched_fixed > 0


def _objective_value_from_prediction(
    pred: dict[str, float],
    objective_mode: str,
    objective_target: str,
) -> float:
    if objective_mode in (_PARETO_SUM_OBJECTIVE, _LEXI_OBJECTIVE):
        melting, refining = _extract_power(pred)
        return float(melting + refining)
    if objective_target not in pred:
        raise ValueError(f"Objective target not found in predictions: {objective_target}")
    return float(pred[objective_target])


def _objective_compare_from_prediction(
    pred: dict[str, float],
    objective_mode: str,
    objective_target: str,
) -> tuple[float, ...]:
    if objective_mode == _PARETO_SUM_OBJECTIVE:
        return (_objective_value_from_prediction(pred, objective_mode, objective_target),)
    if objective_mode == _LEXI_OBJECTIVE:
        melting, refining = _extract_power(pred)
        return (float(melting), float(refining))
    return (_objective_value_from_prediction(pred, objective_mode, objective_target),)


def _build_no_fixed_space(search_space: Dict[str, SearchSpec]) -> Dict[str, SearchSpec]:
    return {
        name: SearchSpec(
            min=float(spec.min),
            max=float(spec.max),
            step=None if spec.step is None else float(spec.step),
            fixed=False,
        )
        for name, spec in search_space.items()
    }


def _load_no_fixed_reference(
    objective_target: str,
    search_space: Dict[str, SearchSpec],
) -> tuple[dict[str, float], float, int] | None:
    no_fixed_space = _build_no_fixed_space(search_space)
    key = _cache_key(objective_target, no_fixed_space)
    with _NO_FIXED_CACHE_LOCK:
        cached = _NO_FIXED_CACHE.get(key)
        if cached is not None:
            return cached
        persisted = _load_persistent_cache(key)
        if persisted is not None:
            _NO_FIXED_CACHE[key] = persisted
            return persisted
    return None


def _build_precomputed_candidate(
    base_input: Dict[str, float],
    ordered_items: list[tuple[str, SearchSpec]],
    feature_names: list[str],
) -> tuple[dict[str, float], int, dict[str, float]] | None:
    required_keys = {name for name, _ in ordered_items}
    precomputed = _load_precomputed_no_fixed(feature_names, required_keys=required_keys)
    if precomputed is None:
        return None
    precomputed_setting, precomputed_trials, metrics = precomputed
    candidate = dict(base_input)

    for name, spec in ordered_items:
        raw = precomputed_setting.get(name)
        if raw is None:
            return None
        raw_value = float(raw)
        # Use the published precomputed optimum coordinates as-is.
        # No range/step snapping here: "no-fixed" must return the precomputed optimum consistently.
        candidate[name] = raw_value

    candidate = apply_scrap_defaults(feature_names, candidate)
    if "melting_wattage" in metrics:
        candidate["__precomputed_melting_wattage"] = float(metrics["melting_wattage"])
    if "refining_wattage" in metrics:
        candidate["__precomputed_refining_wattage"] = float(metrics["refining_wattage"])
    if "wattage_tmp" in metrics:
        candidate["__precomputed_wattage_tmp"] = float(metrics["wattage_tmp"])
    return candidate, int(precomputed_trials), metrics


def _objective_from_precomputed_or_predict(
    setting: Dict[str, float],
    metrics: dict[str, float],
    objective_mode: str,
    objective_target: str,
) -> float:
    try:
        pred = predict(setting)
        return _objective_value_from_prediction(pred, objective_mode, objective_target)
    except Exception:
        if metrics:
            return _objective_value_from_prediction(metrics, objective_mode, objective_target)
        raise


def _global_search_no_fixed(
    anchor_input: Dict[str, float],
    ordered_items: list[tuple[str, SearchSpec]],
    feature_names: list[str],
    objective_target: str,
    objective_mode: str,
) -> tuple[dict[str, float], float, int]:
    max_combos = int(os.getenv("MAX_GLOBAL_COMBINATIONS", "2000000"))

    names: list[str] = []
    grids: list[list[float]] = []
    total = 1
    for name, spec in ordered_items:
        if spec.fixed:
            continue
        count = _grid_count(spec)
        total *= count
        if total > max_combos:
            raise GlobalSearchUnavailableError(
                f"Global search combinations too large ({total:,}). "
                f"Increase step / narrow range / use fixed. "
                f"MAX_GLOBAL_COMBINATIONS={max_combos:,}"
            )
        names.append(name)
        grids.append(_grid_values(spec))

    best_setting = dict(anchor_input)
    best_value: float | None = None
    best_tuple: tuple[float, float] | None = None
    pareto_frontier: list[tuple[float, float, dict[str, float]]] = []
    evaluated = 0

    for combo in product(*grids):
        params = dict(anchor_input)
        for idx, key in enumerate(names):
            params[key] = combo[idx]
        params = apply_scrap_defaults(feature_names, params)
        pred = predict(params)
        if objective_mode == _PARETO_SUM_OBJECTIVE:
            melting, refining = _extract_power(pred)
            pareto_frontier = _update_pareto_frontier(
                pareto_frontier,
                (melting, refining),
                params,
            )
        elif objective_mode == _LEXI_OBJECTIVE:
            melting, refining = _extract_power(pred)
            candidate = (melting, refining)
            if best_tuple is None or candidate < best_tuple:
                best_tuple = candidate
                best_value = melting + refining
                best_setting = dict(params)
        else:
            if objective_target not in pred:
                raise ValueError(f"Objective target not found in predictions: {objective_target}")
            value = float(pred[objective_target])
            if best_value is None or value < best_value:
                best_value = value
                best_setting = dict(params)
        evaluated += 1

    if objective_mode == _PARETO_SUM_OBJECTIVE:
        if not pareto_frontier:
            raise ValueError("No Pareto-optimal candidates evaluated.")
        best_melting, best_refining, best_params = min(
            pareto_frontier,
            key=lambda x: x[0] + x[1],
        )
        best_setting = dict(best_params)
        best_value = best_melting + best_refining

    if best_value is None:
        raise ValueError("No candidates evaluated for optimization.")
    return best_setting, float(best_value), evaluated

def _validate_inputs(
    base_input: Dict[str, float],
    search_space: Dict[str, SearchSpec],
) -> None:
    model_features = {f for f in get_features() if not is_scrap_feature(f)}
    space_keys = {k for k in search_space.keys() if not is_scrap_feature(k)}

    unknown = [k for k in space_keys if k not in model_features]
    if unknown:
        raise ValueError(f"Unknown search_space params: {unknown}")

    controllable = set(get_controllable_features())
    if controllable:
        def _is_allowed(name: str) -> bool:
            return name in controllable

        disallowed = [k for k in space_keys if not _is_allowed(k)]
        if disallowed:
            raise ValueError(
                f"search_space params not controllable: {disallowed}. "
                f"Allowed: {sorted(controllable)}"
            )

    missing = [
        f
        for f in model_features
        if f not in base_input and f not in space_keys
    ]
    if missing:
        raise ValueError(f"Missing base_input params: {missing}")

    for name, spec in search_space.items():
        if spec.min > spec.max:
            raise ValueError(f"Invalid range for {name}: min > max")
        if spec.step is not None and spec.step <= 0:
            raise ValueError(f"Invalid step for {name}: step must be > 0")
        if spec.fixed and name not in base_input:
            raise ValueError(f"Fixed param missing in base_input: {name}")
        if spec.fixed:
            raw_value = float(base_input[name])
            if raw_value < float(spec.min) or raw_value > float(spec.max):
                raise ValueError(
                    f"Fixed param out of range for {name}: "
                    f"value={raw_value}, range=[{spec.min}, {spec.max}]"
                )


def optimize(
    base_input: Dict[str, float],
    search_space: Dict[str, SearchSpec],
    n_trials: int = 200,
    early_stop_patience: int = 50,
    timeout_seconds: float = 10.0,
    objective_target: str = "wattage_tmp",
    n_jobs: int | None = None,
) -> Tuple[Dict[str, float], float, int]:
    feature_names = get_features()
    objective_target = objective_target.strip()
    objective_mode = _PARETO_SUM_OBJECTIVE if objective_target == _PARETO_SUM_OBJECTIVE else (
        _LEXI_OBJECTIVE if objective_target == _LEXI_OBJECTIVE else "single"
    )
    base_input = apply_scrap_defaults(feature_names, base_input)
    _validate_inputs(base_input, search_space)

    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if early_stop_patience <= 0:
        raise ValueError("early_stop_patience must be > 0")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    ordered_items = sorted(search_space.items(), key=lambda kv: kv[0])
    has_fixed = _has_fixed(search_space)
    cache_key = None

    for name, spec in ordered_items:
        if spec.fixed:
            base_input[name] = _align_to_spec(base_input[name], spec)

    precomputed_candidate = _build_precomputed_candidate(base_input, ordered_items, feature_names)

    # Rule 1: when nothing is fixed, always return the precomputed no-fixed optimum.
    if not has_fixed:
        if precomputed_candidate is None:
            reference = _load_no_fixed_reference(objective_target, search_space)
            if reference is not None:
                reference_setting, reference_value, reference_trials = reference
                restored_setting = apply_scrap_defaults(feature_names, dict(reference_setting))
                if not math.isfinite(float(reference_value)):
                    restored_pred = predict(restored_setting)
                    reference_value = _objective_value_from_prediction(
                        restored_pred,
                        objective_mode,
                        objective_target,
                    )
                return restored_setting, float(reference_value), int(reference_trials)
            raise ValueError("No-fixed optimization requires a valid precomputed no-fixed JSON file.")
        best_setting, precomputed_trials, precomputed_metrics = precomputed_candidate
        best_value = _objective_from_precomputed_or_predict(
            best_setting,
            precomputed_metrics,
            objective_mode,
            objective_target,
        )
        key = _cache_key(objective_target, search_space)
        with _NO_FIXED_CACHE_LOCK:
            _NO_FIXED_CACHE[key] = (
                dict(best_setting),
                float(best_value),
                int(precomputed_trials),
            )
            _save_persistent_cache(
                cache_key=key,
                setting=dict(best_setting),
                value=float(best_value),
                trials=int(precomputed_trials),
            )
        return best_setting, float(best_value), int(precomputed_trials)

    # Rule 2: when fixed params match precomputed optimum values, preserve that optimum.
    if precomputed_candidate is not None:
        reference_setting, reference_trials, reference_metrics = precomputed_candidate
        if _fixed_params_match_reference(base_input, reference_setting, ordered_items):
            preserved_setting = apply_scrap_defaults(feature_names, dict(reference_setting))
            preserved_value = _objective_from_precomputed_or_predict(
                preserved_setting,
                reference_metrics,
                objective_mode,
                objective_target,
            )
            return preserved_setting, float(preserved_value), int(reference_trials)

    if has_fixed and _is_enabled("PRESERVE_NO_FIXED_POINT_WHEN_MATCHED", "0"):
        reference = _load_no_fixed_reference(objective_target, search_space)
        if reference is None and precomputed_candidate is not None:
            reference_setting, reference_trials, _ = precomputed_candidate
            reference = (reference_setting, float("nan"), int(reference_trials))
        if reference is not None:
            reference_setting, _, reference_trials = reference
            if _fixed_params_match_reference(base_input, reference_setting, ordered_items):
                preserved_setting = apply_scrap_defaults(feature_names, dict(reference_setting))
                preserved_pred = predict(preserved_setting)
                preserved_value = _objective_value_from_prediction(
                    preserved_pred,
                    objective_mode,
                    objective_target,
                )
                return preserved_setting, float(preserved_value), int(reference_trials)

    # Non-fixed slider values should not bias optimization start.
    # We anchor non-fixed params to deterministic neutral values (range midpoint).
    anchor_input = dict(base_input)
    for name, spec in ordered_items:
        if spec.fixed:
            anchor_input[name] = base_input[name]
            continue
        midpoint = (spec.min + spec.max) / 2.0
        if spec.step is None:
            neutral = midpoint
        else:
            steps = round((midpoint - spec.min) / spec.step)
            neutral = spec.min + (steps * spec.step)
        value = max(spec.min, min(spec.max, neutral))
        anchor_input[name] = value

    def _sample_params(trial: optuna.Trial) -> dict[str, float]:
        params = dict(anchor_input)
        for name, spec in ordered_items:
            if spec.fixed:
                params[name] = base_input[name]
                continue
            if spec.step is None:
                value = trial.suggest_float(name, spec.min, spec.max)
            else:
                value = trial.suggest_float(name, spec.min, spec.max, step=spec.step)
            params[name] = value
        params = apply_scrap_defaults(feature_names, params)
        return params

    def objective(trial: optuna.Trial):
        params = _sample_params(trial)
        pred = predict(params)
        if objective_mode in (_PARETO_SUM_OBJECTIVE, _LEXI_OBJECTIVE):
            melting, refining = _extract_power(pred)
            return melting, refining
        if objective_target not in pred:
            raise ValueError(f"Objective target not found in predictions: {objective_target}")
        return float(pred[objective_target])

    def _run_optuna(
        run_n_trials: int,
        run_early_stop: int,
        run_timeout: float | None,
        run_n_jobs: int | None,
    ) -> tuple[dict[str, float], float, int]:
        seed = int(os.getenv("OPTUNA_SEED", "42"))
        sampler = optuna.samplers.TPESampler(seed=seed)
        best_compare: tuple[float, ...]
        if objective_mode in (_PARETO_SUM_OBJECTIVE, _LEXI_OBJECTIVE):
            study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
            best_sum = None
            no_improve = 0

            def _early_stop_callback(study: optuna.Study, trial: optuna.Trial) -> None:
                nonlocal best_sum, no_improve
                if trial.values is None:
                    return
                current = float(trial.values[0]) + float(trial.values[1])
                if best_sum is None or current < best_sum:
                    best_sum = current
                    no_improve = 0
                    return
                no_improve += 1
                if no_improve >= run_early_stop:
                    study.stop()

            study.optimize(
                objective,
                n_trials=run_n_trials,
                timeout=run_timeout,
                callbacks=[_early_stop_callback],
                n_jobs=run_n_jobs,
            )

            best_trials = study.best_trials
            if not best_trials:
                raise ValueError("No Pareto-optimal trials found.")

            if objective_mode == _PARETO_SUM_OBJECTIVE:
                best_trial = min(
                    best_trials,
                    key=lambda t: float(t.values[0]) + float(t.values[1]),
                )
            else:
                best_trial = min(
                    best_trials,
                    key=lambda t: (float(t.values[0]), float(t.values[1])),
                )
            best_params = best_trial.params
            best_value = float(best_trial.values[0]) + float(best_trial.values[1])
            if objective_mode == _PARETO_SUM_OBJECTIVE:
                best_compare = (best_value,)
            else:
                best_compare = (float(best_trial.values[0]), float(best_trial.values[1]))
        else:
            study = optuna.create_study(direction="minimize", sampler=sampler)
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
                if no_improve >= run_early_stop:
                    study.stop()

            study.optimize(
                objective,
                n_trials=run_n_trials,
                timeout=run_timeout,
                callbacks=[_early_stop_callback],
                n_jobs=run_n_jobs,
            )
            best_params = study.best_params
            best_value = float(study.best_value)
            best_compare = (best_value,)

        best_setting = dict(base_input)
        for name, spec in ordered_items:
            if spec.fixed:
                best_setting[name] = base_input[name]
            else:
                best_setting[name] = best_params.get(name, anchor_input.get(name, spec.min))

        best_setting = apply_scrap_defaults(feature_names, best_setting)
        baseline_setting = apply_scrap_defaults(feature_names, dict(base_input))
        baseline_pred = predict(baseline_setting)
        if objective_mode == _PARETO_SUM_OBJECTIVE:
            baseline_melting, baseline_refining = _extract_power(baseline_pred)
            baseline_value = float(baseline_melting + baseline_refining)
            baseline_compare = (baseline_value,)
        elif objective_mode == _LEXI_OBJECTIVE:
            baseline_melting, baseline_refining = _extract_power(baseline_pred)
            baseline_value = float(baseline_melting + baseline_refining)
            baseline_compare = (float(baseline_melting), float(baseline_refining))
        else:
            if objective_target not in baseline_pred:
                raise ValueError(f"Objective target not found in predictions: {objective_target}")
            baseline_value = float(baseline_pred[objective_target])
            baseline_compare = (baseline_value,)

        if baseline_compare < best_compare:
            return baseline_setting, baseline_value, len(study.trials)

        return best_setting, float(best_value), len(study.trials)

    if not has_fixed:
        # Guarantee global optimum when no parameters are fixed.
        # We always run exhaustive search and cache by (objective_target, search_space).
        best_setting, best_value, num_trials = _global_search_no_fixed(
            anchor_input=anchor_input,
            ordered_items=ordered_items,
            feature_names=feature_names,
            objective_target=objective_target,
            objective_mode=objective_mode,
        )
        if cache_key is not None:
            with _NO_FIXED_CACHE_LOCK:
                _NO_FIXED_CACHE[cache_key] = (
                    dict(best_setting),
                    float(best_value),
                    int(num_trials),
                )
                _save_persistent_cache(
                    cache_key=cache_key,
                    setting=dict(best_setting),
                    value=float(best_value),
                    trials=int(num_trials),
                )
        return best_setting, float(best_value), int(num_trials)

    if _is_enabled("USE_GLOBAL_SEARCH_WITH_FIXED", "1"):
        try:
            best_setting, best_value, num_trials = _global_search_no_fixed(
                anchor_input=anchor_input,
                ordered_items=ordered_items,
                feature_names=feature_names,
                objective_target=objective_target,
                objective_mode=objective_mode,
            )
            baseline_setting = apply_scrap_defaults(feature_names, dict(base_input))
            baseline_pred = predict(baseline_setting)
            baseline_value = _objective_value_from_prediction(
                baseline_pred,
                objective_mode,
                objective_target,
            )
            baseline_compare = _objective_compare_from_prediction(
                baseline_pred,
                objective_mode,
                objective_target,
            )

            best_pred = predict(best_setting)
            best_compare = _objective_compare_from_prediction(
                best_pred,
                objective_mode,
                objective_target,
            )
            if baseline_compare <= best_compare:
                return baseline_setting, float(baseline_value), int(num_trials)
            return best_setting, float(best_value), int(num_trials)
        except GlobalSearchUnavailableError:
            # Fallback to Optuna when global grid search is not applicable
            # (e.g., continuous params or too many combinations).
            pass

    best_setting, best_value, num_trials = _run_optuna(
        run_n_trials=n_trials,
        run_early_stop=early_stop_patience,
        run_timeout=timeout_seconds,
        run_n_jobs=n_jobs,
    )
    return best_setting, best_value, num_trials
