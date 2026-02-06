from __future__ import annotations

import os
import json
import threading
import math
from itertools import product
from pathlib import Path
from typing import Dict, Tuple

import optuna

from app.model.aliases import align_alias_targets, apply_alias_values, build_alias_map
from app.model.defaults import apply_scrap_defaults, is_scrap_feature
from app.model.loader import get_controllable_features, get_features
from app.model.predictor import predict
from app.recommender.schema import SearchSpec

_NO_FIXED_CACHE: dict[str, tuple[dict[str, float], float, int]] = {}
_NO_FIXED_CACHE_LOCK = threading.Lock()
_NO_FIXED_CACHE_FILE = Path(__file__).resolve().parents[2] / "models" / "no_fixed_cache.json"
_PRECOMPUTED_NO_FIXED_FILE = Path(__file__).resolve().parents[2] / "models" / "pareto_best.json"

_PARETO_SUM_OBJECTIVE = "pareto_sum"
_LEXI_OBJECTIVE = "melting_then_refining"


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


def _precomputed_file_path() -> Path:
    configured = os.getenv("PRECOMPUTED_NO_FIXED_PATH", "").strip()
    if configured:
        return Path(configured)
    return _PRECOMPUTED_NO_FIXED_FILE


def _load_precomputed_no_fixed(
    feature_names: list[str],
    alias_map: dict[str, list[str]],
) -> tuple[dict[str, float], int, dict[str, float]] | None:
    path = _precomputed_file_path()
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    source = raw
    if isinstance(raw, dict):
        for key in ("recommended_setting", "best_setting", "setting", "params"):
            nested = raw.get(key)
            if isinstance(nested, dict):
                source = nested
                break
    if not isinstance(source, dict):
        return None

    allowed = set(feature_names) | set(alias_map.keys()) | set(get_controllable_features())
    setting: dict[str, float] = {}
    for key, value in source.items():
        if key not in allowed:
            continue
        try:
            setting[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    if not setting:
        return None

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
        raise ValueError("Global search requires step for all non-fixed params.")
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


def _global_search_no_fixed(
    anchor_input: Dict[str, float],
    ordered_items: list[tuple[str, SearchSpec]],
    feature_names: list[str],
    objective_target: str,
    objective_mode: str,
    alias_map: dict[str, list[str]],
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
            raise ValueError(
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
            value = combo[idx]
            if key in alias_map:
                params[key] = value
                for target in alias_map[key]:
                    params[target] = value
            else:
                params[key] = value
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
    alias_map: dict[str, list[str]] | None = None,
) -> None:
    model_features = {f for f in get_features() if not is_scrap_feature(f)}
    alias_names = set(alias_map or {})
    space_keys = {k for k in search_space.keys() if not is_scrap_feature(k)}

    unknown = [k for k in space_keys if k not in model_features and k not in alias_names]
    if unknown:
        raise ValueError(f"Unknown search_space params: {unknown}")

    controllable = set(get_controllable_features())
    if controllable:
        def _is_allowed(name: str) -> bool:
            if name in controllable:
                return True
            if name in alias_names:
                targets = alias_map.get(name, [])
                return bool(targets) and all(t in controllable for t in targets)
            return False

        disallowed = [k for k in space_keys if not _is_allowed(k)]
        if disallowed:
            raise ValueError(
                f"search_space params not controllable: {disallowed}. "
                f"Allowed: {sorted(controllable)}"
            )

    alias_covered = set()
    for alias in alias_names:
        if alias in base_input or alias in space_keys:
            alias_covered.update(alias_map.get(alias, []))

    missing = [
        f
        for f in model_features
        if f not in base_input and f not in space_keys and f not in alias_covered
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
    alias_map = build_alias_map(feature_names)
    active_aliases = {alias for alias in alias_map if alias in base_input or alias in search_space}
    objective_target = objective_target.strip()
    objective_mode = _PARETO_SUM_OBJECTIVE if objective_target == _PARETO_SUM_OBJECTIVE else (
        _LEXI_OBJECTIVE if objective_target == _LEXI_OBJECTIVE else "single"
    )
    base_input = apply_alias_values(base_input, alias_map)
    base_input = apply_scrap_defaults(feature_names, base_input)
    _validate_inputs(base_input, search_space, alias_map)

    if n_trials <= 0:
        raise ValueError("n_trials must be > 0")
    if early_stop_patience <= 0:
        raise ValueError("early_stop_patience must be > 0")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    ordered_items = sorted(search_space.items(), key=lambda kv: kv[0])
    has_fixed = _has_fixed(search_space)
    cache_key = None

    if (not has_fixed) and _is_enabled("USE_PRECOMPUTED_NO_FIXED", "1"):
        precomputed = _load_precomputed_no_fixed(feature_names, alias_map)
        if precomputed is not None:
            precomputed_setting, precomputed_trials, precomputed_metrics = precomputed
            best_setting = dict(base_input)
            best_setting.update(precomputed_setting)
            best_setting = apply_alias_values(best_setting, alias_map)
            best_setting = apply_scrap_defaults(feature_names, best_setting)
            if precomputed_metrics:
                best_setting["__precomputed_melting_wattage"] = float(
                    precomputed_metrics.get("melting_wattage", 0.0)
                )
                best_setting["__precomputed_refining_wattage"] = float(
                    precomputed_metrics.get("refining_wattage", 0.0)
                )
                if "wattage_tmp" in precomputed_metrics:
                    best_setting["__precomputed_wattage_tmp"] = float(
                        precomputed_metrics["wattage_tmp"]
                    )

            if objective_mode in (_PARETO_SUM_OBJECTIVE, _LEXI_OBJECTIVE) and "wattage_tmp" in precomputed_metrics:
                best_value = float(precomputed_metrics["wattage_tmp"])
            elif objective_mode == "single" and objective_target in precomputed_metrics:
                best_value = float(precomputed_metrics[objective_target])
            else:
                pred = predict(best_setting)
                if objective_mode in (_PARETO_SUM_OBJECTIVE, _LEXI_OBJECTIVE):
                    melting, refining = _extract_power(pred)
                    best_value = float(melting + refining)
                else:
                    if objective_target not in pred:
                        raise ValueError(f"Objective target not found in predictions: {objective_target}")
                    best_value = float(pred[objective_target])
            best_setting = align_alias_targets(best_setting, alias_map, active_aliases)
            return best_setting, best_value, precomputed_trials

    if not has_fixed:
        cache_key = _cache_key(objective_target, search_space)
        cached = None
        with _NO_FIXED_CACHE_LOCK:
            cached = _NO_FIXED_CACHE.get(cache_key)
            if cached is None:
                persisted = _load_persistent_cache(cache_key)
                if persisted is not None:
                    _NO_FIXED_CACHE[cache_key] = persisted
                    cached = persisted
        if cached is not None:
            cached_setting, cached_value, cached_trials = cached
            cached_setting = align_alias_targets(dict(cached_setting), alias_map, active_aliases)
            return cached_setting, float(cached_value), int(cached_trials)

    # Non-fixed slider values should not bias optimization start.
    # We anchor non-fixed params to deterministic neutral values (range midpoint).
    anchor_input = dict(base_input)
    alias_anchor_values: dict[str, float] = {}
    for name, spec in ordered_items:
        if spec.fixed:
            if name in alias_map:
                alias_anchor_values[name] = base_input[name]
            else:
                anchor_input[name] = base_input[name]
            continue
        midpoint = (spec.min + spec.max) / 2.0
        if spec.step is None:
            neutral = midpoint
        else:
            steps = round((midpoint - spec.min) / spec.step)
            neutral = spec.min + (steps * spec.step)
        value = max(spec.min, min(spec.max, neutral))
        if name in alias_map:
            alias_anchor_values[name] = value
        else:
            anchor_input[name] = value

    for alias, value in alias_anchor_values.items():
        for target in alias_map.get(alias, []):
            anchor_input[target] = value

    def _sample_params(trial: optuna.Trial) -> dict[str, float]:
        params = dict(anchor_input)
        alias_values: dict[str, float] = {}
        for name, spec in ordered_items:
            if spec.fixed:
                if name in alias_map:
                    alias_values[name] = base_input[name]
                else:
                    params[name] = base_input[name]
                continue
            if spec.step is None:
                value = trial.suggest_float(name, spec.min, spec.max)
            else:
                value = trial.suggest_float(name, spec.min, spec.max, step=spec.step)
            if name in alias_map:
                alias_values[name] = value
            else:
                params[name] = value
        for alias, value in alias_values.items():
            for target in alias_map.get(alias, []):
                params[target] = value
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

        best_setting = dict(base_input)
        for name, spec in ordered_items:
            if spec.fixed:
                best_setting[name] = base_input[name]
            else:
                best_setting[name] = best_params.get(name, anchor_input.get(name, spec.min))

        best_setting = apply_scrap_defaults(feature_names, best_setting)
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
            alias_map=alias_map,
        )
        best_setting = align_alias_targets(best_setting, alias_map, active_aliases)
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

    best_setting, best_value, num_trials = _run_optuna(
        run_n_trials=n_trials,
        run_early_stop=early_stop_patience,
        run_timeout=timeout_seconds,
        run_n_jobs=n_jobs,
    )
    best_setting = align_alias_targets(best_setting, alias_map, active_aliases)
    return best_setting, best_value, num_trials
