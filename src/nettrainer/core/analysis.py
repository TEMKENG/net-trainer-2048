"""Experiment analysis: main effects, exact Shapley contributions, interactions, exports.

Implements sections 4.8 and 12. Depends only on NumPy and the standard library.
"""

from __future__ import annotations

import csv
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

SETTING_KEYS: tuple[str, ...] = (
    "optimizer",
    "lr",
    "batch_size",
    "hidden",
    "epochs",
    "teacher",
    "depth",
)

METRIC_KEYS: dict[str, str] = {
    "agreement": "val_acc",
    "val_acc": "val_acc",
    "loss": "val_loss",
    "val_loss": "val_loss",
    "score": "score_mean",
    "score_mean": "score_mean",
}


def _value_key(val: Any) -> str:
    """Normalize a setting value (joining lists with commas) into a stable string key."""
    if isinstance(val, list):
        return ",".join(str(v) for v in val)
    return str(val)


def _extract_metric(run: dict[str, Any], metric: str) -> float | None:
    """Look up ``metric`` (via ``METRIC_KEYS`` alias) on ``run``, returning None if non-finite."""
    col = METRIC_KEYS.get(metric, metric)
    val = run.get(col)
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def varying_settings(runs: list[dict[str, Any]]) -> list[str]:
    """Return setting keys that take more than one distinct value across ``runs`` (FR-ANA-04)."""
    varying: list[str] = []
    for key in SETTING_KEYS:
        vals = {_value_key(r.get("config", {}).get(key)) for r in runs if "config" in r}
        if len(vals) > 1:
            varying.append(key)
    return varying


def compute_main_effects(
    runs: list[dict[str, Any]],
    metric: str = "agreement",
) -> dict[str, list[dict[str, Any]]]:
    """Compute exact main effects (mean, worst, best) per setting value (FR-ANA-01).

    Example:
        >>> runs = [
        ...     {"id": "r1", "config": {"optimizer": "adam"}, "val_acc": 0.6},
        ...     {"id": "r2", "config": {"optimizer": "sgd"}, "val_acc": 0.4},
        ... ]
        >>> me = compute_main_effects(runs, "agreement")
        >>> len(me["optimizer"])
        2
    """
    valid_runs = [r for r in runs if _extract_metric(r, metric) is not None]
    if not valid_runs:
        return {}

    keys = varying_settings(valid_runs)
    if not keys:
        keys = [k for k in SETTING_KEYS if k in valid_runs[0].get("config", {})]

    result: dict[str, list[dict[str, Any]]] = {}
    for key in keys:
        grouped: dict[str, list[float]] = {}
        for r in valid_runs:
            vkey = _value_key(r["config"].get(key))
            mval = _extract_metric(r, metric)
            assert mval is not None
            grouped.setdefault(vkey, []).append(mval)

        entries: list[dict[str, Any]] = []
        for vkey, vals in grouped.items():
            arr = np.array(vals, dtype=np.float64)
            entries.append(
                {
                    "value": vkey,
                    "mean": float(np.mean(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "count": len(vals),
                }
            )
        reverse = metric not in {"loss", "val_loss"}
        entries.sort(key=lambda e: e["mean"], reverse=reverse)
        result[key] = entries
    return result


def compute_shapley_contributions(
    runs: list[dict[str, Any]],
    target_run_id: str,
    metric: str = "agreement",
) -> dict[str, Any]:
    """Compute exact Shapley value breakdown for one run on a full grid (FR-ANA-05, section 12).

    For a run ``x`` and subset ``S`` of varying settings, ``v(S)`` is the mean metric over all
    runs matching ``x`` on ``S``. Contributions sum exactly to ``metric(x) - overall_mean``.
    """
    valid_runs = [r for r in runs if _extract_metric(r, metric) is not None]
    if not valid_runs:
        return {"overall_mean": 0.0, "run_value": 0.0, "contributions": {}}

    target = next((r for r in valid_runs if r.get("id") == target_run_id), None)
    if target is None:
        raise ValueError(f"Run id {target_run_id!r} not found in valid runs")

    keys = varying_settings(valid_runs)
    vals_all = np.array([_extract_metric(r, metric) for r in valid_runs], dtype=np.float64)
    overall_mean = float(np.mean(vals_all))
    run_value = float(_extract_metric(target, metric) or 0.0)

    if not keys:
        return {
            "overall_mean": overall_mean,
            "run_value": run_value,
            "contributions": {},
        }

    # Pre-extract normalized setting values for fast subset filtering
    target_cfg = {k: _value_key(target["config"].get(k)) for k in keys}
    run_cfgs = [{k: _value_key(r["config"].get(k)) for k in keys} for r in valid_runs]

    cache: dict[frozenset[str], float] = {}

    def v_subset(subset: frozenset[str]) -> float:
        """Mean metric across runs matching ``target`` on every key in ``subset`` (memoized)."""
        if subset in cache:
            return cache[subset]
        if not subset:
            cache[subset] = overall_mean
            return overall_mean
        matched = [
            float(vals_all[i])
            for i, cfg in enumerate(run_cfgs)
            if all(cfg[k] == target_cfg[k] for k in subset)
        ]
        val = float(np.mean(matched)) if matched else overall_mean
        cache[subset] = val
        return val

    n = len(keys)
    fact = [math.factorial(i) for i in range(n + 1)]
    contributions: dict[str, float] = {}

    for k in keys:
        others = [o for o in keys if o != k]
        phi = 0.0
        for s_size in range(n):
            weight = (fact[s_size] * fact[n - s_size - 1]) / fact[n]
            for comb in combinations(others, s_size):
                s_set = frozenset(comb)
                phi += weight * (v_subset(s_set | {k}) - v_subset(s_set))
        contributions[k] = float(phi)

    return {
        "overall_mean": overall_mean,
        "run_value": run_value,
        "contributions": contributions,
    }


def compute_interaction_heatmap(
    runs: list[dict[str, Any]],
    param_a: str,
    param_b: str,
    metric: str = "agreement",
) -> dict[str, Any]:
    """Compute a 2D interaction matrix of mean metrics for two settings (FR-ANA-06)."""
    valid_runs = [r for r in runs if _extract_metric(r, metric) is not None]
    vals_a = sorted({_value_key(r["config"].get(param_a)) for r in valid_runs})
    vals_b = sorted({_value_key(r["config"].get(param_b)) for r in valid_runs})
    idx_a = {v: i for i, v in enumerate(vals_a)}
    idx_b = {v: i for i, v in enumerate(vals_b)}

    buckets: list[list[list[float]]] = [[[] for _ in vals_b] for _ in vals_a]
    for r in valid_runs:
        va = _value_key(r["config"].get(param_a))
        vb = _value_key(r["config"].get(param_b))
        mval = _extract_metric(r, metric)
        if mval is not None:
            buckets[idx_a[va]][idx_b[vb]].append(mval)

    matrix: list[list[float | None]] = [
        [float(np.mean(cell)) if cell else None for cell in row] for row in buckets
    ]
    return {
        "param_a": param_a,
        "param_b": param_b,
        "values_a": vals_a,
        "values_b": vals_b,
        "matrix": matrix,
    }


compute_interactions = compute_interaction_heatmap
compute_shapley = compute_shapley_contributions


def export_runs_csv(runs: list[dict[str, Any]], path: Path | str) -> Path:
    """Export sweep runs to a CSV file (FR-ANA-08)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "status",
        *SETTING_KEYS,
        "val_acc",
        "val_loss",
        "score_mean",
        "best_tile",
        "wins",
        "seconds",
        "threads",
    ]
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in runs:
            cfg = r.get("config", {})
            row: dict[str, Any] = {
                "id": r.get("id"),
                "status": r.get("status"),
                "val_acc": r.get("val_acc"),
                "val_loss": r.get("val_loss"),
                "score_mean": r.get("score_mean"),
                "best_tile": r.get("best_tile"),
                "wins": r.get("wins"),
                "seconds": r.get("seconds"),
                "threads": r.get("threads"),
            }
            for k in SETTING_KEYS:
                row[k] = _value_key(cfg.get(k)) if k in cfg else ""
            writer.writerow(row)
    return target


def export_runs_json(runs: list[dict[str, Any]], path: Path | str) -> Path:
    """Export sweep runs to a JSON file (FR-ANA-08)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return target
