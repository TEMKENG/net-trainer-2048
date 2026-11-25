"""Tests for SQLite storage, SweepRunner reproducibility, and exact Shapley analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nettrainer.core.analysis import (
    compute_interactions,
    compute_main_effects,
    compute_shapley,
    export_runs_csv,
    export_runs_json,
)
from nettrainer.core.config import SearchSpace
from nettrainer.core.experiments import SweepRunner
from nettrainer.core.storage import Storage


def test_sweep_reproducibility_and_analysis(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    events1: list[dict[str, Any]] = []
    events2: list[dict[str, Any]] = []

    space = SearchSpace(
        optimizer=["adam", "sgd"],
        lr=[0.003, 0.01],
        batch_size=[16],
        hidden=[[16]],
        epochs=[2],
        teacher=["corner"],
        depth=[1],
        samples=60,
        seed=42,
        win_target=2048,
    )
    assert space.run_count() == 4

    r1 = SweepRunner(storage, events1.append, threads=1)
    sw1 = r1.run_sync(space)
    r2 = SweepRunner(storage, events2.append, threads=1)
    sw2 = r2.run_sync(space)

    runs1 = sw1["runs"] if isinstance(sw1, dict) else storage.get_runs_for_sweep(sw1)
    runs2 = sw2["runs"] if isinstance(sw2, dict) else storage.get_runs_for_sweep(sw2)
    assert len(runs1) == 4
    assert len(runs2) == 4

    # Reproducibility (NFR-03, FR-EXP-04): identical metrics
    for a, b in zip(runs1, runs2, strict=True):
        assert abs(a["val_acc"] - b["val_acc"]) < 1e-6
        assert abs(a["val_loss"] - b["val_loss"]) < 1e-6
        assert a["best_tile"] == b["best_tile"]

    # Main effects & exact Shapley identity (section 12)
    effects = compute_main_effects(runs1, metric="agreement")
    assert "optimizer" in effects and "lr" in effects

    for run in runs1:
        sh = compute_shapley(runs1, run["id"], metric="agreement")
        total_phi = sum(sh["contributions"].values())
        assert abs(total_phi - (sh["run_value"] - sh["overall_mean"])) < 1e-9

    # Mean of Shapley over all runs with optimizer='adam' equals main_effect - overall_mean
    overall = sum(r["val_acc"] for r in runs1) / len(runs1)
    adam_runs = [r for r in runs1 if r["config"]["optimizer"] == "adam"]
    adam_main = sum(r["val_acc"] for r in adam_runs) / len(adam_runs)
    adam_phi_mean = sum(
        compute_shapley(runs1, r["id"], "agreement")["contributions"]["optimizer"]
        for r in adam_runs
    ) / len(adam_runs)
    assert abs(adam_phi_mean - (adam_main - overall)) < 1e-9

    # Interactions & export
    inter = compute_interactions(runs1, "optimizer", "lr", metric="agreement")
    assert len(inter["matrix"]) == 2 and len(inter["matrix"][0]) == 2

    csv_path = export_runs_csv(runs1, tmp_path / "out.csv")
    json_path = export_runs_json(runs1, tmp_path / "out.json")
    assert csv_path.exists() and json_path.exists()
    storage.close()
