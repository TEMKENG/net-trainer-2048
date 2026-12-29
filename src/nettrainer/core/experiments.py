"""Experiment sweeps: search space cross product, cached datasets, runner (section 4.7).

Ensures reproducibility (FR-EXP-04, NFR-03): identical initial weights for identical
architectures, cached teacher datasets, 80/20 train/validation split, 5 test games per run.
"""

from __future__ import annotations

import itertools
import math
import random
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from nettrainer.core.config import SearchSpace, default_threads
from nettrainer.core.engine import (
    best_tile,
    board_to_exponents,
    new_game_board,
    step_board,
    valid_directions,
)
from nettrainer.core.messages import RunDoneEvent, SweepDoneEvent, SweepProgressEvent
from nettrainer.core.model import CPU_DEVICE, Net2048
from nettrainer.core.storage import Storage
from nettrainer.core.teacher import choose_move
from nettrainer.core.training import (
    create_optimizer,
    evaluate_tensors,
    seed_all,
    set_cpu_threads,
    train_batch_tensors,
)

EventCallback = Callable[[dict[str, Any]], None]


def expand_search_space(space: SearchSpace) -> list[dict[str, Any]]:
    """Expand a ``SearchSpace`` into the full cross product of run configs (FR-EXP-03).

    Raises ``ValueError`` if ``run_count() > space.max_runs``.
    """
    total = space.run_count()
    if total > space.max_runs:
        raise ValueError(f"Sweep has {total} runs, exceeding max_runs={space.max_runs}")

    runs: list[dict[str, Any]] = []
    for opt, lr, bs, hidden, epochs, teacher, depth, seed in itertools.product(
        space.optimizer,
        space.lr,
        space.batch_size,
        space.hidden,
        space.epochs,
        space.teacher,
        space.depth,
        space.effective_seeds(),
    ):
        runs.append(
            {
                "optimizer": opt,
                "lr": float(lr),
                "batch_size": int(bs),
                "hidden": list(hidden),
                "epochs": int(epochs),
                "teacher": teacher,
                "depth": int(depth),
                "samples": int(space.samples),
                "seed": int(seed),
                "win_target": int(space.win_target),
            }
        )
    return runs


def generate_or_load_dataset(
    storage: Storage,
    *,
    teacher: str,
    depth: int,
    samples: int,
    seed: int,
    win_target: int,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate a teacher dataset or load it from the data cache (FR-EXP-05).

    Returns ``(X_float32_N_16, y_int64_N, teacher_best_tile)``. Use
    :func:`generate_or_load_dataset_with_games` to also obtain per-sample game ids.
    """
    x_arr, y_arr, max_tile, _ = generate_or_load_dataset_with_games(
        storage,
        teacher=teacher,
        depth=depth,
        samples=samples,
        seed=seed,
        win_target=win_target,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )
    return x_arr, y_arr, max_tile


def generate_or_load_dataset_with_games(
    storage: Storage,
    *,
    teacher: str,
    depth: int,
    samples: int,
    seed: int,
    win_target: int,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Like :func:`generate_or_load_dataset` but also returns per-sample game indices.

    Caches written before game indices were recorded fall back to contiguous
    pseudo-games of 50 samples (samples are stored in play order).
    """
    cache_path = storage.dataset_path(teacher, depth, samples, seed, win_target)
    if not storage.in_memory and cache_path.exists():
        loaded = np.load(cache_path)
        x_cached = loaded["x"].astype(np.float32)
        if "g" in loaded.files:
            games = loaded["g"].astype(np.int64)
        else:
            games = np.arange(len(x_cached), dtype=np.int64) // 50
        return (
            x_cached,
            loaded["y"].astype(np.int64),
            int(loaded["best_tile"]),
            games,
        )

    rng = random.Random(seed)
    x_list: list[list[float]] = []
    y_list: list[int] = []
    g_list: list[int] = []
    game_index = 0
    seen_boards: set[int] = set()
    max_tile = 0

    board = new_game_board(rng)
    while len(x_list) < samples:
        if cancel_event is not None and cancel_event.is_set():
            break
        dec = choose_move(board, heuristic=teacher, depth=depth, seed=rng.randrange(1 << 30))
        if dec.best_move < 0:
            board = new_game_board(rng)
            game_index += 1
            continue

        if board not in seen_boards:
            seen_boards.add(board)
            x_list.append([e / 15.0 for e in board_to_exponents(board)])
            y_list.append(dec.best_move)
            g_list.append(game_index)

        res = step_board(board, dec.best_move, rng, win_target=win_target)
        max_tile = max(max_tile, res.best_tile)
        if res.status != "playing":
            board = new_game_board(rng)
            game_index += 1
        else:
            board = res.board

        if on_progress is not None and (len(x_list) % 200 == 0 or len(x_list) == samples):
            on_progress(len(x_list), samples, max_tile)

    x_arr = np.array(x_list, dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.int64)
    g_arr = np.array(g_list, dtype=np.int64)

    if not storage.in_memory and len(x_list) == samples and storage.writable:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, x=x_arr, y=y_arr, g=g_arr, best_tile=np.int64(max_tile))

    return x_arr, y_arr, max_tile, g_arr


def split_by_game(
    game_ids: np.ndarray, seed: int, train_fraction: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split sample indices so that no game is in both parts.

    Consecutive positions of one game are nearly identical; splitting per board
    leaks them into validation and inflates ``val_acc``.

    Example:
        >>> tr, va = split_by_game(np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4]), seed=1)
        >>> sorted(tr.tolist() + va.tolist()) == list(range(10)), len(va) > 0
        (True, True)
    """
    n = len(game_ids)
    if n == 0:
        empty = np.array([], dtype=np.int64)
        return empty, empty
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(game_ids, return_counts=True)
    count_of = {int(g): int(c) for g, c in zip(unique, counts, strict=True)}
    target = max(1, int(n * train_fraction))
    train_games: list[int] = []
    taken = 0
    for g in rng.permutation(unique):
        if taken >= target:
            break
        train_games.append(int(g))
        taken += count_of[int(g)]
    in_train = np.isin(game_ids, train_games)
    train_idx = np.flatnonzero(in_train)
    val_idx = np.flatnonzero(~in_train)
    if len(val_idx) == 0:
        # One giant game: fall back to a contiguous tail so validation is never empty.
        cut = min(max(1, int(n * train_fraction)), n - 1) if n > 1 else 1
        train_idx = np.arange(cut)
        val_idx = np.arange(cut, n) if cut < n else np.arange(n - 1, n)
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


def legal_move_mask(x: np.ndarray) -> np.ndarray:
    """Return an ``(N, 4)`` boolean mask of legal moves for encoded boards ``x``."""
    exps = np.rint(np.asarray(x, dtype=np.float64) * 15.0).astype(np.int64)
    mask = np.zeros((len(exps), 4), dtype=bool)
    for i, row in enumerate(exps):
        board = 0
        for cell, e in enumerate(row):
            board |= int(e) << (4 * cell)
        for d in valid_directions(board):
            mask[i, d] = True
    return mask


def evaluate_network_games(
    model: Net2048,
    *,
    num_games: int = 5,
    seed: int = 42,
    win_target: int = 32768,
) -> tuple[float, int, int]:
    """Play ``num_games`` standalone test games with ``model`` (FR-EXP-09).

    Returns ``(mean_score, best_tile_across_games, wins)``.
    """
    scores: list[int] = []
    overall_best = 0
    wins = 0
    for idx in range(num_games):
        rng = random.Random(seed + 10007 * (idx + 1))
        board = new_game_board(rng)
        score = 0
        status = "playing"
        while status == "playing":
            pred = model.predict(board)
            res = step_board(board, pred.net_move, rng, win_target=win_target)
            if not res.valid:
                break
            board = res.board
            score += res.gain
            status = res.status
            overall_best = max(overall_best, res.best_tile)
        scores.append(score)
        overall_best = max(overall_best, best_tile(board))
        if status == "won":
            wins += 1
    mean_score = float(sum(scores) / max(1, len(scores)))
    return mean_score, overall_best, wins


class SweepRunner:
    """Runs an experiment sweep synchronously or in a background thread."""

    def __init__(
        self,
        storage: Storage,
        emit: EventCallback,
        *,
        threads: int | None = None,
    ) -> None:
        """Configure a sweep runner writing to ``storage`` and forwarding events to ``emit``."""
        self.storage = storage
        self._emit_raw = emit
        self.threads = threads if threads is not None else default_threads()
        self._seq = 0
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.active_sweep_id: str | None = None

    def _emit(self, evt: Any) -> None:
        """Attach a monotonic sequence number and forward the serialized event dict."""
        self._seq += 1
        data = evt.model_dump()
        data["seq"] = self._seq
        self._emit_raw(data)

    def cancel(self) -> None:
        """Request cancellation of the currently running sweep (FR-EXP-11)."""
        self._cancel.set()

    def is_running(self) -> bool:
        """Return True while the background sweep thread is still alive."""
        return self._thread is not None and self._thread.is_alive()

    def start_async(
        self,
        space: SearchSpace,
        *,
        sweep_id: str | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> str:
        """Start a sweep in a background thread and return its ``sweep_id``."""
        sid = sweep_id or f"sw_{secrets.token_hex(6)}"
        self._cancel.clear()
        self.active_sweep_id = sid

        def _worker() -> None:
            """Execute ``run_sync`` on the background thread and clear ``active_sweep_id``."""
            try:
                self.run_sync(space, sweep_id=sid)
            finally:
                self.active_sweep_id = None
                if on_done is not None:
                    on_done()

        self._thread = threading.Thread(target=_worker, name=f"sweep-{sid}", daemon=True)
        self._thread.start()
        return sid

    def run_sync(self, space: SearchSpace, *, sweep_id: str | None = None) -> dict[str, Any]:
        """Run a full sweep synchronously and persist all results to SQLite."""
        sid = sweep_id or f"sw_{secrets.token_hex(6)}"
        self._cancel.clear()
        set_cpu_threads(self.threads)

        configs = expand_search_space(space)
        total_runs = len(configs)
        self.storage.create_sweep(sid, space.model_dump(), status="running")

        # Cache datasets per (teacher, depth, samples, seed, win_target)
        datasets: dict[
            tuple[str, int, int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

        best_acc = -1.0
        best_run_id: str | None = None
        best_tile_overall = 0
        completed_runs = 0
        finished_accs: list[float] = []

        for run_idx, cfg in enumerate(configs, start=1):
            if self._cancel.is_set():
                break

            ds_key = (
                cfg["teacher"],
                cfg["depth"],
                cfg["samples"],
                cfg["seed"],
                cfg["win_target"],
            )
            if ds_key not in datasets:

                def _on_ds_prog(col: int, tot: int, t_bt: int) -> None:
                    """Emit a ``dataset``-phase progress event for the active sweep run."""
                    self._emit(
                        SweepProgressEvent(
                            sweep_id=sid,
                            phase="dataset",
                            run_index=run_idx,
                            total_runs=total_runs,
                            samples_collected=col,
                            total_samples=tot,
                            teacher_best_tile=t_bt,
                            best_tile_so_far=best_tile_overall,
                        )
                    )

                x_np, y_np, _, g_np = generate_or_load_dataset_with_games(
                    self.storage,
                    teacher=cfg["teacher"],
                    depth=cfg["depth"],
                    samples=cfg["samples"],
                    seed=cfg["seed"],
                    win_target=cfg["win_target"],
                    cancel_event=self._cancel,
                    on_progress=_on_ds_prog,
                )
                if self._cancel.is_set() or len(x_np) < 5:
                    break

                # FR-EXP-06: deterministic 80% train / 20% val split, grouped by game so
                # near-identical neighbouring positions never leak into validation.
                train_idx, val_idx = split_by_game(g_np, seed=cfg["seed"])
                datasets[ds_key] = (
                    torch.tensor(x_np[train_idx], dtype=torch.float32, device=CPU_DEVICE),
                    torch.tensor(y_np[train_idx], dtype=torch.long, device=CPU_DEVICE),
                    torch.tensor(x_np[val_idx], dtype=torch.float32, device=CPU_DEVICE),
                    torch.tensor(y_np[val_idx], dtype=torch.long, device=CPU_DEVICE),
                    torch.tensor(legal_move_mask(x_np[val_idx]), device=CPU_DEVICE),
                )

            x_train, y_train, x_val, y_val, val_mask = datasets[ds_key]

            run_id = f"{sid}_r{run_idx:03d}"
            t0 = time.perf_counter()

            # FR-EXP-04: identical seed -> identical initial weights & batch order
            seed_all(cfg["seed"])
            model = Net2048(hidden=cfg["hidden"], seed=cfg["seed"])
            optimizer = create_optimizer(model, kind=cfg["optimizer"], lr=cfg["lr"])
            batch_rng = torch.Generator(device=CPU_DEVICE)
            batch_rng.manual_seed(cfg["seed"])

            n_train = x_train.shape[0]
            batch_size = cfg["batch_size"]
            total_epochs = cfg["epochs"]
            epoch_records: list[dict[str, Any]] = []
            diverged = False

            for ep in range(1, total_epochs + 1):
                if self._cancel.is_set():
                    break
                # FR-EXP-07: one epoch passes once over all training samples without replacement
                perm_t = torch.randperm(n_train, generator=batch_rng)
                losses: list[float] = []
                for start in range(0, n_train, batch_size):
                    idx = perm_t[start : start + batch_size]
                    loss_val = train_batch_tensors(model, optimizer, x_train[idx], y_train[idx])
                    if not math.isfinite(loss_val):
                        diverged = True
                        break
                    losses.append(loss_val)
                if diverged:
                    break

                train_loss = float(sum(losses) / max(1, len(losses)))
                val_acc, val_loss = evaluate_tensors(model, x_val, y_val)
                val_acc_legal, _ = evaluate_tensors(model, x_val, y_val, legal_mask=val_mask)
                if not math.isfinite(val_loss):
                    diverged = True
                    break

                epoch_records.append(
                    {
                        "epoch": ep,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_acc_legal": val_acc_legal,
                        "val_split": "by_game",
                    }
                )
                self._emit(
                    SweepProgressEvent(
                        sweep_id=sid,
                        phase="training",
                        run_index=run_idx,
                        total_runs=total_runs,
                        epoch=ep,
                        total_epochs=total_epochs,
                        val_acc=val_acc,
                        val_loss=val_loss,
                        train_loss=train_loss,
                        best_tile_so_far=best_tile_overall,
                    )
                )

            if self._cancel.is_set():
                break

            elapsed = time.perf_counter() - t0
            if diverged:
                status = "diverged"
                final_acc = None
                final_loss = None
                score_mean = None
                run_bt = 0
                wins = 0
                mpath_str = None
            else:
                status = "done"
                final_acc = epoch_records[-1]["val_acc"] if epoch_records else 0.0
                final_loss = epoch_records[-1]["val_loss"] if epoch_records else 0.0
                score_mean, run_bt, wins = evaluate_network_games(
                    model,
                    num_games=5,
                    seed=cfg["seed"],
                    win_target=cfg["win_target"],
                )
                best_tile_overall = max(best_tile_overall, run_bt)
                if final_acc > best_acc:
                    best_acc = final_acc
                    best_run_id = run_id
                finished_accs.append(final_acc)

                if not self.storage.in_memory and self.storage.writable:
                    mpath = self.storage.model_path(run_id)
                    model.save_checkpoint(mpath, extra_config=cfg)
                    mpath_str = str(mpath)
                else:
                    mpath_str = None

            self.storage.save_run(
                run_id=run_id,
                sweep_id=sid,
                config=cfg,
                threads=self.threads,
                status=status,
                val_acc=final_acc,
                val_loss=final_loss,
                score_mean=score_mean,
                best_tile=run_bt,
                wins=wins,
                seconds=elapsed,
                model_path=mpath_str,
                epochs=epoch_records,
            )
            completed_runs += 1

            rank = (
                1 + sum(1 for a in finished_accs if final_acc is not None and a > final_acc)
                if final_acc is not None
                else completed_runs
            )
            self._emit(
                RunDoneEvent(
                    sweep_id=sid,
                    run_id=run_id,
                    run_index=run_idx,
                    total_runs=total_runs,
                    status=status,  # type: ignore[arg-type]
                    config=cfg,
                    val_acc=final_acc,
                    val_loss=final_loss,
                    score_mean=score_mean,
                    best_tile=run_bt,
                    wins=wins,
                    seconds=elapsed,
                    rank_so_far=rank,
                    epochs=epoch_records,
                )
            )

        final_status = "cancelled" if self._cancel.is_set() else "done"
        self.storage.update_sweep_status(sid, final_status)
        self._emit(
            SweepDoneEvent(
                sweep_id=sid,
                status=final_status,  # type: ignore[arg-type]
                completed_runs=completed_runs,
                total_runs=total_runs,
                best_run_id=best_run_id,
                best_tile=best_tile_overall,
            )
        )
        return self.storage.get_sweep(sid) or {"id": sid, "status": final_status, "runs": []}
