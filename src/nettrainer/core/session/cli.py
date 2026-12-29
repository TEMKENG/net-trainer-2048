"""Command-line entry point to run a live training session without the GUI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from nettrainer.core.config import SessionConfig
from nettrainer.core.games import GameManager
from nettrainer.core.session.live import LiveSession
from nettrainer.core.storage import Storage


def cli_main(argv: list[str] | None = None) -> int:
    """Command-line entry point to run live training without the GUI (M2 milestone)."""
    parser = argparse.ArgumentParser(
        description="Run 2048 Net Trainer live session in the terminal."
    )
    parser.add_argument("--moves", type=int, default=500, help="Number of moves to train")
    parser.add_argument(
        "--teacher", default="corner", choices=["corner", "score", "space", "playouts"]
    )
    parser.add_argument("--depth", type=int, default=2, help="Teacher look-ahead (1..10)")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument("--optimizer", default="adam", choices=["sgd", "momentum", "adam", "adamw"])
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    cfg = SessionConfig()
    cfg.teacher.kind = args.teacher
    cfg.teacher.depth = args.depth
    cfg.train.lr = args.lr
    cfg.train.optimizer = args.optimizer
    cfg.train.seed = args.seed
    cfg.speed = 1.0

    storage = Storage(Path("."), in_memory=True)
    gm = GameManager(storage)
    last_stats: dict[str, Any] = {}

    def _on_evt(evt: dict[str, Any]) -> None:
        """Cache the latest ``stats`` payload from emitted move events for progress printing."""
        if evt.get("type") == "move":
            last_stats.update(evt.get("stats", {}))

    session = LiveSession(cfg, storage, gm, _on_evt)
    try:
        for i in range(1, args.moves + 1):
            session._do_heuristic_step(force_emit=(i % 100 == 0 or i == args.moves))
            if i % 100 == 0 or i == args.moves:
                print(
                    f"move={i:4d} agreement={last_stats.get('agreement', 0.0):.1%} "
                    f"best_tile={last_stats.get('best_tile', {}).get('session', 0)}"
                )
    finally:
        session.close()
        storage.close()
    return 0
