"""Typed command and event messages exchanged between UI, worker, and service."""

from __future__ import annotations

import threading
from typing import Any, Literal

from pydantic import BaseModel, Field


class DecisionPath(BaseModel):
    """Strongest contributing nodes and edges from chosen output down to input layer.

    Example:
        >>> DecisionPath(nodes=[[0], [1], [2]], edges=[[0, 0, 1]]).nodes[0]
        [0]
    """

    nodes: list[list[int]] = Field(default_factory=list)
    edges: list[list[int]] = Field(default_factory=list)


class BestTileTriple(BaseModel):
    """Best tile reached in the current game, current session, and all time."""

    game: int = 0
    session: int = 0
    all_time: int = 0


class MoveStats(BaseModel):
    """Live statistics reported with every move event."""

    score: int = 0
    moves: int = 0
    agreement: float = 0.0
    games: int = 0
    queue: int = 0
    buffer_size: int = 0
    best_tile: BestTileTriple = Field(default_factory=BestTileTriple)
    tile_ladder: dict[int, int] = Field(default_factory=dict)


class RecordSummary(BaseModel):
    """Session and all-time records for one player and win target."""

    player: str = "teacher"
    win_target: int = 32768
    session_score: int = 0
    session_best_tile: int = 0
    session_longest_game: int = 0
    session_best_agreement: float = 0.0
    all_time_score: int = 0
    all_time_best_tile: int = 0
    all_time_longest_game: int = 0
    all_time_best_agreement: float = 0.0
    tile_ladder: dict[int, int] = Field(default_factory=dict)
    total_games: int = 0


class ReadyEvent(BaseModel):
    """Sent when the worker process finishes starting up."""

    type: Literal["ready"] = "ready"
    seq: int = 0
    version: str
    threads: int
    records: RecordSummary = Field(default_factory=RecordSummary)


class SnapshotEvent(BaseModel):
    """Full state snapshot sent on WebSocket connect or session creation."""

    type: Literal["snapshot"] = "snapshot"
    seq: int = 0
    session_id: str
    running: bool = False
    paused_for_sweep: bool = False
    config: dict[str, Any] = Field(default_factory=dict)
    board: list[int] = Field(default_factory=lambda: [0] * 16)
    valid: list[bool] = Field(default_factory=lambda: [False] * 4)
    probs: list[float] = Field(default_factory=lambda: [0.25] * 4)
    net_move: int = 0
    teacher_move: int | None = None
    agree: bool | None = None
    activations: list[list[float]] = Field(default_factory=list)
    path: DecisionPath = Field(default_factory=DecisionPath)
    teacher_path: DecisionPath | None = None
    loss: float = 0.0
    stats: MoveStats = Field(default_factory=MoveStats)
    records: RecordSummary = Field(default_factory=RecordSummary)
    hidden_sizes: list[int] = Field(default_factory=lambda: [32, 16])


class MoveLensInfo(BaseModel):
    """Learning Lens metrics of one move (heuristic teachers only)."""

    regret: float = 0.0
    margin: float = 1.0
    near_tie: bool = False
    soft_agree: bool = False


class MoveEvent(BaseModel):
    """Sent after a move is played (rate-limited to 30/s in turbo mode)."""

    type: Literal["move"] = "move"
    seq: int = 0
    player: str = "teacher"
    agent_name: str | None = None
    game_id: str | None = None
    note: str | None = None
    board: list[int]
    prev_board: list[int] = Field(default_factory=list)
    valid: list[bool]
    probs: list[float]
    net_move: int
    teacher_move: int
    played_move: int = 0
    agree: bool
    gain: int = 0
    spawned_cell: int | None = None
    spawned_value: int | None = None
    activations: list[list[float]] = Field(default_factory=list)
    path: DecisionPath = Field(default_factory=DecisionPath)
    teacher_path: DecisionPath | None = None
    loss: float = 0.0
    stats: MoveStats = Field(default_factory=MoveStats)
    records: RecordSummary = Field(default_factory=RecordSummary)
    new_session_best_tile: bool = False
    lens: MoveLensInfo | None = None


class GameOverEvent(BaseModel):
    """Sent when a game ends as won, lost, or abandoned."""

    type: Literal["game_over"] = "game_over"
    seq: int = 0
    game_id: str
    status: Literal["won", "lost", "abandoned"]
    score: int
    best_tile: int
    moves: int
    player: str


class RecordEvent(BaseModel):
    """Sent immediately when a running game beats a session or all-time record."""

    type: Literal["record"] = "record"
    seq: int = 0
    scope: Literal["session", "all_time"]
    metric: Literal["score", "best_tile", "longest_game", "agreement"]
    old_value: float
    new_value: float
    player: str
    win_target: int


class SweepProgressEvent(BaseModel):
    """Progress update during dataset generation or run training."""

    type: Literal["sweep_progress"] = "sweep_progress"
    seq: int = 0
    sweep_id: str
    phase: Literal["dataset", "training"]
    run_index: int = 0
    total_runs: int = 0
    epoch: int = 0
    total_epochs: int = 0
    samples_collected: int = 0
    total_samples: int = 0
    teacher_best_tile: int = 0
    val_acc: float = 0.0
    val_loss: float = 0.0
    train_loss: float = 0.0
    best_tile_so_far: int = 0


class RunDoneEvent(BaseModel):
    """Sent when a single experiment run completes or diverges."""

    type: Literal["run_done"] = "run_done"
    seq: int = 0
    sweep_id: str
    run_id: str
    run_index: int
    total_runs: int
    status: Literal["done", "diverged", "cancelled"]
    config: dict[str, Any]
    val_acc: float | None = None
    val_loss: float | None = None
    score_mean: float | None = None
    best_tile: int = 0
    wins: int = 0
    seconds: float = 0.0
    rank_so_far: int = 1
    epochs: list[dict[str, Any]] = Field(default_factory=list)


class SweepDoneEvent(BaseModel):
    """Sent when a sweep finishes or is cancelled."""

    type: Literal["sweep_done"] = "sweep_done"
    seq: int = 0
    sweep_id: str
    status: Literal["done", "cancelled"]
    completed_runs: int
    total_runs: int
    best_run_id: str | None = None
    best_tile: int = 0


class McpStatusEvent(BaseModel):
    """Status update for the local MCP HTTP endpoint and connected agents."""

    type: Literal["mcp_status"] = "mcp_status"
    seq: int = 0
    enabled: bool = False
    address: str | None = None
    port_busy: bool = False
    connected_agents: list[str] = Field(default_factory=list)
    open_games: list[dict[str, Any]] = Field(default_factory=list)
    teaching_agent: str | None = None


class LensCategory(BaseModel):
    """Exam result for one game-phase category."""

    name: str
    n: int
    accuracy: float
    regret: float


class LensExam(BaseModel):
    """Result of evaluating the network on the held-out exam positions."""

    moves: int
    n: int
    excluded: int
    accuracy: float
    soft_accuracy: float
    regret_mean: float
    blunder_rate: float
    flips: int
    categories: list[LensCategory] = Field(default_factory=list)


class LensLive(BaseModel):
    """Rolling regret-aware statistics over the last live moves."""

    n: int = 0
    regret_mean: float | None = None
    blunder_rate: float | None = None
    soft_agreement: float | None = None
    hard_agreement: float | None = None
    near_tie_share: float | None = None
    agreement_on_near_ties: float | None = None
    agreement_on_sharp: float | None = None


class LensEvent(BaseModel):
    """Learning Lens update (latest wins; at most about once per second)."""

    type: Literal["lens"] = "lens"
    seq: int = 0
    status: Literal["off", "building", "ready", "unavailable"] = "off"
    reference_teacher: str = ""
    reference_depth: int = 0
    exam_size: int = 0
    build_done: int = 0
    build_total: int = 0
    live: LensLive = Field(default_factory=LensLive)
    exam: LensExam | None = None


class ErrorEvent(BaseModel):
    """Error notification using error codes so the UI can translate them (FR-I18N-06)."""

    type: Literal["error"] = "error"
    seq: int = 0
    code: str
    params: dict[str, Any] = Field(default_factory=dict)


class CommandMessage(BaseModel):
    """Command sent from UI to the local worker process over the pipe."""

    cmd: Literal[
        "configure",
        "create_session",
        "update_session",
        "run",
        "pause",
        "step",
        "start_sweep",
        "cancel_sweep",
        "set_agents_allowed",
        "load_model",
        "reset_records",
        "get_records",
        "shutdown",
    ]
    payload: dict[str, Any] = Field(default_factory=dict)


EVENT_TYPES: dict[str, type[BaseModel]] = {
    "ready": ReadyEvent,
    "snapshot": SnapshotEvent,
    "move": MoveEvent,
    "game_over": GameOverEvent,
    "record": RecordEvent,
    "sweep_progress": SweepProgressEvent,
    "run_done": RunDoneEvent,
    "sweep_done": SweepDoneEvent,
    "mcp_status": McpStatusEvent,
    "error": ErrorEvent,
    "lens": LensEvent,
}


# Events that must never be dropped, coalesced, or reordered (FR-WS-04).
CRITICAL_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "ready",
        "snapshot",
        "game_over",
        "record",
        "run_done",
        "sweep_done",
        "mcp_status",
        "error",
    }
)

# Events where only the latest value matters; a newer one may replace an older one.
COALESCABLE_EVENT_TYPES: frozenset[str] = frozenset({"move", "sweep_progress", "lens"})


def is_critical_event(data: dict[str, Any]) -> bool:
    """Return True if the event dictionary must always be delivered (FR-WS-04).

    Example:
        >>> is_critical_event({"type": "game_over"}), is_critical_event({"type": "move"})
        (True, False)
    """
    return str(data.get("type")) not in COALESCABLE_EVENT_TYPES


_NEVER_COALESCED_PLAYERS = frozenset({"human", "agent"})


def _is_coalescable_move(evt: dict[str, Any]) -> bool:
    """Return True for non-human, non-agent move events eligible for coalescing."""
    return evt.get("type") == "move" and evt.get("player") not in _NEVER_COALESCED_PLAYERS


def coalesce_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse a batch of events to what a UI frame needs, without losing meaning.

    Binding rules (architecture review, ADR 0002):

    1. Order is preserved; nothing is reordered.
    2. A training ``move`` replaces the directly preceding ``move`` only if both belong
       to the same ``game_id`` and no other event lies between them.
    3. Human and agent moves are never coalesced.
    4. A ``snapshot`` supersedes directly preceding training moves and snapshots.
    5. Critical events are never dropped.
    6. ``new_session_best_tile`` flags of replaced moves are OR-ed into the survivor.
    7. Consecutive ``sweep_progress`` events of one sweep keep only the latest.

    Example:
        >>> evs = [{"type": "move", "game_id": "g", "new_session_best_tile": True},
        ...        {"type": "move", "game_id": "g", "new_session_best_tile": False},
        ...        {"type": "game_over"}]
        >>> out = coalesce_events(evs)
        >>> [e["type"] for e in out], out[0]["new_session_best_tile"]
        (['move', 'game_over'], True)
    """
    out: list[dict[str, Any]] = []
    for evt in events:
        etype = evt.get("type")
        prev = out[-1] if out else None
        if (
            prev is not None
            and _is_coalescable_move(evt)
            and _is_coalescable_move(prev)
            and prev.get("game_id") == evt.get("game_id")
        ):
            merged = dict(evt)
            merged["new_session_best_tile"] = bool(prev.get("new_session_best_tile")) or bool(
                evt.get("new_session_best_tile")
            )
            out[-1] = merged
            continue
        if (
            prev is not None
            and etype == "sweep_progress"
            and prev.get("type") == "sweep_progress"
            and prev.get("sweep_id") == evt.get("sweep_id")
        ):
            out[-1] = evt
            continue
        if etype == "lens":  # latest Lens state wins; it never carries one-off facts
            for i in range(len(out) - 1, -1, -1):
                if out[i].get("type") == "lens":
                    del out[i]
                    break
        if etype == "snapshot":
            while out and (
                _is_coalescable_move(out[-1])
                or (
                    out[-1].get("type") == "snapshot"
                    and out[-1].get("session_id") == evt.get("session_id")
                )
            ):
                out.pop()
        out.append(evt)
    return out


class EventSequencer:
    """Thread-safe monotonic ``seq`` stamping applied once at the transport layer.

    Producers (live session, sweep runner, worker) may use their own counters; the
    transport (worker pipe or service stream hub) overwrites ``seq`` so that every
    event a client receives carries a strictly increasing number.

    Example:
        >>> s = EventSequencer()
        >>> [s.stamp({"type": "move"})["seq"], s.stamp({"type": "error", "seq": 7})["seq"]]
        [1, 2]
    """

    def __init__(self) -> None:
        """Initialize the sequence counter at zero with a thread lock."""
        self._lock = threading.Lock()
        self._seq = 0

    @property
    def last(self) -> int:
        """Most recently assigned sequence number (0 before the first call)."""
        return self._seq

    def next(self) -> int:
        """Atomically increment and return the next sequence number."""
        with self._lock:
            self._seq += 1
            return self._seq

    def stamp(self, event: dict[str, Any]) -> dict[str, Any]:
        """Set ``event["seq"]`` in place to the next number and return the event."""
        event["seq"] = self.next()
        return event


def parse_event(data: dict[str, Any]) -> BaseModel:
    """Parse a JSON dictionary into its concrete typed event model.

    Example:
        >>> evt = parse_event({"type": "error", "code": "INVALID_MOVE"})
        >>> evt.code
        'INVALID_MOVE'
    """
    evt_type = data.get("type")
    cls = EVENT_TYPES.get(str(evt_type))
    if cls is None:
        raise ValueError(f"Unknown event type: {evt_type!r}")
    return cls.model_validate(data)
