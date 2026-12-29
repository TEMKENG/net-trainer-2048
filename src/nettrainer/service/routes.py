"""FastAPI REST and WebSocket routes for 2048 Net Trainer service (section 9.8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse
from pydantic import BaseModel

from nettrainer import __version__
from nettrainer.core.config import SearchSpace, SessionConfig
from nettrainer.core.experiments import SweepRunner
from nettrainer.core.games import GameManager
from nettrainer.core.session import LiveSession
from nettrainer.service.stream import stream_channel

router = APIRouter()


class StepRequest(BaseModel):
    """Payload for ``POST /sessions/{id}/step``."""

    move: int | None = None


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness and version check (9.8, DOC-05)."""
    return {"status": "ok", "version": __version__}


@router.post("/sessions", status_code=201)
def create_session(cfg: SessionConfig, request: Request) -> dict[str, Any]:
    """Create a new live training session."""
    state = request.app.state
    hub = state.hub

    def _emit(evt: dict[str, Any]) -> None:
        """Publish a live session event to its WebSocket channel."""
        hub.publish(f"session:{session.session_id}", evt)

    session = LiveSession(cfg, state.storage, GameManager(state.storage), _emit)
    state.sessions[session.session_id] = session
    state.active_session = session
    if state.mcp_server is not None:
        state.mcp_server.teaching_bridge = session
    return {"session_id": session.session_id, "snapshot": session.get_snapshot()}


def _get_session(request: Request, session_id: str) -> LiveSession:
    """Look up an active session by ID or raise HTTP 404."""
    session: LiveSession | None = request.app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="SESSION_NOT_FOUND")
    return session


@router.patch("/sessions/{session_id}")
def update_session(session_id: str, changes: dict[str, Any], request: Request) -> dict[str, Any]:
    """Update live training settings while the session runs."""
    session = _get_session(request, session_id)
    session.update(changes)
    return {"status": "ok"}


@router.post("/sessions/{session_id}/step")
def step_session(session_id: str, body: StepRequest, request: Request) -> dict[str, Any]:
    """Play one move (heuristic/network if ``move`` is None, else human direction)."""
    session = _get_session(request, session_id)
    session.step(body.move)
    return {"status": "ok"}


@router.post("/sessions/{session_id}/run", status_code=202)
def run_session(session_id: str, request: Request) -> dict[str, str]:
    """Start continuous play on the session."""
    session = _get_session(request, session_id)
    session.start()
    return {"status": "running"}


@router.post("/sessions/{session_id}/pause")
def pause_session(session_id: str, request: Request) -> dict[str, str]:
    """Pause continuous play on the session."""
    session = _get_session(request, session_id)
    session.pause()
    return {"status": "paused"}


@router.websocket("/sessions/{session_id}/stream")
async def session_stream(websocket: WebSocket, session_id: str) -> None:
    """Push live session events over WebSocket, starting with a full snapshot (FR-WS-02)."""
    session: LiveSession | None = websocket.app.state.sessions.get(session_id)
    if session is None:
        await websocket.close(code=4404)
        return
    await stream_channel(
        websocket,
        websocket.app.state.hub,
        f"session:{session_id}",
        initial_snapshot=session.get_snapshot(),
    )


@router.get("/records")
def get_records(
    request: Request,
    player: str | None = None,
    win_target: int | None = None,
) -> dict[str, Any]:
    """Return best results and tile ladders grouped by player, agent, and win target."""
    recs = request.app.state.storage.get_records_grouped(player=player, win_target=win_target)
    return {"records": recs}


@router.delete("/records")
def reset_records(request: Request) -> dict[str, str]:
    """Reset all stored games and all-time records (FR-REC-09)."""
    request.app.state.storage.reset_records()
    for sess in request.app.state.sessions.values():
        sess.reset_records()
    return {"status": "reset"}


@router.get("/games")
def list_games(
    request: Request,
    player: str | None = None,
    agent: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List stored games filtered by player, agent, and status."""
    rows = request.app.state.storage.list_games(
        player=player, agent_name=agent, status=status, limit=limit
    )
    return {"games": rows}


@router.post("/sweeps", status_code=201)
def start_sweep(space: SearchSpace, request: Request) -> dict[str, Any]:
    """Submit a search space and start a hyperparameter sweep."""
    state = request.app.state
    hub = state.hub
    active: LiveSession | None = state.active_session

    def _emit(evt: dict[str, Any]) -> None:
        """Publish a sweep event to its corresponding WebSocket channel."""
        sid = evt.get("sweep_id")
        if sid:
            hub.publish(f"sweep:{sid}", evt)

    runner = SweepRunner(state.storage, _emit)
    if active is not None:
        active.set_paused_for_sweep(True)
    try:
        sweep_id = runner.start_async(
            space,
            on_done=(lambda: active.set_paused_for_sweep(False)) if active else None,
        )
    except ValueError as exc:
        if active is not None:
            active.set_paused_for_sweep(False)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.sweeps[sweep_id] = runner
    return {"sweep_id": sweep_id, "total_runs": space.run_count()}


@router.get("/sweeps/{sweep_id}")
def get_sweep(sweep_id: str, request: Request) -> dict[str, Any]:
    """Return stored results of a sweep including all runs and epochs."""
    sweep = request.app.state.storage.get_sweep(sweep_id)
    if sweep is None:
        raise HTTPException(status_code=404, detail="SWEEP_NOT_FOUND")
    return dict(sweep)


@router.delete("/sweeps/{sweep_id}")
def cancel_sweep(sweep_id: str, request: Request) -> dict[str, str]:
    """Cancel a running sweep (FR-EXP-11)."""
    runner: SweepRunner | None = request.app.state.sweeps.get(sweep_id)
    if runner is not None:
        runner.cancel()
    return {"status": "cancelling"}


@router.websocket("/sweeps/{sweep_id}/stream")
async def sweep_stream(websocket: WebSocket, sweep_id: str) -> None:
    """Push sweep progress, run_done, and sweep_done events over WebSocket."""
    sweep = websocket.app.state.storage.get_sweep(sweep_id)
    snap = {"type": "snapshot", "sweep": sweep} if sweep is not None else None
    await stream_channel(
        websocket,
        websocket.app.state.hub,
        f"sweep:{sweep_id}",
        initial_snapshot=snap,
    )


@router.get("/runs/{run_id}/model")
def download_model(run_id: str, request: Request) -> FileResponse:
    """Download a trained run's PyTorch model file."""
    run = request.app.state.storage.get_run(run_id)
    if run is None or not run.get("model_path"):
        raise HTTPException(status_code=404, detail="MODEL_NOT_FOUND")
    path = Path(run["model_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="MODEL_FILE_MISSING")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")
