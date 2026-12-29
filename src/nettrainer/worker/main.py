"""Local worker process entry point (D-10, ARC-01, ARC-03).

Runs PyTorch, engine, teacher, live session, sweeps, and optional local MCP HTTP server
in a separate OS process communicating with the Qt UI over a multiprocessing pipe.
"""

from __future__ import annotations

import logging
import socket
import threading
from multiprocessing.connection import Connection
from typing import Any

from nettrainer import __version__
from nettrainer.core.config import (
    AppSettings,
    SearchSpace,
    SessionConfig,
    default_threads,
    resolve_data_dir,
)
from nettrainer.core.games import GameManager
from nettrainer.core.messages import (
    CommandMessage,
    ErrorEvent,
    EventSequencer,
    McpStatusEvent,
    ReadyEvent,
    RecordSummary,
)
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage, StorageBusyError


def _is_port_free(port: int) -> bool:
    """Return True if TCP ``port`` on loopback can be bound right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def run_worker(
    conn: Connection,
    initial_settings: dict[str, Any] | str | None = None,
) -> None:
    """Main loop of the local worker process."""
    send_lock = threading.Lock()
    # Single transport-level sequencer: every event leaving the worker gets a strictly
    # increasing ``seq`` regardless of which producer (session, sweep, MCP) created it.
    sequencer = EventSequencer()

    def emit(event: dict[str, Any]) -> None:
        """Stamp ``event`` with the next sequence number and send it over the pipe."""
        with send_lock:
            sequencer.stamp(event)
            try:
                conn.send(event)
            except (BrokenPipeError, EOFError, OSError):
                pass

    if isinstance(initial_settings, dict):
        settings = AppSettings.model_validate(initial_settings)
    elif isinstance(initial_settings, str):
        settings = AppSettings(data_dir=initial_settings)
    else:
        settings = AppSettings()

    resolved_dir = resolve_data_dir(settings.data_dir)
    settings.data_dir = str(resolved_dir)
    storage = Storage(resolved_dir)
    if not storage.writable:
        emit(
            ErrorEvent(
                code="DATA_DIR_NOT_WRITABLE",
                params={"path": str(resolved_dir)},
            ).model_dump()
        )

    threads = settings.threads if settings.threads is not None else default_threads()
    game_manager = GameManager(
        storage,
        default_win_target=settings.win_target,
        hints_allowed=settings.mcp.hints,
        max_open_games=settings.mcp.max_open_games,
    )
    session_cfg = SessionConfig()
    session_cfg.game.win_target = settings.win_target
    session_cfg.train.threads = threads
    session: LiveSession | None = LiveSession(
        session_cfg, storage, game_manager, emit, defer_torch=True
    )
    mcp_server: Any = None
    mcp_http: Any = None
    sweep_runner: Any = None

    def ensure_sweep_runner() -> Any:
        """Lazily import and construct ``SweepRunner`` only when a sweep is started."""
        nonlocal sweep_runner
        if sweep_runner is None:
            from nettrainer.core.experiments import SweepRunner

            sweep_runner = SweepRunner(storage, emit=emit, threads=threads)
        return sweep_runner

    def ensure_mcp_server() -> Any:
        """Lazily construct and return the shared MCP server instance."""
        nonlocal mcp_server
        if mcp_server is None:
            from nettrainer.mcpserver.server import NetTrainerMcpServer

            mcp_server = NetTrainerMcpServer(storage, game_manager, teaching_bridge=session)
        return mcp_server

    last_mcp_signature: tuple[Any, ...] | None = None

    def _mcp_signature() -> tuple[Any, ...]:
        """Build a comparable snapshot key for detecting MCP status changes."""
        open_objs = game_manager.list_open_games()
        return (
            mcp_http is not None,
            tuple(sorted((g.game_id, g.agent_name or "", bool(g.teaching)) for g in open_objs)),
        )

    def emit_mcp_status(port_busy: bool = False) -> None:
        """Broadcast current MCP server availability, connected agents, and open games."""
        nonlocal last_mcp_signature
        last_mcp_signature = _mcp_signature()
        enabled = mcp_http is not None
        open_objs = game_manager.list_open_games()
        open_games = [g.state_dict() for g in open_objs]
        agents = sorted({g.agent_name for g in open_objs if g.agent_name})
        teaching_agent = next(
            (g.agent_name for g in open_objs if g.teaching and g.agent_name),
            None,
        )
        emit(
            McpStatusEvent(
                enabled=enabled,
                address=f"http://127.0.0.1:{settings.mcp.port}/mcp" if enabled else None,
                port_busy=port_busy,
                connected_agents=agents,
                open_games=open_games,
                teaching_agent=teaching_agent,
            ).model_dump()
        )

    def toggle_mcp(allowed: bool) -> None:
        """Start or stop the embedded MCP HTTP server according to ``allowed``."""
        nonlocal mcp_http
        if allowed and mcp_http is None:
            if not _is_port_free(settings.mcp.port):
                emit_mcp_status(port_busy=True)
                return
            from nettrainer.mcpserver.http import EmbeddedMcpHttpServer

            try:
                mcp_http = EmbeddedMcpHttpServer(
                    ensure_mcp_server(), settings.mcp.port, settings.mcp.token
                )
                mcp_http.start()
                emit_mcp_status(port_busy=False)
            except Exception as exc:
                logging.exception("Failed to start embedded MCP HTTP server")
                mcp_http = None
                emit_mcp_status(port_busy=True)
                emit(
                    ErrorEvent(
                        code="WORKER_ERROR",
                        params={"detail": f"MCP server disabled: {exc}"},
                    ).model_dump()
                )
        elif not allowed and mcp_http is not None:
            mcp_http.stop()
            mcp_http = None
            emit_mcp_status(port_busy=False)
        else:
            emit_mcp_status(port_busy=False)

    # Emit ReadyEvent once PyTorch and SQLite are initialized (3.5.1)
    rec = storage.get_records(player="teacher", win_target=settings.win_target)
    emit(
        ReadyEvent(
            version=__version__,
            threads=threads,
            records=RecordSummary(
                player="teacher",
                win_target=settings.win_target,
                all_time_score=int(rec["best_score"]),
                all_time_best_tile=int(rec["best_tile"]),
                all_time_longest_game=int(rec["longest_game"]),
                all_time_best_agreement=float(rec["best_agreement"]),
                tile_ladder=rec["tile_ladder"],
                total_games=int(rec["total_games"]),
            ),
        ).model_dump()
    )
    assert session is not None
    session.emit_snapshot()
    if settings.mcp.allowed:
        toggle_mcp(True)

    try:
        while True:
            try:
                # Wake up periodically so agent connects/disconnects reach the UI
                # even when no command arrives (mcp_status freshness).
                if not conn.poll(0.5):
                    if mcp_http is not None and _mcp_signature() != last_mcp_signature:
                        emit_mcp_status()
                    continue
                raw = conn.recv()
            except (EOFError, OSError):
                break

            try:
                cmd_msg = CommandMessage.model_validate(raw)
                cmd = cmd_msg.cmd
                payload = cmd_msg.payload

                if cmd == "shutdown":
                    break

                if cmd == "configure":
                    new_settings = AppSettings.model_validate(payload)
                    old_port = settings.mcp.port
                    old_token = settings.mcp.token
                    settings = new_settings
                    game_manager.hints_allowed = settings.mcp.hints
                    game_manager.default_win_target = settings.win_target
                    if session is not None:
                        session.update(
                            {
                                "threads": settings.threads,
                                "win_target": settings.win_target,
                            }
                        )
                    if settings.threads is not None and sweep_runner is not None:
                        sweep_runner.threads = settings.threads
                    if mcp_http is not None and (
                        settings.mcp.port != old_port or settings.mcp.token != old_token
                    ):
                        toggle_mcp(False)
                    toggle_mcp(settings.mcp.allowed)

                elif cmd == "create_session":
                    if session is not None:
                        session.close()
                    scfg = SessionConfig.model_validate(payload)
                    session = LiveSession(scfg, storage, game_manager, emit, defer_torch=True)
                    if mcp_server is not None:
                        mcp_server.teaching_bridge = session
                    session.emit_snapshot()

                elif cmd == "update_session" and session is not None:
                    session.update(payload)

                elif cmd == "run" and session is not None:
                    session.run()

                elif cmd == "pause" and session is not None:
                    session.pause()

                elif cmd == "step" and session is not None:
                    session.step(payload.get("move"))

                elif cmd == "load_model" and session is not None:
                    session.load_model(payload["path"])

                elif cmd == "start_sweep":
                    space = SearchSpace.model_validate(payload)
                    if session is not None:
                        session.pause(for_sweep=True)

                    def _after_sweep() -> None:
                        """Resume the live session paused for this hyperparameter sweep."""
                        if session is not None:
                            session.resume_after_sweep()

                    ensure_sweep_runner().start_async(space, on_done=_after_sweep)

                elif cmd == "cancel_sweep":
                    if sweep_runner is not None:
                        sweep_runner.cancel()

                elif cmd == "set_agents_allowed":
                    settings.mcp.allowed = bool(payload.get("allowed", False))
                    toggle_mcp(settings.mcp.allowed)

                elif cmd == "reset_records":
                    storage.reset_records()
                    if session is not None:
                        session.emit_snapshot()

            except StorageBusyError:
                emit(ErrorEvent(code="STORAGE_BUSY").model_dump())
            except Exception as exc:
                logging.exception("Worker command failed")
                emit(ErrorEvent(code="WORKER_ERROR", params={"detail": str(exc)}).model_dump())

    finally:
        if sweep_runner is not None:
            sweep_runner.cancel()
        if mcp_http is not None:
            mcp_http.stop()
        if session is not None:
            session.close()
        game_manager.flush_all()
        storage.close()


def main() -> int:
    """Standalone entry point placeholder for packaging."""
    print("nettrainer-worker is started internally by the GUI process.")
    return 0
