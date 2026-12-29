"""Backend abstraction uniting LocalBackend (worker process) and ServiceBackend (REST+WS).

Implements sections 3.2 (ARC-01, ARC-02), 3.9 (D-03, D-10, D-13), and 9.7.
Imports ONLY ``core.config`` and ``core.messages`` from ``nettrainer.core`` (ARC-06).
"""

from __future__ import annotations

import json
import multiprocessing
import time
from typing import Any

from PySide6.QtCore import QByteArray, QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWebSockets import QWebSocket

from nettrainer._bootstrap import run_worker_bootstrap
from nettrainer.core.config import AppSettings, SearchSpace, SessionConfig
from nettrainer.core.messages import CommandMessage, ErrorEvent, coalesce_events, parse_event

# Pipe drain budget per UI tick (NFR-UI-04: no UI task above 10 ms).
DRAIN_BUDGET_S = 0.004
DRAIN_MAX_EVENTS = 500

# Event type -> TrainerBackend signal name. A test asserts every EVENT_TYPES entry is mapped.
EVENT_SIGNALS: dict[str, str] = {
    "ready": "ready",
    "snapshot": "snapshot",
    "move": "move_played",
    "game_over": "game_over",
    "record": "record_set",
    "sweep_progress": "sweep_progress",
    "run_done": "run_done",
    "sweep_done": "sweep_done",
    "mcp_status": "mcp_status",
    "error": "failed",
    "lens": "lens_updated",
}


class TrainerBackend(QObject):
    """Abstract backend contract used by all GUI views (section 9.7)."""

    ready = Signal(object)
    snapshot = Signal(object)
    move_played = Signal(object)
    game_over = Signal(object)
    record_set = Signal(object)
    sweep_progress = Signal(object)
    run_done = Signal(object)
    sweep_done = Signal(object)
    mcp_status = Signal(object)
    lens_updated = Signal(object)
    failed = Signal(object)
    connection_changed = Signal(bool)

    def start_backend(self) -> None:
        """Start the underlying worker process or service connection."""
        ...

    def stop_backend(self) -> None:
        """Stop the backend and release sockets or subprocess handles."""
        ...

    def configure(self, settings: AppSettings) -> None:
        """Apply updated application settings to the running backend."""
        ...

    def create_session(self, config: SessionConfig) -> None:
        """Create a new live training session from ``config``."""
        ...

    def update_session(self, changes: dict[str, Any]) -> None:
        """Patch live session parameters while running or paused."""
        ...

    def run(self) -> None:
        """Start or resume continuous gameplay and training."""
        ...

    def pause(self) -> None:
        """Pause continuous gameplay and training."""
        ...

    def step(self, move: int | None = None) -> None:
        """Advance one move (teacher/network when ``move`` is None, else human direction)."""
        ...

    def start_sweep(self, space: SearchSpace) -> None:
        """Launch an asynchronous hyperparameter sweep over ``space``."""
        ...

    def cancel_sweep(self) -> None:
        """Request cancellation of the active hyperparameter sweep."""
        ...

    def set_agents_allowed(self, allowed: bool) -> None:
        """Enable or disable the embedded local MCP server for AI agents."""
        ...

    def load_model(self, path: str) -> None:
        """Load saved model weights from ``path`` into the live session."""
        ...

    def reset_records(self) -> None:
        """Clear stored games and all-time records."""
        ...

    events_received = 0
    events_dispatched = 0

    def signal_for(self, event_type: str) -> Any:
        """Return the Qt signal that carries events of ``event_type`` (or ``None``)."""
        name = EVENT_SIGNALS.get(event_type)
        return getattr(self, name) if name is not None else None

    def _dispatch_event_dict(self, data: dict[str, Any]) -> None:
        """Validate a raw event dictionary and emit its mapped Qt signal."""
        try:
            evt = parse_event(data)
        except ValueError:
            return
        signal = self.signal_for(str(data.get("type")))
        if signal is not None:
            signal.emit(evt)


class LocalBackend(TrainerBackend):
    """Runs core + PyTorch in a single spawned worker process over a pipe (ARC-01, D-10)."""

    def __init__(self, settings: AppSettings, parent: QObject | None = None) -> None:
        """Initialize the spawn context and 16 ms pipe-polling timer."""
        super().__init__(parent)
        self._settings = settings
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: Any = None
        self._conn: Any = None
        self._ready_received = False
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(16)
        self._poll_timer.timeout.connect(self._poll_pipe)

    def start_backend(self) -> None:
        """Spawn the worker subprocess and begin polling its event pipe."""
        if self._proc is not None and self._proc.is_alive():
            return
        self._ready_received = False
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        self._conn = parent_conn
        self._proc = self._ctx.Process(
            target=run_worker_bootstrap,
            args=(child_conn, self._settings.model_dump()),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()
        self._poll_timer.start()

    def stop_backend(self) -> None:
        """Send shutdown, close the pipe, and join or terminate the worker process."""
        self._poll_timer.stop()
        self._ready_received = False
        if self._conn is not None:
            try:
                self._send("shutdown", {})
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
        self.connection_changed.emit(False)

    def _send(self, cmd: str, payload: dict[str, Any]) -> None:
        """Serialize and send a command message to the worker process."""
        if self._conn is None:
            return
        msg = CommandMessage(cmd=cmd, payload=payload)  # type: ignore[arg-type]
        try:
            self._conn.send(msg.model_dump())
        except (BrokenPipeError, EOFError, OSError):
            self.connection_changed.emit(False)
            self.failed.emit(ErrorEvent(code="WORKER_CRASHED"))

    def _poll_pipe(self) -> None:
        """Drain the pipe within a fixed time budget and render once per frame.

        Everything readable within ``DRAIN_BUDGET_S`` is read, then coalesced with
        :func:`coalesce_events` (latest training move per game, critical events always
        kept in order) before dispatch. Leftovers are read on the next tick, never
        discarded. Previously up to 20 events were each fully rendered per tick, which
        built a backlog of stale moves and blocked the UI thread for up to a second.
        """
        if self._conn is None:
            return
        batch: list[dict[str, Any]] = []
        deadline = time.perf_counter() + DRAIN_BUDGET_S
        while len(batch) < DRAIN_MAX_EVENTS:
            try:
                if not self._conn.poll(0):
                    break
                batch.append(self._conn.recv())
            except (EOFError, BrokenPipeError, OSError):
                self._poll_timer.stop()
                self._dispatch_batch(batch)
                self.connection_changed.emit(False)
                self.failed.emit(ErrorEvent(code="WORKER_CRASHED"))
                return
            if time.perf_counter() >= deadline:
                break
        self._dispatch_batch(batch)

    def _dispatch_batch(self, batch: list[dict[str, Any]]) -> None:
        """Coalesce a drained pipe batch and emit each resulting event."""
        self.events_received += len(batch)
        for data in coalesce_events(batch):
            self.events_dispatched += 1
            if not self._ready_received and data.get("type") in {"ready", "snapshot"}:
                self._ready_received = True
                self.connection_changed.emit(True)
            self._dispatch_event_dict(data)

    def configure(self, settings: AppSettings) -> None:
        """Forward updated application settings to the worker process."""
        self._settings = settings
        self._send("configure", settings.model_dump())

    def create_session(self, config: SessionConfig) -> None:
        """Send a ``create_session`` command with ``config`` to the worker."""
        self._send("create_session", config.model_dump())

    def update_session(self, changes: dict[str, Any]) -> None:
        """Send partial session updates to the worker."""
        self._send("update_session", changes)

    def run(self) -> None:
        """Resume continuous play in the worker process."""
        self._send("run", {})

    def pause(self) -> None:
        """Pause continuous play in the worker process."""
        self._send("pause", {})

    def step(self, move: int | None = None) -> None:
        """Execute a single move in the worker process."""
        self._send("step", {"move": move})

    def start_sweep(self, space: SearchSpace) -> None:
        """Start a hyperparameter sweep in the worker process."""
        self._send("start_sweep", space.model_dump())

    def cancel_sweep(self) -> None:
        """Cancel the running sweep in the worker process."""
        self._send("cancel_sweep", {})

    def set_agents_allowed(self, allowed: bool) -> None:
        """Toggle the worker's embedded MCP HTTP server."""
        self._send("set_agents_allowed", {"allowed": allowed})

    def load_model(self, path: str) -> None:
        """Instruct the worker to load model weights from ``path``."""
        self._send("load_model", {"path": path})

    def reset_records(self) -> None:
        """Instruct the worker to clear stored games and records."""
        self._send("reset_records", {})


class ServiceBackend(TrainerBackend):
    """Connects to the FastAPI training service over REST and QWebSocket (sections 9.2–9.6)."""

    def __init__(self, base_url: str, parent: QObject | None = None) -> None:
        """Configure HTTP client, session/sweep WebSockets, and reconnect backoff."""
        super().__init__(parent)
        self._base_url = base_url.rstrip("/")
        self._nam = QNetworkAccessManager(self)
        self._session_ws = QWebSocket()
        self._sweep_ws = QWebSocket()
        self._session_id: str | None = None
        self._sweep_id: str | None = None
        self._reconnect_ms = 500
        self._reconnect_timer = QTimer(self)
        self._reconnect_timer.setSingleShot(True)
        self._reconnect_timer.timeout.connect(self._reconnect_session_ws)

        self._session_ws.textMessageReceived.connect(self._on_ws_text)
        self._session_ws.connected.connect(self._on_ws_connected)
        self._session_ws.disconnected.connect(self._on_ws_disconnected)
        self._sweep_ws.textMessageReceived.connect(self._on_ws_text)

    def _ws_url(self, path: str) -> QUrl:
        """Convert the HTTP base URL plus ``path`` into a ``ws://`` or ``wss://`` URL."""
        ws_base = self._base_url.replace("http://", "ws://").replace("https://", "wss://")
        return QUrl(f"{ws_base}{path}")

    def _rest(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        on_done: Any = None,
    ) -> None:
        """Send an asynchronous JSON REST request and invoke ``on_done`` on success."""
        req = QNetworkRequest(QUrl(f"{self._base_url}{path}"))
        req.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        payload = QByteArray(json.dumps(body).encode("utf-8")) if body is not None else QByteArray()

        if method == "GET":
            reply = self._nam.get(req)
        elif method == "POST":
            reply = self._nam.post(req, payload)
        elif method == "PATCH":
            reply = self._nam.sendCustomRequest(req, b"PATCH", payload)
        elif method == "DELETE":
            reply = self._nam.deleteResource(req)
        else:
            return

        def _finished() -> None:
            """Update connection state and pass parsed JSON response to ``on_done``."""
            if reply.error() != QNetworkReply.NetworkError.NoError:
                self.connection_changed.emit(False)
                if method == "POST" and path == "/sessions":
                    self.failed.emit(
                        ErrorEvent(code="SERVICE_UNREACHABLE", params={"url": self._base_url})
                    )
            elif on_done is not None:
                raw = bytes(reply.readAll().data())
                if raw:
                    try:
                        on_done(json.loads(raw.decode("utf-8")))
                    except json.JSONDecodeError:
                        pass
            reply.deleteLater()

        reply.finished.connect(_finished)

    def start_backend(self) -> None:
        """Open a default live session on the remote service."""
        self.create_session(SessionConfig())

    def stop_backend(self) -> None:
        """Cancel reconnect timers and close both WebSocket streams."""
        self._reconnect_timer.stop()
        self._session_ws.close()
        self._sweep_ws.close()
        self.connection_changed.emit(False)

    def _on_ws_connected(self) -> None:
        """Reset reconnect backoff and report the service as connected."""
        self._reconnect_ms = 500
        self.connection_changed.emit(True)

    def _on_ws_disconnected(self) -> None:
        """Report disconnection and schedule exponential-backoff reconnection."""
        self.connection_changed.emit(False)
        if self._session_id is not None:
            self._reconnect_timer.start(self._reconnect_ms)
            self._reconnect_ms = min(self._reconnect_ms * 2, 10000)

    def _reconnect_session_ws(self) -> None:
        """Reopen the active session's WebSocket stream."""
        if self._session_id is not None:
            self._session_ws.open(self._ws_url(f"/sessions/{self._session_id}/stream"))

    def _on_ws_text(self, text: str) -> None:
        """Parse an incoming WebSocket JSON frame and dispatch its event."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return
        self._dispatch_event_dict(data)

    def configure(self, settings: AppSettings) -> None:
        """Update the target FastAPI service base URL."""
        self._base_url = settings.service_url.rstrip("/")

    def create_session(self, config: SessionConfig) -> None:
        """POST a new session and subscribe to its WebSocket event stream."""

        def _created(resp: dict[str, Any]) -> None:
            """Store the returned session ID and open its event stream."""
            self._session_id = resp.get("session_id")
            if self._session_id:
                self._session_ws.open(self._ws_url(f"/sessions/{self._session_id}/stream"))

        self._rest("POST", "/sessions", config.model_dump(), on_done=_created)

    def update_session(self, changes: dict[str, Any]) -> None:
        """PATCH the active session on the remote service."""
        if self._session_id:
            self._rest("PATCH", f"/sessions/{self._session_id}", changes)

    def run(self) -> None:
        """POST ``/run`` for the active remote session."""
        if self._session_id:
            self._rest("POST", f"/sessions/{self._session_id}/run")

    def pause(self) -> None:
        """POST ``/pause`` for the active remote session."""
        if self._session_id:
            self._rest("POST", f"/sessions/{self._session_id}/pause")

    def step(self, move: int | None = None) -> None:
        """POST a single move step to the active remote session."""
        if self._session_id:
            self._rest("POST", f"/sessions/{self._session_id}/step", {"move": move})

    def start_sweep(self, space: SearchSpace) -> None:
        """POST a new sweep and subscribe to its WebSocket progress stream."""

        def _started(resp: dict[str, Any]) -> None:
            """Store the returned sweep ID and open its event stream."""
            self._sweep_id = resp.get("sweep_id")
            if self._sweep_id:
                self._sweep_ws.open(self._ws_url(f"/sweeps/{self._sweep_id}/stream"))

        self._rest("POST", "/sweeps", space.model_dump(), on_done=_started)

    def cancel_sweep(self) -> None:
        """Send DELETE to cancel the active remote sweep."""
        if self._sweep_id:
            self._rest("DELETE", f"/sweeps/{self._sweep_id}")

    def set_agents_allowed(self, allowed: bool) -> None:
        """No-op in service mode where MCP is gated by ``NETTRAINER_MCP_TOKEN``."""
        # In service mode, MCP is configured via NETTRAINER_MCP_TOKEN on the container
        pass

    def load_model(self, path: str) -> None:
        """No-op in service mode (remote model upload is not exposed via REST)."""
        pass

    def reset_records(self) -> None:
        """Send DELETE ``/records`` to clear remote stored games and records."""
        self._rest("DELETE", "/records")
