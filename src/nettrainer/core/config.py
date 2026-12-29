"""Typed configuration models and environment resolution for 2048 Net Trainer."""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

WinTarget = Literal[2048, 4096, 8192, 16384, 32768]
TeacherKind = Literal["corner", "score", "space", "playouts", "human", "agent"]
HeuristicKind = Literal["corner", "score", "space", "playouts"]
OptimizerKind = Literal["sgd", "momentum", "adam", "adamw"]
PlayerKind = Literal["teacher", "network", "human", "agent"]
ThemeKind = Literal["system", "light", "dark"]
LanguageKind = Literal["de", "en", "fr"]
RunMode = Literal["local", "service"]
LogLevel = Literal["debug", "info", "warning", "error"]


def default_threads() -> int:
    """Return CPU cores minus one (at least 1) so one core stays free for the UI.

    Example:
        >>> default_threads() >= 1
        True
    """
    env_val = os.environ.get("NETTRAINER_THREADS")
    if env_val is not None:
        try:
            parsed = int(env_val)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    cores = os.cpu_count() or 2
    return max(1, cores - 1)


def resolve_data_dir(configured: str | None = None) -> Path:
    """Resolve the application data folder according to platform conventions and env vars.

    Precedence:
    1. ``NETTRAINER_DATA_DIR`` (or legacy ``DATA_DIR`` inside Docker)
    2. Explicit ``configured`` path
    3. Platform default (``%APPDATA%\\NetTrainer`` on Windows,
       ``~/Library/Application Support/NetTrainer`` on macOS,
       ``~/.local/share/NetTrainer`` on Linux).

    Example:
        >>> isinstance(resolve_data_dir(), Path)
        True
    """
    env_dir = os.environ.get("NETTRAINER_DATA_DIR") or os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    if configured:
        return Path(configured)
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "NetTrainer"
        return Path.home() / "AppData" / "Roaming" / "NetTrainer"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "NetTrainer"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "NetTrainer"
    return Path.home() / ".local" / "share" / "NetTrainer"


def generate_mcp_token() -> str:
    """Generate a cryptographically secure bearer token for the local MCP HTTP endpoint.

    Example:
        >>> len(generate_mcp_token()) >= 32
        True
    """
    return secrets.token_urlsafe(32)


class NetConfig(BaseModel):
    """Neural network architecture configuration (1 to 4 hidden layers, 2 to 128 neurons each).

    Example:
        >>> NetConfig(hidden=[32, 16]).hidden
        [32, 16]
    """

    hidden: list[int] = Field(default_factory=lambda: [32, 16])

    @field_validator("hidden")
    @classmethod
    def validate_hidden(cls, value: list[int]) -> list[int]:
        """Ensure 1 to 4 hidden layers, each with 2 to 128 neurons."""
        if not (1 <= len(value) <= 4):
            raise ValueError("hidden must have between 1 and 4 layers")
        for width in value:
            if not (2 <= width <= 128):
                raise ValueError("each hidden layer must have between 2 and 128 neurons")
        return value


class TeacherConfig(BaseModel):
    """Teacher selection and look-ahead depth (1 to 10 moves).

    Example:
        >>> TeacherConfig(kind="corner", depth=3).depth
        3
    """

    kind: TeacherKind = "corner"
    depth: int = Field(default=3, ge=1, le=10)


class GameConfig(BaseModel):
    """Game rules configuration.

    Example:
        >>> GameConfig().win_target
        32768
    """

    win_target: WinTarget = 32768


class TrainConfig(BaseModel):
    """Training hyperparameters for live sessions and experiments.

    Example:
        >>> TrainConfig().optimizer
        'adam'
    """

    optimizer: OptimizerKind = "adam"
    lr: float = Field(default=0.003, gt=0.0, le=1.0)
    batch_size: int = Field(default=32, ge=1, le=512)
    steps_per_move: int = Field(default=4, ge=1, le=16)
    buffer_size: int = Field(default=3000, ge=1, le=10000)
    deduplicate_buffer: bool = True
    augment_symmetries: bool = False
    epochs: int = Field(default=15, ge=1, le=300)
    seed: int = 42
    threads: int | None = Field(default=None, ge=1)

    def effective_threads(self) -> int:
        """Return the concrete number of CPU threads to use."""
        return self.threads if self.threads is not None else default_threads()


class McpConfig(BaseModel):
    """Configuration for the local MCP server endpoint.

    Example:
        >>> McpConfig().port
        8765
    """

    allowed: bool = False
    port: int = Field(default=8765, ge=1024, le=65535)
    token: str = Field(default_factory=generate_mcp_token)
    hints: bool = True
    max_open_games: int = Field(default=16, ge=1, le=64)

    @classmethod
    def from_env(cls, base: McpConfig | None = None) -> McpConfig:
        """Apply environment variable overrides to an McpConfig."""
        cfg = (base or cls()).model_copy()
        port_env = os.environ.get("NETTRAINER_MCP_PORT")
        if port_env:
            cfg.port = int(port_env)
        token_env = os.environ.get("NETTRAINER_MCP_TOKEN")
        if token_env:
            cfg.token = token_env
        hints_env = os.environ.get("NETTRAINER_MCP_HINTS")
        if hints_env is not None:
            cfg.hints = hints_env.strip().lower() not in {"0", "false", "no", "off"}
        return cfg


class SearchSpace(BaseModel):
    """Hyperparameter search space for a cross-product experiment sweep.

    Example:
        >>> s = SearchSpace(
        ...     optimizer=["adam", "sgd"],
        ...     lr=[0.003],
        ...     batch_size=[32],
        ...     hidden=[[32, 16]],
        ...     epochs=[5],
        ...     teacher=["corner"],
        ...     depth=[2],
        ... )
        >>> s.run_count()
        2
    """

    optimizer: list[OptimizerKind] = Field(default_factory=lambda: ["adam"])  # type: ignore[arg-type]
    lr: list[float] = Field(default_factory=lambda: [0.003])
    batch_size: list[int] = Field(default_factory=lambda: [32])
    hidden: list[list[int]] = Field(default_factory=lambda: [[32, 16]])
    epochs: list[int] = Field(default_factory=lambda: [15])
    teacher: list[HeuristicKind] = Field(default_factory=lambda: ["corner"])  # type: ignore[arg-type]
    depth: list[int] = Field(default_factory=lambda: [3])
    samples: int = Field(default=3000, ge=50, le=100000)
    seed: int = 42
    seeds: list[int] | None = None
    win_target: WinTarget = 32768
    max_runs: int = Field(default=300, ge=1, le=10000)

    @field_validator("lr")
    @classmethod
    def validate_lrs(cls, values: list[float]) -> list[float]:
        """Require a non-empty list of learning rates in ``(0, 1]``."""
        if not values:
            raise ValueError("lr list must not be empty")
        for v in values:
            if not (0.0 < v <= 1.0):
                raise ValueError("learning rate must be in (0, 1]")
        return values

    @field_validator("batch_size")
    @classmethod
    def validate_batches(cls, values: list[int]) -> list[int]:
        """Require a non-empty list of batch sizes in ``[1, 512]``."""
        if not values:
            raise ValueError("batch_size list must not be empty")
        for v in values:
            if not (1 <= v <= 512):
                raise ValueError("batch_size must be in [1, 512]")
        return values

    @field_validator("epochs")
    @classmethod
    def validate_epochs(cls, values: list[int]) -> list[int]:
        """Require a non-empty list of epoch counts in ``[1, 300]``."""
        if not values:
            raise ValueError("epochs list must not be empty")
        for v in values:
            if not (1 <= v <= 300):
                raise ValueError("epochs must be in [1, 300]")
        return values

    @field_validator("hidden")
    @classmethod
    def validate_hiddens(cls, values: list[list[int]]) -> list[list[int]]:
        """Require a non-empty list of architectures valid under ``NetConfig``."""
        if not values:
            raise ValueError("hidden list must not be empty")
        for arch in values:
            NetConfig(hidden=arch)
        return values

    @field_validator("depth")
    @classmethod
    def validate_depths(cls, values: list[int]) -> list[int]:
        """Require a non-empty list of teacher look-ahead depths in ``[1, 10]``."""
        if not values:
            raise ValueError("depth list must not be empty")
        for d in values:
            if not (1 <= d <= 10):
                raise ValueError("depth must be in [1, 10]")
        return values

    def effective_seeds(self) -> list[int]:
        """Return the list of seeds to run per combination."""
        if self.seeds:
            return list(self.seeds)
        return [self.seed]

    def run_count(self) -> int:
        """Return the total number of runs in the cross product."""
        return (
            len(self.optimizer)
            * len(self.lr)
            * len(self.batch_size)
            * len(self.hidden)
            * len(self.epochs)
            * len(self.teacher)
            * len(self.depth)
            * len(self.effective_seeds())
        )


class LensConfig(BaseModel):
    """Learning Lens settings (regret-aware evaluation on held-out exam positions).

    Example:
        >>> LensConfig().exam_size
        160
    """

    enabled: bool = True
    exam_size: int = Field(default=160, ge=16, le=2000)
    exam_seed: int = 2048
    eval_every_moves: int = Field(default=100, ge=10, le=100000)
    min_interval_s: float = Field(default=2.0, ge=0.2, le=600.0)
    # Reference teacher when the live teacher is a human or an AI agent.
    fallback_teacher: Literal["corner", "score", "space", "playouts"] = "corner"
    fallback_depth: int = Field(default=2, ge=1, le=10)


class SessionConfig(BaseModel):
    """Full configuration for creating a live training session."""

    net: NetConfig = Field(default_factory=NetConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    game: GameConfig = Field(default_factory=GameConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    player: PlayerKind = "teacher"
    speed: float = Field(default=0.5, ge=0.0, le=1.0)
    show_human_prediction: bool = True
    lens: LensConfig = Field(default_factory=LensConfig)


class AppSettings(BaseModel):
    """Top-level application settings shared between UI and backend."""

    data_dir: str | None = None
    threads: int | None = Field(default=None, ge=1)
    log_level: LogLevel = "info"
    win_target: WinTarget = 32768
    run_mode: RunMode = "local"
    service_url: str = "http://127.0.0.1:8000"
    theme: ThemeKind = "system"
    language: LanguageKind = "de"
    reduce_motion: bool = False
    mcp: McpConfig = Field(default_factory=McpConfig)
