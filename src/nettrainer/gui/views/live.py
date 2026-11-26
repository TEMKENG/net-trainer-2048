"""Live training tab implementing section 10.2 (FR-LIV-01..11, FR-HUM-01..06, FR-UI-08..09).

Layout ("instrument panel"):

* KPI strip: run state, agreement, loss, score, moves, games and best-tile badges.
* Scene card: 3D network tower (or classic 2D board) with a docked control bar and
  a painted legend that uses the real semantic marks.
* Right column, ordered by how often it is read: last decision, learning progress
  (expanded), teacher, best so far, then the rarely changed training settings.

Every user-visible string goes through the translator; every colour is a theme token.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.messages import LensEvent, MoveEvent, SnapshotEvent
from nettrainer.gui.backend import TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.theme import LIGHT_TOKENS
from nettrainer.gui.views.play import HumanPlayBar
from nettrainer.gui.widgets.board2d import Board2DWidget
from nettrainer.gui.widgets.common import (
    KpiTile,
    LegendWidget,
    ProbabilityBars,
    StatusDot,
    caption,
    divider,
    make_icon,
)
from nettrainer.gui.widgets.curve import LearningCurveWidget
from nettrainer.gui.widgets.lens_panel import LearningLensPanel
from nettrainer.gui.widgets.net3d import Network3DWidget
from nettrainer.gui.widgets.records import BestTileBar, RecordsPanel, TileLadderWidget

DIRECTION_KEYS = ("Up", "Down", "Left", "Right")
PANEL_REFRESH_HZ = 10
_ARROWS = ("↑", "↓", "←", "→")


def speed_label_key(value: int) -> str:
    """Return the translation key describing a speed slider position (0–100)."""
    if value >= 95:
        return "Turbo"
    if value >= 70:
        return "Fast"
    if value >= 35:
        return "Normal"
    if value > 0:
        return "Slow"
    return "Step by step"


class CollapsiblePanel(QFrame):
    """Card with a clickable header (chevron + title) and a contextual help button."""

    help_requested = Signal(str)

    def __init__(
        self,
        title: str,
        anchor: str,
        collapsed: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("panel", True)
        self._anchor = anchor
        self._collapsed = collapsed
        self._title_text = title

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 8, 10, 10)
        outer.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self._toggle = QPushButton()
        self._toggle.setProperty("variant", "ghost")
        self._toggle.setStyleSheet("text-align: left; font-weight: 600; padding: 4px 2px;")
        self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle.clicked.connect(self._on_toggle)

        self._help_btn = QToolButton()
        self._help_btn.setProperty("variant", "icon")
        self._help_btn.setFixedSize(26, 26)
        self._help_btn.setIconSize(QSize(16, 16))
        self._help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._help_btn.clicked.connect(lambda: self.help_requested.emit(self._anchor))

        hdr.addWidget(self._toggle, 1)
        hdr.addWidget(self._help_btn)
        outer.addLayout(hdr)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 0, 4, 2)
        self.body_layout.setSpacing(8)
        outer.addWidget(self.body)  # parent first: a parentless show() creates a window
        self.body.setVisible(not collapsed)
        self._refresh_header()

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_title(self, title: str) -> None:
        self._title_text = title
        self._refresh_header()

    def set_help_tooltip(self, text: str) -> None:
        self._help_btn.setToolTip(text)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._help_btn.setIcon(make_icon("help", tokens["text_muted"], 16))

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.body.setVisible(not collapsed)
        self._refresh_header()

    def _refresh_header(self) -> None:
        self._toggle.setText(f"{'▸' if self._collapsed else '▾'}  {self._title_text}")

    def _on_toggle(self) -> None:
        self.set_collapsed(not self._collapsed)


class LiveTrainingView(QWidget):
    """The Live training tab with KPI strip, 3D/2D scene, controls and side panels."""

    help_requested = Signal(str)
    open_settings_requested = Signal()
    activity_changed = Signal(bool)

    def __init__(
        self,
        backend: TrainerBackend,
        translator: Translator,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._tr = translator
        self._tokens: dict[str, str] = dict(LIGHT_TOKENS)
        self._ready = False
        self._running = False
        self._move_counter = 0
        self._hidden_layers: list[int] = [32, 16]
        self._last_move: MoveEvent | None = None
        self._is_2d = False
        self._highlight_pending = False
        self._panel_timer = QTimer(self)
        self._panel_timer.setSingleShot(True)
        self._panel_timer.setInterval(int(1000 / PANEL_REFRESH_HZ))
        self._panel_timer.timeout.connect(self._apply_panels)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self._sweep_banner = caption("", "banner")
        self._sweep_banner.setVisible(False)
        root.addWidget(self._sweep_banner)

        root.addWidget(self._build_kpi_strip())

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setHandleWidth(10)
        root.addWidget(self._splitter, 1)
        self._splitter.addWidget(self._build_scene())
        self._splitter.addWidget(self._build_side_panels())
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        self._splitter.setSizes([780, 400])

        self._layer_spins: list[QSpinBox] = []
        self._rebuild_layer_editors()
        self.retranslate()
        self.apply_theme(self._tokens)

    # ── Construction ────────────────────────────────────────────────────────

    def _build_kpi_strip(self) -> QFrame:
        strip = QFrame()
        strip.setProperty("strip", True)
        lay = QHBoxLayout(strip)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(18)
        self.status_dot = StatusDot()
        self.status_dot.set_bold(True)
        lay.addWidget(self.status_dot)
        lay.addWidget(divider())
        self.kpi_agree = KpiTile("Agreement")
        self.kpi_loss = KpiTile("Loss")
        self.kpi_score = KpiTile("Score")
        self.kpi_moves = KpiTile("Moves")
        self.kpi_games = KpiTile("Games")
        for tile in (self.kpi_agree, self.kpi_loss, self.kpi_score, self.kpi_moves, self.kpi_games):
            lay.addWidget(tile)
        lay.addStretch(1)
        self.best_tile_bar = BestTileBar(self._tr)
        lay.addWidget(self.best_tile_bar)
        return strip

    def _build_scene(self) -> QWidget:
        scene_card = QFrame()
        scene_card.setProperty("card", True)
        lay = QVBoxLayout(scene_card)
        lay.setContentsMargins(1, 1, 1, 10)
        lay.setSpacing(8)

        self._view_stack = QStackedWidget()
        self.net3d = Network3DWidget()
        self.board2d = Board2DWidget()
        self._view_stack.addWidget(self.net3d)
        self._view_stack.addWidget(self.board2d)
        lay.addWidget(self._view_stack, 1)

        self.legend = LegendWidget()
        legend_row = QHBoxLayout()
        legend_row.setContentsMargins(14, 0, 14, 0)
        legend_row.addWidget(self.legend, 1)
        lay.addLayout(legend_row)

        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(12, 0, 12, 0)
        ctrl.setSpacing(8)
        self.start_btn = QPushButton()
        self.start_btn.setProperty("primary", True)
        self.start_btn.setEnabled(False)
        self.start_btn.setMinimumWidth(112)
        self.start_btn.setIconSize(QSize(14, 14))
        self.start_btn.clicked.connect(self.toggle_run)

        self.step_btn = QPushButton()
        self.step_btn.setEnabled(False)
        self.step_btn.setIconSize(QSize(14, 14))
        self.step_btn.clicked.connect(lambda: self._backend.step(None))

        self._speed_caption = caption("", "muted")
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(0, 100)
        self.speed_slider.setValue(50)
        self.speed_slider.setMinimumWidth(140)
        self.speed_slider.setMaximumWidth(260)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        self._speed_value = caption("", "caption")
        self._speed_value.setMinimumWidth(70)

        self._view_3d_btn = QPushButton()
        self._view_2d_btn = QPushButton()
        for btn in (self._view_3d_btn, self._view_2d_btn):
            btn.setCheckable(True)
            btn.setProperty("variant", "pill")
            btn.setIconSize(QSize(14, 14))
        self._view_3d_btn.setChecked(True)
        self._view_3d_btn.clicked.connect(lambda: self._on_view_mode_changed(False))
        self._view_2d_btn.clicked.connect(lambda: self._on_view_mode_changed(True))

        self._reset_cam_btn = QToolButton()
        self._reset_cam_btn.setProperty("variant", "icon")
        self._reset_cam_btn.setFixedSize(30, 30)
        self._reset_cam_btn.setIconSize(QSize(16, 16))
        self._reset_cam_btn.clicked.connect(self.net3d.reset_camera)

        ctrl.addWidget(self.start_btn)
        ctrl.addWidget(self.step_btn)
        ctrl.addSpacing(10)
        ctrl.addWidget(self._speed_caption)
        ctrl.addWidget(self.speed_slider, 1)
        ctrl.addWidget(self._speed_value)
        ctrl.addStretch(0)
        ctrl.addWidget(self._view_3d_btn)
        ctrl.addWidget(self._view_2d_btn)
        ctrl.addWidget(self._reset_cam_btn)
        lay.addLayout(ctrl)

        self.human_bar = HumanPlayBar(self._tr)
        self.human_bar.setVisible(False)
        self.human_bar.move_requested.connect(self._on_human_move)
        self.human_bar.view_mode_changed.connect(self._on_view_mode_changed)
        human_row = QHBoxLayout()
        human_row.setContentsMargins(12, 0, 12, 0)
        human_row.addWidget(self.human_bar)
        lay.addLayout(human_row)
        return scene_card

    def _panel(self, key: str, anchor: str, collapsed: bool) -> CollapsiblePanel:
        panel = CollapsiblePanel(self._tr.tr_text(key), anchor, collapsed=collapsed)
        panel.help_requested.connect(self.help_requested.emit)
        self._panels.append((panel, key))
        return panel

    def _build_side_panels(self) -> QWidget:
        self._panels: list[tuple[CollapsiblePanel, str]] = []
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 4, 0)
        rl.setSpacing(10)

        # 1. Last decision
        self._dec_panel = self._panel("Last decision", "network-view", collapsed=False)
        head = QHBoxLayout()
        self._verdict = StatusDot()
        self._verdict.set_bold(True)
        self._verdict.setVisible(False)
        head.addWidget(self._verdict)
        head.addStretch()
        self._dec_panel.body_layout.addLayout(head)
        self._dec_sentence = caption("", "headline")
        self._dec_sentence.setWordWrap(True)
        self._dec_panel.body_layout.addWidget(self._dec_sentence)
        self.prob_bars = ProbabilityBars()
        self._dec_panel.body_layout.addWidget(self.prob_bars)
        self._regret_lbl = caption("", "caption")
        self._regret_lbl.setWordWrap(True)
        self._dec_panel.body_layout.addWidget(self._regret_lbl)
        rl.addWidget(self._dec_panel)

        # 1b. Learning Lens (regret-aware evaluation on held-out positions)
        self._lens_panel = self._panel("Learning Lens", "learning-lens", collapsed=False)
        self.lens_view = LearningLensPanel(self._tr)
        self._lens_panel.body_layout.addWidget(self.lens_view)
        rl.addWidget(self._lens_panel)

        # 2. Learning progress (expanded: the most informative chart)
        self._prog_panel = self._panel("Progress", "progress", collapsed=False)
        self._prog_summary = caption("", "muted")
        self._prog_summary.setWordWrap(True)
        self._prog_panel.body_layout.addWidget(self._prog_summary)
        self.curve = LearningCurveWidget()
        self.curve.setMinimumHeight(170)
        self._prog_panel.body_layout.addWidget(self.curve)
        self.tile_ladder = TileLadderWidget(self._tr)
        self._prog_panel.body_layout.addWidget(self.tile_ladder)
        rl.addWidget(self._prog_panel)

        # 3. Teacher
        self._teacher_panel = self._panel("Teacher", "teacher", collapsed=False)
        tform = QFormLayout()
        tform.setHorizontalSpacing(12)
        tform.setVerticalSpacing(8)
        self.teacher_combo = QComboBox()
        self._teacher_items = (
            ("Hold the corner", "corner"),
            ("Collect points", "score"),
            ("Make room", "space"),
            ("Random playouts", "playouts"),
            ("I play", "human"),
            ("AI agent", "agent"),
        )
        for key, data in self._teacher_items:
            self.teacher_combo.addItem(self._tr.tr_text(key), data)
        self.teacher_combo.currentIndexChanged.connect(self._on_teacher_changed)
        self._lbl_teacher = QLabel()
        tform.addRow(self._lbl_teacher, self.teacher_combo)

        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(1, 10)
        self.depth_spin.setValue(3)
        self.depth_spin.valueChanged.connect(lambda v: self._backend.update_session({"depth": v}))
        self._lbl_depth = QLabel()
        tform.addRow(self._lbl_depth, self.depth_spin)

        self.player_combo = QComboBox()
        self.player_combo.addItem(self._tr.tr_text("Teacher"), "teacher")
        self.player_combo.addItem(self._tr.tr_text("Network"), "network")
        self.player_combo.currentIndexChanged.connect(
            lambda: self._backend.update_session({"player": self.player_combo.currentData()})
        )
        self._lbl_player = QLabel()
        tform.addRow(self._lbl_player, self.player_combo)

        self._agent_setup_btn = QPushButton()
        self._agent_setup_btn.setVisible(False)
        self._agent_setup_btn.clicked.connect(self.open_settings_requested.emit)
        tform.addRow("", self._agent_setup_btn)
        self._teacher_panel.body_layout.addLayout(tform)
        rl.addWidget(self._teacher_panel)

        # 4. Best so far
        self._records_host = self._panel("Best so far", "records", collapsed=True)
        self.records_panel = RecordsPanel(self._tr)
        self.records_panel.reset_requested.connect(self._confirm_reset_records)
        self._records_host.body_layout.addWidget(self.records_panel)
        rl.addWidget(self._records_host)

        # 5. Training settings
        self._train_panel = self._panel("Training", "training", collapsed=True)
        tr_form = QFormLayout()
        tr_form.setHorizontalSpacing(12)
        tr_form.setVerticalSpacing(8)
        self.opt_combo = QComboBox()
        self.opt_combo.addItems(["adam", "adamw", "momentum", "sgd"])
        self.opt_combo.currentTextChanged.connect(lambda v: self._update_training({"optimizer": v}))
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(4)
        self.lr_spin.setRange(0.0001, 1.0)
        self.lr_spin.setSingleStep(0.001)
        self.lr_spin.setValue(0.003)
        self.lr_spin.valueChanged.connect(lambda v: self._update_training({"lr": v}))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 512)
        self.batch_spin.setValue(32)
        self.batch_spin.valueChanged.connect(lambda v: self._update_training({"batch_size": v}))
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 16)
        self.steps_spin.setValue(4)
        self.steps_spin.valueChanged.connect(lambda v: self._update_training({"steps_per_move": v}))
        self.buf_spin = QSpinBox()
        self.buf_spin.setRange(1, 10000)
        self.buf_spin.setValue(3000)
        self.buf_spin.valueChanged.connect(lambda v: self._update_training({"buffer_size": v}))
        self.dedup_cb = QCheckBox()
        self.dedup_cb.setChecked(True)
        self.dedup_cb.toggled.connect(lambda v: self._update_training({"deduplicate_buffer": v}))
        self._train_summary = caption("", "muted")
        self._train_labels = [QLabel() for _ in range(6)]
        for lbl, field in zip(
            self._train_labels,
            (
                self.opt_combo,
                self.lr_spin,
                self.batch_spin,
                self.steps_spin,
                self.buf_spin,
                self._train_summary,
            ),
            strict=True,
        ):
            tr_form.addRow(lbl, field)
        tr_form.addRow("", self.dedup_cb)
        self._train_panel.body_layout.addLayout(tr_form)
        rl.addWidget(self._train_panel)

        # 6. Steps of a move (FR-LIV-11)
        self._steps_panel = self._panel("Steps of a move", "training", collapsed=True)
        self._steps_text = caption("", "muted")
        self._steps_text.setWordWrap(True)
        self._steps_panel.body_layout.addWidget(self._steps_text)
        rl.addWidget(self._steps_panel)

        # 7. Network layout
        self._layout_panel = self._panel("Network layout", "network-layout", collapsed=True)
        self._layer_rows_box = QVBoxLayout()
        self._layout_panel.body_layout.addLayout(self._layer_rows_box)
        layer_btns = QHBoxLayout()
        self._add_layer_btn = QPushButton()
        self._add_layer_btn.clicked.connect(self._add_layer)
        self._rem_layer_btn = QPushButton()
        self._rem_layer_btn.clicked.connect(self._remove_layer)
        self._rebuild_btn = QPushButton()
        self._rebuild_btn.clicked.connect(self._confirm_rebuild)
        layer_btns.addWidget(self._add_layer_btn)
        layer_btns.addWidget(self._rem_layer_btn)
        layer_btns.addStretch()
        layer_btns.addWidget(self._rebuild_btn)
        self._layout_panel.body_layout.addLayout(layer_btns)
        rl.addWidget(self._layout_panel)

        rl.addStretch()
        scroll.setWidget(right)
        return scroll

    # ── Public API ───────────────────────────────────────────────────────────

    def set_backend(self, backend: TrainerBackend) -> None:
        self._backend = backend

    def set_ready(self) -> None:
        self._ready = True
        self.start_btn.setEnabled(True)
        self.step_btn.setEnabled(True)
        self._sync_start_button()

    on_ready = set_ready

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self.apply_theme(tokens)

    def apply_theme(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.net3d.set_tokens(tokens)
        self.board2d.set_tokens(tokens)
        self.curve.set_tokens(tokens)
        self.legend.set_tokens(tokens)
        self.prob_bars.set_tokens(tokens)
        self.lens_view.set_tokens(tokens)
        self.best_tile_bar.set_tokens(tokens)
        self.tile_ladder.set_tokens(tokens)
        for panel, _key in self._panels:
            panel.set_tokens(tokens)
        self.step_btn.setIcon(make_icon("step", tokens["text"], 14))
        self._view_3d_btn.setIcon(
            make_icon("cube", tokens["primary_text" if not self._is_2d else "text"], 14)
        )
        self._view_2d_btn.setIcon(
            make_icon("grid", tokens["primary_text" if self._is_2d else "text"], 14)
        )
        self._reset_cam_btn.setIcon(make_icon("reset", tokens["text_muted"], 16))
        self._sync_start_button()
        self._sync_status()
        self._refresh_decision_text()

    def set_reduce_motion(self, reduce: bool) -> None:
        self.net3d.set_reduce_motion(reduce)
        self.best_tile_bar.set_reduce_motion(reduce)

    def retranslate(self) -> None:
        tr = self._tr.tr_text
        self._sync_start_button()
        self.step_btn.setText(tr("Step"))
        self.step_btn.setToolTip(tr("Play exactly one training move (N)."))
        self.start_btn.setToolTip(tr("Start or pause live training (Space)."))
        self._speed_caption.setText(tr("Speed"))
        self.speed_slider.setToolTip(tr("Adjust training speed from single step to turbo."))
        self._speed_value.setText(tr(speed_label_key(self.speed_slider.value())))
        self._view_3d_btn.setText(tr("3D network"))
        self._view_2d_btn.setText(tr("2D board"))
        self._view_3d_btn.setToolTip(tr("Show the board inside the 3D network tower."))
        self._view_2d_btn.setToolTip(tr("Show the classic 2D board."))
        self._reset_cam_btn.setToolTip(tr("Reset camera (double-click the scene)"))
        self._sweep_banner.setText(
            tr("Live training is paused while an experiment sweep is running.")
        )
        self.kpi_agree.set_caption(tr("Agreement (last 100)"))
        self.kpi_loss.set_caption(tr("Loss"))
        self.kpi_score.set_caption(tr("Score"))
        self.kpi_moves.set_caption(tr("Moves"))
        self.kpi_games.set_caption(tr("Games"))
        for panel, key in self._panels:
            panel.set_title(tr(key))
            panel.set_help_tooltip(tr("Open the user guide for this section."))
        self._lbl_teacher.setText(tr("Teacher"))
        self._lbl_depth.setText(tr("Look-ahead"))
        self._lbl_player.setText(tr("Played by"))
        for idx, (key, _data) in enumerate(self._teacher_items):
            self.teacher_combo.setItemText(idx, tr(key))
        self.player_combo.setItemText(0, tr("Teacher"))
        self.player_combo.setItemText(1, tr("Network"))
        self.teacher_combo.setToolTip(tr("Choose who provides the training labels."))
        self.depth_spin.setToolTip(
            tr("Look-ahead moves simulated by the heuristic teacher (1–10).")
        )
        self.player_combo.setToolTip(tr("Choose whose move is actually played on the board."))
        self._agent_setup_btn.setText(tr("Set up AI agents"))
        for lbl, key in zip(
            self._train_labels,
            ("Optimizer", "Learning rate", "Batch size", "Steps / move", "Buffer size", "Effect"),
            strict=True,
        ):
            lbl.setText(tr(key))
        self.opt_combo.setToolTip(tr("Optimizer rule used to update network weights."))
        self.lr_spin.setToolTip(tr("Learning rate: how far weights move in one step."))
        self.batch_spin.setToolTip(
            tr("Batch size: how many samples the network learns from per step.")
        )
        self.steps_spin.setToolTip(tr("Gradient steps executed after every move."))
        self.buf_spin.setToolTip(tr("Replay buffer capacity: how many recent positions are kept."))
        self.dedup_cb.setText(tr("Reject duplicate boards in buffer"))
        self._add_layer_btn.setText(tr("+ Layer"))
        self._rem_layer_btn.setText(tr("− Layer"))
        self._rebuild_btn.setText(tr("Rebuild network"))
        self.legend.set_labels(
            {
                "activity": tr("Network activity & prediction"),
                "path": tr("Decision path"),
                "teacher": tr("Teacher"),
                "correction": tr("Correction"),
                "inactive": tr("Inactive"),
            }
        )
        self.net3d.set_labels(
            {
                "board": tr("Board"),
                "input": tr("Input · {n} cells"),
                "layer": tr("Layer {i} · {n}"),
                "output": tr("Output · 4 moves"),
                "hint": tr("Drag to rotate · wheel to zoom · double-click to reset"),
            }
        )
        self.prob_bars.set_labels([tr(k) for k in DIRECTION_KEYS])
        self.curve.set_axis_labels(tr("Agreement (%)"), tr("Moves"))
        self.curve.set_series_names(tr("Live agreement"), tr("Exam accuracy"))
        self.lens_view.retranslate()
        self.human_bar.retranslate()
        self.records_panel.retranslate()
        self.best_tile_bar.retranslate()
        self.tile_ladder.retranslate()
        self._rebuild_layer_editors()
        self._refresh_steps_text()
        self._refresh_decision_text()
        self._refresh_progress_text()
        self._sync_status()

    @property
    def is_human_play(self) -> bool:
        return bool(self.teacher_combo.currentData() == "human")

    def is_human_mode(self) -> bool:
        return self.is_human_play

    def toggle_run(self) -> None:
        if not self._ready or self.is_human_play:
            return
        if self._running:
            self._backend.pause()
        else:
            self._backend.run()

    def handle_human_key(self, direction: int) -> None:
        if self.is_human_play:
            self._backend.step(direction)

    play_human_direction = handle_human_key

    # ── Event handlers ───────────────────────────────────────────────────────

    def on_snapshot(self, snap: SnapshotEvent) -> None:
        if not self._ready:
            # The service backend has no ``ready`` event: a snapshot proves the
            # session exists and accepts commands, so enable the controls.
            self.set_ready()
        self._running = snap.running
        self._sweep_banner.setVisible(snap.paused_for_sweep)
        self._sync_start_button()
        self._sync_status()
        self.activity_changed.emit(self._running)

        if snap.hidden_sizes and snap.hidden_sizes != self._hidden_layers:
            self._hidden_layers = list(snap.hidden_sizes)
            self._rebuild_layer_editors()
        self.board2d.set_board(snap.board)
        self.net3d.update_state(
            board=snap.board,
            valid=snap.valid,
            probs=snap.probs,
            activations=snap.activations,
            path=snap.path,
            teacher_path=snap.teacher_path,
            net_move=snap.net_move,
            teacher_move=snap.teacher_move,
            agree=snap.agree,
            hidden_sizes=snap.hidden_sizes,
        )
        self.prob_bars.set_values(
            snap.probs, snap.valid, snap.net_move, snap.teacher_move, snap.agree
        )
        self.best_tile_bar.update_tiles(snap.stats.best_tile, highlight_session=False)
        self.records_panel.update_records(snap.records)
        self.tile_ladder.update_ladder(snap.records.tile_ladder, snap.records.total_games)
        self._update_kpis(snap.stats.agreement, snap.loss, snap.stats)

    def on_move(self, evt: MoveEvent) -> None:
        self._move_counter += 1
        self._last_move = evt
        self.board2d.set_board(evt.board, spawned_cell=evt.spawned_cell)
        self.net3d.update_state(
            board=evt.board,
            prev_board=evt.prev_board or None,
            valid=evt.valid,
            probs=evt.probs,
            activations=evt.activations,
            path=evt.path,
            teacher_path=evt.teacher_path,
            net_move=evt.net_move,
            teacher_move=evt.teacher_move,
            agree=evt.agree,
        )
        mark = evt.stats.best_tile.session if evt.new_session_best_tile else None
        # x = total session moves: correct even when the UI coalesced intermediate moves
        self.curve.append_point(evt.stats.moves, evt.stats.agreement, new_best_tile=mark)
        self._highlight_pending = self._highlight_pending or evt.new_session_best_tile
        # Text panels follow at <= PANEL_REFRESH_HZ: readable, and the UI thread stays
        # free (the 3D scene above still receives every event).
        if not self._panel_timer.isActive():
            self._panel_timer.start()

    def _apply_panels(self) -> None:
        evt = self._last_move
        if evt is None:
            return
        self.prob_bars.set_values(evt.probs, evt.valid, evt.net_move, evt.teacher_move, evt.agree)
        self.best_tile_bar.update_tiles(
            evt.stats.best_tile, highlight_session=self._highlight_pending
        )
        self._highlight_pending = False
        self.records_panel.update_records(evt.records)
        self.tile_ladder.update_ladder(evt.records.tile_ladder, evt.records.total_games)
        self._update_kpis(evt.stats.agreement, evt.loss, evt.stats)
        self._refresh_decision_text()
        self._refresh_progress_text()

    def flush_pending_updates(self) -> None:
        """Apply the latest event to all panels now (tests, screenshots)."""
        self._panel_timer.stop()
        self._apply_panels()
        self.curve.flush_now()

    def on_lens(self, evt: LensEvent) -> None:
        self.lens_view.on_lens(evt)
        self.curve.set_exam_points(self.lens_view.history)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _update_kpis(self, agreement: float, loss: float, stats: object) -> None:
        fmt_f, fmt_i = self._tr.fmt_float, self._tr.fmt_int
        self.kpi_agree.set_value(f"{fmt_f(agreement * 100, 1)}%")
        self.kpi_loss.set_value(fmt_f(loss, 3))
        self.kpi_score.set_value(fmt_i(getattr(stats, "score", 0)))
        self.kpi_moves.set_value(fmt_i(getattr(stats, "moves", 0)))
        self.kpi_games.set_value(fmt_i(getattr(stats, "games", 0)))

    def _refresh_decision_text(self) -> None:
        tr = self._tr.tr_text
        evt = self._last_move
        if evt is None:
            self._dec_sentence.setText(tr("Press Start to begin training."))
            self._verdict.setVisible(False)
            return
        net_name = f"{_ARROWS[evt.net_move]} {tr(DIRECTION_KEYS[evt.net_move])}"
        t_name = f"{_ARROWS[evt.teacher_move]} {tr(DIRECTION_KEYS[evt.teacher_move])}"
        t = self._tokens
        if evt.player == "agent" and evt.agent_name:
            note_part = f": {evt.note}" if evt.note else ""
            self._dec_sentence.setText(
                tr("{agent} played {move}", agent=evt.agent_name, move=t_name) + note_part
            )
        elif evt.agree:
            self._dec_sentence.setText(tr("Both network and teacher picked {move}.", move=t_name))
        else:
            self._dec_sentence.setText(
                tr("Network wanted {net}, teacher picked {teacher}.", net=net_name, teacher=t_name)
            )
        self._verdict.setVisible(True)
        self._regret_lbl.setText(LearningLensPanel.describe_move(evt.lens, self._tr))
        if evt.agree:
            self._verdict.set_state("✓ " + tr("Hit"), t["accent_teacher"], t["text"])
        else:
            self._verdict.set_state("✕ " + tr("Miss"), t["accent_fix"], t["text"])

    def _refresh_progress_text(self) -> None:
        evt = self._last_move
        if evt is None:
            self._prog_summary.setText(
                self._tr.tr_text("Agreement is measured before each training step.")
            )
            return
        self._prog_summary.setText(
            self._tr.tr_text(
                "Buffer {buf} samples · queue {queue}",
                buf=self._tr.fmt_int(evt.stats.buffer_size),
                queue=self._tr.fmt_int(evt.stats.queue),
            )
        )

    def _sync_start_button(self) -> None:
        tr = self._tr.tr_text
        if not self._ready:
            self.start_btn.setText(tr("Loading..."))
            self.start_btn.setIcon(make_icon("play", self._tokens["text_faint"], 14))
        else:
            self.start_btn.setText(tr("Pause") if self._running else tr("Start"))
            self.start_btn.setIcon(
                make_icon("pause" if self._running else "play", self._tokens["primary_text"], 14)
            )

    def _sync_status(self) -> None:
        t, tr = self._tokens, self._tr.tr_text
        if not self._ready:
            self.status_dot.set_state(tr("Starting…"), t["status_off"], t["text"])
        elif self._running:
            self.status_dot.set_state(tr("Training"), t["status_ok"], t["text"])
        else:
            self.status_dot.set_state(tr("Paused"), t["status_warn"], t["text"])

    def _on_speed_changed(self, val: int) -> None:
        speed = val / 100.0
        self.net3d.set_speed(speed)
        self._speed_value.setText(self._tr.tr_text(speed_label_key(val)))
        self._backend.update_session({"speed": speed})

    def _on_teacher_changed(self) -> None:
        kind = self.teacher_combo.currentData()
        is_human = kind == "human"
        is_agent = kind == "agent"
        self.human_bar.setVisible(is_human)
        self.net3d.set_auto_rotate(not is_human)
        self._agent_setup_btn.setVisible(is_agent)
        self.depth_spin.setEnabled(not (is_human or is_agent))
        self.player_combo.setEnabled(not (is_human or is_agent))
        self.start_btn.setEnabled(self._ready and not is_human)
        self._backend.update_session({"teacher": kind})

    def _on_human_move(self, direction: int) -> None:
        self._backend.step(direction)

    def _on_view_mode_changed(self, use_2d: bool) -> None:
        self._is_2d = use_2d
        self._view_stack.setCurrentWidget(self.board2d if use_2d else self.net3d)
        self._view_3d_btn.setChecked(not use_2d)
        self._view_2d_btn.setChecked(use_2d)
        self.human_bar.set_2d_mode(use_2d)
        self.apply_theme(self._tokens)

    def _update_training(self, changes: dict[str, object]) -> None:
        self._backend.update_session(changes)
        self._refresh_steps_text()

    def _refresh_steps_text(self) -> None:
        b = self.batch_spin.value()
        s = self.steps_spin.value()
        buf = self.buf_spin.value()
        lr = self.lr_spin.value()
        opt = self.opt_combo.currentText()
        tr = self._tr.tr_text
        self._train_summary.setText(tr("{n} samples per move ({s} × {b})", n=b * s, s=s, b=b))
        self._steps_text.setText(
            "\n".join(
                [
                    tr("1. Network predicts a move on the current board."),
                    tr("2. Teacher names the correct move."),
                    tr("3. Board + label enter the buffer (capacity {buf}).", buf=buf),
                    tr(
                        "4. Train {s} steps of {b} samples ({opt}, lr={lr}).",
                        s=s,
                        b=b,
                        opt=opt,
                        lr=f"{lr:.4f}",
                    ),
                    tr("5. Play the chosen move and spawn a new tile."),
                ]
            )
        )

    def _rebuild_layer_editors(self) -> None:
        while self._layer_rows_box.count():
            item = self._layer_rows_box.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        self._layer_spins = []
        for idx, width in enumerate(self._hidden_layers):
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel(self._tr.tr_text("Layer {i}", i=idx + 1)))
            sp = QSpinBox()
            sp.setRange(2, 128)
            sp.setValue(width)
            sp.valueChanged.connect(lambda v, i=idx: self._set_layer_width(i, v))
            row.addWidget(sp)
            self._layer_spins.append(sp)
            self._layer_rows_box.addWidget(row_w)

    def _set_layer_width(self, idx: int, width: int) -> None:
        if 0 <= idx < len(self._hidden_layers):
            self._hidden_layers[idx] = width

    def _add_layer(self) -> None:
        if len(self._hidden_layers) < 4:
            self._hidden_layers.append(16)
            self._rebuild_layer_editors()

    def _remove_layer(self) -> None:
        if len(self._hidden_layers) > 1:
            self._hidden_layers.pop()
            self._rebuild_layer_editors()

    def _confirm_rebuild(self) -> None:
        reply = QMessageBox.question(
            self,
            self._tr.tr_text("Rebuild network"),
            self._tr.tr_text(
                "Rebuilding the network discards the current weights and starts from zero. "
                "Continue?"
            ),
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.curve.clear()
            self._move_counter = 0
            self._last_move = None
            self.net3d.rebuild(list(self._hidden_layers))
            self._backend.update_session({"hidden": list(self._hidden_layers)})

    def _confirm_reset_records(self) -> None:
        reply = QMessageBox.question(
            self,
            self._tr.tr_text("Reset records"),
            self._tr.tr_text("Delete all stored games and reset all-time records?"),
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._backend.reset_records()
