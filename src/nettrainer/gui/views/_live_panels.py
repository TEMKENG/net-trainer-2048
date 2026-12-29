"""Panel widgets and layout builders for ``LiveTrainingView``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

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

if TYPE_CHECKING:
    from PySide6.QtCore import SignalInstance

    from nettrainer.gui.backend import TrainerBackend
    from nettrainer.gui.i18n import Translator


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
        """Build the collapsible header, help icon button, and body container."""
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
        """Return True when the panel body is currently hidden."""
        return self._collapsed

    def set_title(self, title: str) -> None:
        """Update the header title text and refresh the toggle chevron."""
        self._title_text = title
        self._refresh_header()

    def set_help_tooltip(self, text: str) -> None:
        """Set the tooltip shown on the contextual help icon button."""
        self._help_btn.setToolTip(text)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Recolour the help icon from the active theme ``tokens``."""
        self._help_btn.setIcon(make_icon("help", tokens["text_muted"], 16))

    def set_collapsed(self, collapsed: bool) -> None:
        """Show or hide the panel body and update the header chevron."""
        self._collapsed = collapsed
        self.body.setVisible(not collapsed)
        self._refresh_header()

    def _refresh_header(self) -> None:
        """Format the toggle button label with its expand/collapse chevron."""
        self._toggle.setText(f"{'▸' if self._collapsed else '▾'}  {self._title_text}")

    def _on_toggle(self) -> None:
        """Flip the collapsed state when the header button is clicked."""
        self.set_collapsed(not self._collapsed)


class LivePanelsMixin:
    """Construction helpers for the Live training tab KPI strip, scene card, and side panels."""

    if TYPE_CHECKING:
        _backend: TrainerBackend
        _tr: Translator
        help_requested: SignalInstance
        open_settings_requested: SignalInstance

        def toggle_run(self) -> None: ...
        def _on_speed_changed(self, val: int) -> None: ...
        def _on_view_mode_changed(self, use_2d: bool) -> None: ...
        def _on_human_move(self, direction: int) -> None: ...
        def _on_teacher_changed(self) -> None: ...
        def _confirm_reset_records(self) -> None: ...
        def _update_training(self, changes: dict[str, object]) -> None: ...
        def _add_layer(self) -> None: ...
        def _remove_layer(self) -> None: ...
        def _confirm_rebuild(self) -> None: ...

    def _build_kpi_strip(self) -> QFrame:
        """Create the top status strip holding run dot, KPI tiles, and best-tile badges."""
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
        """Create the central 3D/2D scene card, legend, playback bar, and human bar."""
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
        """Instantiate, wire, and register a collapsible side panel by translation ``key``."""
        panel = CollapsiblePanel(self._tr.tr_text(key), anchor, collapsed=collapsed)
        panel.help_requested.connect(self.help_requested.emit)
        self._panels.append((panel, key))
        return panel

    def _build_side_panels(self) -> QWidget:
        """Create the scrollable right column with decision, lens, progress, and settings."""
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
        self._teacher_items: tuple[tuple[str, str], ...] = (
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
        fields: tuple[Any, ...] = (
            self.opt_combo,
            self.lr_spin,
            self.batch_spin,
            self.steps_spin,
            self.buf_spin,
            self._train_summary,
        )
        for lbl, field in zip(self._train_labels, fields, strict=True):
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
