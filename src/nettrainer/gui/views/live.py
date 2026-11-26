"""Live training tab implementing section 10.2 (FR-LIV-01..11, FR-HUM-01..06, FR-UI-08..09)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.messages import MoveEvent, SnapshotEvent
from nettrainer.gui.backend import TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.views.play import HumanPlayBar
from nettrainer.gui.widgets.board2d import Board2DWidget
from nettrainer.gui.widgets.curve import LearningCurveWidget
from nettrainer.gui.widgets.net3d import Network3DWidget
from nettrainer.gui.widgets.records import BestTileBar, RecordsPanel, TileLadderWidget

_DIR_SYMBOLS = ("↑ Up", "↓ Down", "← Left", "→ Right")


class CollapsiblePanel(QFrame):
    """Collapsible panel with a title and a contextual '?' help button (FR-UI-08, FR-HELP-03)."""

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

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        hdr = QHBoxLayout()
        self._toggle = QPushButton(f"{'▸' if collapsed else '▾'} {title}")
        self._toggle.setFlat(True)
        self._toggle.setStyleSheet("text-align: left; font-weight: 600; border: none;")
        self._toggle.clicked.connect(self._on_toggle)

        self._help_btn = QPushButton("?")
        self._help_btn.setFixedSize(22, 22)
        self._help_btn.setToolTip(f"Open user guide section for {title}.")
        self._help_btn.clicked.connect(lambda: self.help_requested.emit(self._anchor))

        hdr.addWidget(self._toggle, 1)
        hdr.addWidget(self._help_btn)
        outer.addLayout(hdr)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 4, 2, 2)
        self.body.setVisible(not collapsed)
        outer.addWidget(self.body)
        self._title_text = title

    def set_title(self, title: str) -> None:
        self._title_text = title
        self._toggle.setText(f"{'▸' if self._collapsed else '▾'} {title}")

    def _on_toggle(self) -> None:
        self._collapsed = not self._collapsed
        self.body.setVisible(not self._collapsed)
        self._toggle.setText(f"{'▸' if self._collapsed else '▾'} {self._title_text}")


class LiveTrainingView(QWidget):
    """The Live training tab with 3D/2D scene, control bar, and collapsible panels."""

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
        self._ready = False
        self._running = False
        self._move_counter = 0
        self._hidden_layers: list[int] = [32, 16]

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        self._sweep_banner = QLabel("Live training is paused while an experiment sweep is running.")
        self._sweep_banner.setVisible(False)
        self._sweep_banner.setStyleSheet("padding: 6px; font-weight: 600;")
        root.addWidget(self._sweep_banner)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(self._splitter, 1)

        # ---- Left side: 3D/2D view + legend + control bar ------------------
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        self._view_stack = QStackedWidget()
        self.net3d = Network3DWidget()
        self.board2d = Board2DWidget()
        self._view_stack.addWidget(self.net3d)
        self._view_stack.addWidget(self.board2d)
        left_layout.addWidget(self._view_stack, 1)

        # Legend under scene (FR-VIS-08, FR-VIS-13)
        self._legend = QLabel(
            "■ Blue: network activity & prediction   ■ Orange: decision path   "
            "◯ Green: teacher   ■ Red: correction   ■ Grey: inactive"
        )
        self._legend.setWordWrap(True)
        left_layout.addWidget(self._legend)

        # Control bar
        ctrl_row = QHBoxLayout()
        self.start_btn = QPushButton(translator.tr_text("Loading..."))
        self.start_btn.setProperty("primary", True)
        self.start_btn.setEnabled(False)
        self.start_btn.setToolTip("Start or pause live training (Space).")
        self.start_btn.clicked.connect(self.toggle_run)

        self.step_btn = QPushButton(translator.tr_text("Step"))
        self.step_btn.setEnabled(False)
        self.step_btn.setToolTip("Play exactly one training move (N).")
        self.step_btn.clicked.connect(lambda: self._backend.step(None))

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(0, 100)
        self.speed_slider.setValue(50)
        self.speed_slider.setToolTip("Adjust training speed from single step to turbo.")
        self.speed_slider.valueChanged.connect(self._on_speed_changed)

        ctrl_row.addWidget(self.start_btn)
        ctrl_row.addWidget(self.step_btn)
        ctrl_row.addWidget(QLabel(translator.tr_text("Speed")))
        ctrl_row.addWidget(self.speed_slider, 1)
        left_layout.addLayout(ctrl_row)

        self.human_bar = HumanPlayBar()
        self.human_bar.setVisible(False)
        self.human_bar.move_requested.connect(self._on_human_move)
        self.human_bar.view_mode_changed.connect(self._on_view_mode_changed)
        left_layout.addWidget(self.human_bar)

        self.best_tile_bar = BestTileBar()
        left_layout.addWidget(self.best_tile_bar)

        self._splitter.addWidget(left)

        # ---- Right side: scrollable panels ---------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(330)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(8)

        # 1. Last decision panel
        self._dec_panel = CollapsiblePanel(
            translator.tr_text("Last decision"), "network-view", collapsed=False
        )
        self._dec_panel.help_requested.connect(self.help_requested.emit)
        self._dec_sentence = QLabel("Press Start to begin training.")
        self._dec_sentence.setWordWrap(True)
        self._dec_panel.body_layout.addWidget(self._dec_sentence)
        self._prob_bars: list[tuple[QLabel, QProgressBar, QLabel]] = []
        for sym in _DIR_SYMBOLS:
            row = QHBoxLayout()
            lbl = QLabel(sym)
            lbl.setFixedWidth(56)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(12)
            pct = QLabel("25%")
            pct.setFixedWidth(48)
            row.addWidget(lbl)
            row.addWidget(bar, 1)
            row.addWidget(pct)
            self._dec_panel.body_layout.addLayout(row)
            self._prob_bars.append((lbl, bar, pct))
        right_layout.addWidget(self._dec_panel)

        # 2. Best so far (RecordsPanel)
        self.records_panel = RecordsPanel(translator)
        self.records_panel.reset_requested.connect(self._confirm_reset_records)
        right_layout.addWidget(self.records_panel)

        # 3. Teacher panel
        self._teacher_panel = CollapsiblePanel(
            translator.tr_text("Teacher"), "teacher", collapsed=False
        )
        self._teacher_panel.help_requested.connect(self.help_requested.emit)
        tform = QFormLayout()
        self.teacher_combo = QComboBox()
        self.teacher_combo.addItem(translator.tr_text("Hold the corner"), "corner")
        self.teacher_combo.addItem(translator.tr_text("Collect points"), "score")
        self.teacher_combo.addItem(translator.tr_text("Make room"), "space")
        self.teacher_combo.addItem(translator.tr_text("Random playouts"), "playouts")
        self.teacher_combo.addItem(translator.tr_text("I play"), "human")
        self.teacher_combo.addItem(translator.tr_text("AI agent"), "agent")
        self.teacher_combo.setToolTip("Choose who provides the training labels.")
        self.teacher_combo.currentIndexChanged.connect(self._on_teacher_changed)
        tform.addRow("Teacher", self.teacher_combo)

        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(1, 10)
        self.depth_spin.setValue(3)
        self.depth_spin.setToolTip("Look-ahead moves simulated by the heuristic teacher (1–10).")
        self.depth_spin.valueChanged.connect(lambda v: self._backend.update_session({"depth": v}))
        tform.addRow("Look-ahead", self.depth_spin)

        self.player_combo = QComboBox()
        self.player_combo.addItem("Teacher", "teacher")
        self.player_combo.addItem("Network", "network")
        self.player_combo.setToolTip("Choose whose move is actually played on the board.")
        self.player_combo.currentIndexChanged.connect(
            lambda: self._backend.update_session({"player": self.player_combo.currentData()})
        )
        tform.addRow("Played by", self.player_combo)

        self._agent_setup_btn = QPushButton("Set up AI agents")
        self._agent_setup_btn.setVisible(False)
        self._agent_setup_btn.clicked.connect(self.open_settings_requested.emit)
        tform.addRow("", self._agent_setup_btn)
        self._teacher_panel.body_layout.addLayout(tform)
        right_layout.addWidget(self._teacher_panel)

        # 4. Progress panel
        self._prog_panel = CollapsiblePanel(
            translator.tr_text("Progress"), "progress", collapsed=True
        )
        self._prog_panel.help_requested.connect(self.help_requested.emit)
        self._prog_summary = QLabel(
            "Agreement: 0.0% · Loss: 0.000 · Score: 0 · Moves: 0 · Games: 0"
        )
        self._prog_summary.setWordWrap(True)
        self._prog_panel.body_layout.addWidget(self._prog_summary)
        self.curve = LearningCurveWidget()
        self._prog_panel.body_layout.addWidget(self.curve)
        self.tile_ladder = TileLadderWidget()
        self._prog_panel.body_layout.addWidget(self.tile_ladder)
        right_layout.addWidget(self._prog_panel)

        # 5. Training panel
        self._train_panel = CollapsiblePanel(
            translator.tr_text("Training"), "training", collapsed=True
        )
        self._train_panel.help_requested.connect(self.help_requested.emit)
        tr_form = QFormLayout()
        self.opt_combo = QComboBox()
        self.opt_combo.addItems(["adam", "adamw", "momentum", "sgd"])
        self.opt_combo.setToolTip("Optimizer rule used to update network weights.")
        self.opt_combo.currentTextChanged.connect(lambda v: self._update_training({"optimizer": v}))
        tr_form.addRow("Optimizer", self.opt_combo)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(4)
        self.lr_spin.setRange(0.0001, 1.0)
        self.lr_spin.setSingleStep(0.001)
        self.lr_spin.setValue(0.003)
        self.lr_spin.setToolTip("Learning rate: how far weights move in one step.")
        self.lr_spin.valueChanged.connect(lambda v: self._update_training({"lr": v}))
        tr_form.addRow("Learning rate", self.lr_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 512)
        self.batch_spin.setValue(32)
        self.batch_spin.setToolTip("Batch size: how many samples the network learns from per step.")
        self.batch_spin.valueChanged.connect(lambda v: self._update_training({"batch_size": v}))
        tr_form.addRow("Batch size", self.batch_spin)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 16)
        self.steps_spin.setValue(4)
        self.steps_spin.setToolTip("Gradient steps executed after every move.")
        self.steps_spin.valueChanged.connect(lambda v: self._update_training({"steps_per_move": v}))
        tr_form.addRow("Steps / move", self.steps_spin)

        self.buf_spin = QSpinBox()
        self.buf_spin.setRange(1, 10000)
        self.buf_spin.setValue(3000)
        self.buf_spin.setToolTip("Replay buffer capacity: how many recent positions are kept.")
        self.buf_spin.valueChanged.connect(lambda v: self._update_training({"buffer_size": v}))
        tr_form.addRow("Buffer size", self.buf_spin)

        self.dedup_cb = QCheckBox("Reject duplicate boards in buffer")
        self.dedup_cb.setChecked(True)
        self.dedup_cb.toggled.connect(lambda v: self._update_training({"deduplicate_buffer": v}))
        tr_form.addRow("", self.dedup_cb)

        self._train_summary = QLabel("128 samples per move (4 × 32)")
        tr_form.addRow("Effect", self._train_summary)
        self._train_panel.body_layout.addLayout(tr_form)
        right_layout.addWidget(self._train_panel)

        # 6. Steps of a move panel (FR-LIV-11)
        self._steps_panel = CollapsiblePanel(
            translator.tr_text("Steps of a move"), "training", collapsed=True
        )
        self._steps_panel.help_requested.connect(self.help_requested.emit)
        self._steps_text = QLabel()
        self._steps_text.setWordWrap(True)
        self._steps_panel.body_layout.addWidget(self._steps_text)
        right_layout.addWidget(self._steps_panel)

        # 7. Network layout panel
        self._layout_panel = CollapsiblePanel(
            translator.tr_text("Network layout"), "network-layout", collapsed=True
        )
        self._layout_panel.help_requested.connect(self.help_requested.emit)
        self._layer_rows_box = QVBoxLayout()
        self._layout_panel.body_layout.addLayout(self._layer_rows_box)
        layer_btns = QHBoxLayout()
        add_btn = QPushButton("+ Layer")
        add_btn.clicked.connect(self._add_layer)
        rem_btn = QPushButton("− Layer")
        rem_btn.clicked.connect(self._remove_layer)
        rebuild_btn = QPushButton(translator.tr_text("Rebuild network"))
        rebuild_btn.clicked.connect(self._confirm_rebuild)
        layer_btns.addWidget(add_btn)
        layer_btns.addWidget(rem_btn)
        layer_btns.addWidget(rebuild_btn)
        self._layout_panel.body_layout.addLayout(layer_btns)
        right_layout.addWidget(self._layout_panel)

        right_layout.addStretch()
        scroll.setWidget(right)
        self._splitter.addWidget(scroll)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)

        self._layer_spins: list[QSpinBox] = []
        self._rebuild_layer_editors()
        self._refresh_steps_text()

    def set_backend(self, backend: TrainerBackend) -> None:
        self._backend = backend

    def set_ready(self) -> None:
        self._ready = True
        self.start_btn.setEnabled(True)
        self.step_btn.setEnabled(True)
        self._sync_start_button()

    on_ready = set_ready

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self.net3d.set_tokens(tokens)
        self.curve.set_tokens(tokens)

    def set_reduce_motion(self, reduce: bool) -> None:
        self.net3d.set_reduce_motion(reduce)
        self.best_tile_bar.set_reduce_motion(reduce)

    def retranslate(self) -> None:
        self._sync_start_button()
        self.step_btn.setText(self._tr.tr_text("Step"))
        self._dec_panel.set_title(self._tr.tr_text("Last decision"))
        self._teacher_panel.set_title(self._tr.tr_text("Teacher"))
        self._prog_panel.set_title(self._tr.tr_text("Progress"))
        self._train_panel.set_title(self._tr.tr_text("Training"))
        self._steps_panel.set_title(self._tr.tr_text("Steps of a move"))
        self._layout_panel.set_title(self._tr.tr_text("Network layout"))
        self.records_panel.retranslate()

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

    def on_snapshot(self, snap: SnapshotEvent) -> None:
        if not self._ready:
            # The service backend has no ``ready`` event: a snapshot proves the
            # session exists and accepts commands, so enable the controls.
            self.set_ready()
        self._running = snap.running
        self._sweep_banner.setVisible(snap.paused_for_sweep)
        self._sync_start_button()
        self.activity_changed.emit(self._running)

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
        self.best_tile_bar.update_tiles(snap.stats.best_tile, highlight_session=False)
        self.records_panel.update_records(snap.records)
        self.tile_ladder.update_ladder(snap.records.tile_ladder, snap.records.total_games)

    def on_move(self, evt: MoveEvent) -> None:
        self._move_counter += 1
        self.board2d.set_board(evt.board)
        self.net3d.update_state(
            board=evt.board,
            valid=evt.valid,
            probs=evt.probs,
            activations=evt.activations,
            path=evt.path,
            teacher_path=evt.teacher_path,
            net_move=evt.net_move,
            teacher_move=evt.teacher_move,
            agree=evt.agree,
        )
        self.best_tile_bar.update_tiles(
            evt.stats.best_tile, highlight_session=evt.new_session_best_tile
        )
        self.records_panel.update_records(evt.records)
        self.tile_ladder.update_ladder(evt.records.tile_ladder, evt.records.total_games)

        mark = evt.stats.best_tile.session if evt.new_session_best_tile else None
        self.curve.append_point(self._move_counter, evt.stats.agreement, new_best_tile=mark)

        net_name = _DIR_SYMBOLS[evt.net_move]
        t_name = _DIR_SYMBOLS[evt.teacher_move]
        if evt.player == "agent" and evt.agent_name:
            note_part = f": {evt.note}" if evt.note else ""
            self._dec_sentence.setText(f"{evt.agent_name} played {t_name}{note_part}")
        elif evt.agree:
            self._dec_sentence.setText(f"Hit. Both network and teacher picked {t_name}.")
        else:
            self._dec_sentence.setText(f"Miss. Network wanted {net_name}, teacher picked {t_name}.")

        for idx, (_lbl, bar, pct) in enumerate(self._prob_bars):
            p = evt.probs[idx] if idx < len(evt.probs) else 0.0
            bar.setValue(round(p * 100))
            marker = " ◯" if idx == evt.teacher_move else ""
            pct.setText(f"{round(p * 100):2d}%{marker}")

        self._prog_summary.setText(
            f"Agreement: {self._tr.fmt_float(evt.stats.agreement * 100, 1)}% · "
            f"Loss: {self._tr.fmt_float(evt.loss, 3)} · "
            f"Score: {self._tr.fmt_int(evt.stats.score)} · "
            f"Moves: {self._tr.fmt_int(evt.stats.moves)} · "
            f"Games: {self._tr.fmt_int(evt.stats.games)}"
        )

    def _sync_start_button(self) -> None:
        if not self._ready:
            self.start_btn.setText(self._tr.tr_text("Loading..."))
        else:
            self.start_btn.setText(
                self._tr.tr_text("Pause") if self._running else self._tr.tr_text("Start")
            )

    def _on_speed_changed(self, val: int) -> None:
        speed = val / 100.0
        self.net3d.set_turbo(speed >= 0.95)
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
        self._backend.update_session({"teacher_kind": kind})

    def _on_human_move(self, direction: int) -> None:
        self._backend.step(direction)

    def _on_view_mode_changed(self, use_2d: bool) -> None:
        self._view_stack.setCurrentWidget(self.board2d if use_2d else self.net3d)

    def _update_training(self, changes: dict[str, object]) -> None:
        self._backend.update_session(changes)
        self._refresh_steps_text()

    def _refresh_steps_text(self) -> None:
        b = self.batch_spin.value()
        s = self.steps_spin.value()
        buf = self.buf_spin.value()
        lr = self.lr_spin.value()
        opt = self.opt_combo.currentText()
        self._train_summary.setText(f"{b * s} samples per move ({s} × {b})")
        self._steps_text.setText(
            f"1. Network predicts a move on the current board.\n"
            f"2. Teacher names the correct move.\n"
            f"3. Board + label enter the buffer (capacity {buf}).\n"
            f"4. Train {s} steps of {b} samples ({opt}, lr={lr:.4f}).\n"
            f"5. Play the chosen move and spawn a new tile."
        )

    def _rebuild_layer_editors(self) -> None:
        while self._layer_rows_box.count():
            item = self._layer_rows_box.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        self._layer_spins.clear()
        for idx, width in enumerate(self._hidden_layers):
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel(f"Layer {idx + 1}"))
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
            "Rebuilding the network discards the current weights and starts from zero. Continue?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.curve.clear()
            self._move_counter = 0
            self.net3d.rebuild(list(self._hidden_layers))
            self._backend.update_session({"hidden": list(self._hidden_layers)})

    def _confirm_reset_records(self) -> None:
        reply = QMessageBox.question(
            self,
            self._tr.tr_text("Reset records"),
            "Delete all stored games and reset all-time records?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._backend.reset_records()

    def apply_theme(self, tokens: dict[str, str]) -> None:
        self.net3d.set_tokens(tokens)
        self.curve.set_tokens(tokens)
