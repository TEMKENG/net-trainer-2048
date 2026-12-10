<!-- GENERIERT aus src/nettrainer/**/*.py – nicht hier bearbeiten. Nach Änderungen `python scripts/build_index.py` ausführen. -->
# src/INDEX.md — Modul- und Symbolindex

Generierte Übersicht aller Python-Module unter `src/nettrainer/`.

| Modul | Zeilen | KB | Öffentliche Klassen & Funktionen |
|---|---:|---:|---|
| `nettrainer/__init__.py` | 3 | 0.1 | – |
| `nettrainer/core/__init__.py` | 1 | 0.1 | – |
| `nettrainer/core/analysis.py` | 264 | 8.4 | `varying_settings()`; `compute_main_effects()`; `compute_shapley_contributions()`; `compute_interaction_heatmap()`; `export_runs_csv()`; `export_runs_json()` |
| `nettrainer/core/config.py` | 325 | 10.4 | `default_threads()`; `resolve_data_dir()`; `generate_mcp_token()`; `NetConfig` (validate_hidden); `TeacherConfig`; `GameConfig`; `TrainConfig` (effective_threads); `McpConfig` (from_env); `SearchSpace` (validate_lrs, validate_batches, validate_epochs, validate_hiddens, validate_depths, effective_seeds, …); `LensConfig`; `SessionConfig`; `AppSettings` |
| `nettrainer/core/engine.py` | 584 | 17.5 | `transpose_board()`; `value_to_exp()`; `exp_to_value()`; `board_from_list()`; `board_from_grid()`; `board_to_list()`; `board_to_exponents()`; `board_to_grid()`; `board_to_text()`; `move_board()`; `move_batch()`; `count_empty()`; `empty_cells()`; `best_tile()`; `tile_sum()`; `valid_moves_mask()`; `valid_directions()`; `has_valid_move()`; `spawn_tile()`; `new_game_board()`; `StepResult`; `step_board()`; `dihedral_symmetries()` |
| `nettrainer/core/experiments.py` | 557 | 19.4 | `expand_search_space()`; `generate_or_load_dataset()`; `generate_or_load_dataset_with_games()`; `split_by_game()`; `legal_move_mask()`; `evaluate_network_games()`; `SweepRunner` (cancel, is_running, start_async, run_sync) |
| `nettrainer/core/games.py` | 547 | 19.6 | `GameError`; `generate_game_id()`; `GameInstance` (state_dict, to_mcp_state); `replay_game()`; `GameManager` (create_game, start_game, get_open_game, list_open_games, get_state_dict, apply_move, …) |
| `nettrainer/core/lens.py` | 640 | 23.2 | `normalized_regret()`; `teacher_margin()`; `board_category()`; `canonical_board()`; `MoveLens`; `score_move()`; `LensTracker` (observe, reset, summary); `ExamSet` (save, load); `generate_exam_positions()`; `build_exam()`; `ExamResult`; `evaluate_exam()`; `canonical_set()`; `LensController` (reference_for, set_reference, wait_ready, close, observe_move, reset_live, …) |
| `nettrainer/core/messages.py` | 466 | 13.6 | `DecisionPath`; `BestTileTriple`; `MoveStats`; `RecordSummary`; `ReadyEvent`; `SnapshotEvent`; `MoveLensInfo`; `MoveEvent`; `GameOverEvent`; `RecordEvent`; `SweepProgressEvent`; `RunDoneEvent`; `SweepDoneEvent`; `McpStatusEvent`; `LensCategory`; `LensExam`; `LensLive`; `LensEvent`; `ErrorEvent`; `CommandMessage`; `is_critical_event()`; `coalesce_events()`; `EventSequencer` (last, next, stamp); `parse_event()` |
| `nettrainer/core/model.py` | 229 | 8.6 | `encode_board()`; `encode_boards()`; `PredictionResult`; `Net2048` (forward, forward_with_activations, layer_weights, predict, trace_path_for, save_checkpoint, …); `compute_decision_path()` |
| `nettrainer/core/session/__init__.py` | 19 | 0.4 | – |
| `nettrainer/core/session/cli.py` | 58 | 2.2 | `cli_main()` |
| `nettrainer/core/session/live.py` | 648 | 25.1 | `LiveSession` (snapshot, emit_snapshot, run, pause, resume_after_sweep, step, …) |
| `nettrainer/core/session/records.py` | 350 | 12.9 | `RecordMixin`; `MoveStats_from_session()` |
| `nettrainer/core/session/teaching.py` | 297 | 11.1 | `TeachingMixin` (start_teaching_game, agent_make_move, end_teaching_game, get_teaching_game_state, preview_teaching_game, hint_teaching_game, …) |
| `nettrainer/core/storage.py` | 748 | 25.4 | `utc_now_iso()`; `StorageBusyError`; `Storage` (close, model_path, dataset_path, exam_path, logs_dir, create_game, …) |
| `nettrainer/core/teacher.py` | 373 | 11.6 | `TeacherDecision`; `eval_corner()`; `eval_score()`; `eval_space()`; `choose_move()` |
| `nettrainer/core/training.py` | 230 | 7.5 | `effective_cpu_threads()`; `set_cpu_threads()`; `seed_all()`; `create_optimizer()`; `ReplayBuffer` (capacity, set_capacity, clear, boards, add, sample); `train_batch()`; `train_batch_tensors()`; `evaluate_tensors()` |
| `nettrainer/gui/__init__.py` | 1 | 0.0 | – |
| `nettrainer/gui/backend.py` | 361 | 13.0 | `TrainerBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …); `LocalBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …); `ServiceBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …) |
| `nettrainer/gui/i18n/__init__.py` | 101 | 3.7 | `load_ts_catalog()`; `check_missing_translations()`; `Translator` (language, locale, set_language, tr_text, fmt_float, fmt_int, …) |
| `nettrainer/gui/main.py` | 396 | 16.1 | `open_app_settings()`; `MainWindow` (exp_view, exp_view_built, keyPressEvent, open_settings, open_help, closeEvent); `main()` |
| `nettrainer/gui/theme.py` | 484 | 17.5 | `mix()`; `tile_colors()`; `qcolor()`; `relative_luminance()`; `contrast_ratio()`; `build_stylesheet()`; `build_palette()`; `ThemeManager` (mode, tokens, is_dark, set_mode) |
| `nettrainer/gui/views/__init__.py` | 1 | 0.0 | – |
| `nettrainer/gui/views/_live_panels.py` | 438 | 16.8 | `speed_label_key()`; `CollapsiblePanel` (collapsed, set_title, set_help_tooltip, set_tokens, set_collapsed); `LivePanelsMixin` |
| `nettrainer/gui/views/analysis.py` | 173 | 6.3 | `AnalysisSummaryWidget` (retranslate, set_tokens, set_data, update_analysis, effects_text) |
| `nettrainer/gui/views/experiments.py` | 691 | 24.8 | `_ToggleGroup` (retranslate, selected_values); `ExperimentsView` (set_backend, set_tokens, retranslate, current_run_count, on_sweep_progress, on_run_done, …) |
| `nettrainer/gui/views/live.py` | 527 | 21.5 | `LiveTrainingView` (set_backend, set_ready, set_tokens, apply_theme, set_reduce_motion, retranslate, …) |
| `nettrainer/gui/views/play.py` | 62 | 2.0 | `HumanPlayControls` (set_2d_mode, retranslate) |
| `nettrainer/gui/views/settings.py` | 197 | 7.9 | `SettingsDialog` |
| `nettrainer/gui/widgets/__init__.py` | 1 | 0.0 | – |
| `nettrainer/gui/widgets/_net3d_math.py` | 137 | 4.7 | `animation_duration_for_speed()`; `project_points()`; `draw_level_labels()` |
| `nettrainer/gui/widgets/board2d.py` | 78 | 2.8 | `Board2DWidget` (set_tokens, set_board, paintEvent) |
| `nettrainer/gui/widgets/common.py` | 580 | 21.0 | `ui_font()`; `make_icon()`; `caption()`; `divider()`; `StatusDot` (set_state, set_bold, text, sizeHint, paintEvent); `TileBadge` (set_tokens, set_label, set_value, value, paintEvent); `KpiTile` (set_value, set_caption); `ProbabilityBars` (sizeHint, set_tokens, set_labels, set_values, state, paintEvent); `LegendWidget` (set_tokens, set_labels, paintEvent); `SegmentedBars` (set_tokens, set_empty_text, set_rows, paintEvent); `Card` (set_title) |
| `nettrainer/gui/widgets/curve.py` | 299 | 11.6 | `style_plot()`; `LearningCurveWidget` (is_built, showEvent, ensure_plot, set_tokens, set_axis_labels, append_point, …) |
| `nettrainer/gui/widgets/lens_panel.py` | 209 | 8.1 | `LearningLensPanel` (set_tokens, retranslate, on_lens, describe_move) |
| `nettrainer/gui/widgets/net3d.py` | 702 | 28.3 | `Network3DWidget` (hidden_sizes, animating, current_state, set_tokens, set_labels, set_reduce_motion, …) |
| `nettrainer/gui/widgets/parallel.py` | 255 | 10.1 | `ParallelCoordinatesWidget` (set_labels, set_tokens, set_data, mousePressEvent, paintEvent); `HeatmapWidget` (set_tokens, set_heatmap, paintEvent) |
| `nettrainer/gui/widgets/records.py` | 203 | 8.0 | `BestTileBar` (retranslate, set_tokens, set_reduce_motion, update_tiles, values); `RecordsPanel` (retranslate, update_records); `TileLadderWidget` (set_tokens, retranslate, update_ladder, text) |
| `nettrainer/gui/widgets/tour.py` | 143 | 4.5 | `GuidedTourDialog`; `HelpDialog` (load_guide) |
| `nettrainer/mcpserver/__init__.py` | 1 | 0.1 | – |
| `nettrainer/mcpserver/http.py` | 141 | 4.5 | `is_local_origin()`; `verify_bearer_token()`; `make_mcp_http_handler()`; `create_mcp_asgi_app()`; `EmbeddedMcpHttpServer` (start, stop) |
| `nettrainer/mcpserver/schemas.py` | 386 | 13.6 | `TeachingBridge` (start_teaching_game, agent_make_move, end_teaching_game, get_teaching_game_state, preview_teaching_game, hint_teaching_game) |
| `nettrainer/mcpserver/server.py` | 533 | 22.1 | `NetTrainerMcpServer` (handle_jsonrpc, call_tool, read_resource, get_prompt) |
| `nettrainer/mcpserver/stdio.py` | 71 | 2.0 | `main()` |
| `nettrainer/service/__init__.py` | 1 | 0.1 | – |
| `nettrainer/service/app.py` | 87 | 2.7 | `create_app()`; `main()` |
| `nettrainer/service/routes.py` | 208 | 7.2 | `StepRequest`; `health()`; `create_session()`; `update_session()`; `step_session()`; `run_session()`; `pause_session()`; `session_stream()`; `get_records()`; `reset_records()`; `list_games()`; `start_sweep()`; `get_sweep()`; `cancel_sweep()`; `sweep_stream()`; `download_model()` |
| `nettrainer/service/stream.py` | 138 | 4.6 | `EventQueue`; `StreamHub` (subscribe, unsubscribe, stamp, publish); `stream_websocket()` |
| `nettrainer/worker/__init__.py` | 1 | 0.0 | – |
| `nettrainer/worker/main.py` | 277 | 9.9 | `run_worker()`; `main()` |
