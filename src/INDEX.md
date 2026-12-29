<!-- GENERIERT aus src/nettrainer/**/*.py – nicht hier bearbeiten. Nach Änderungen `python scripts/build_index.py` ausführen. -->
# src/INDEX.md — Modul- und Symbolindex

Generierte Übersicht aller Python-Module unter `src/nettrainer/`.

| Modul | Zeilen | KB | ~tok | Öffentliche Klassen & Funktionen |
|---|---:|---:|---:|---|
| `nettrainer/__init__.py` | 3 | 0.1 | 13 | – |
| `nettrainer/__main__.py` | 6 | 0.1 | 38 | – |
| `nettrainer/_bootstrap.py` | 17 | 0.6 | 157 | `run_worker_bootstrap()` |
| `nettrainer/core/__init__.py` | 1 | 0.1 | 21 | – |
| `nettrainer/core/analysis.py` | 267 | 8.7 | 2220 | `varying_settings()`; `compute_main_effects()`; `compute_shapley_contributions()`; `compute_interaction_heatmap()`; `export_runs_csv()`; `export_runs_json()` |
| `nettrainer/core/buffer.py` | 108 | 4.1 | 1059 | `ReplayBuffer` (capacity, set_capacity, clear, boards, add, sample) |
| `nettrainer/core/config.py` | 331 | 10.8 | 2771 | `default_threads()`; `resolve_data_dir()`; `generate_mcp_token()`; `NetConfig` (validate_hidden); `TeacherConfig`; `GameConfig`; `TrainConfig` (effective_threads); `McpConfig` (from_env); `SearchSpace` (validate_lrs, validate_batches, validate_epochs, validate_hiddens, validate_depths, effective_seeds, …); `LensConfig`; `SessionConfig`; `AppSettings` |
| `nettrainer/core/engine.py` | 584 | 17.5 | 4480 | `transpose_board()`; `value_to_exp()`; `exp_to_value()`; `board_from_list()`; `board_from_grid()`; `board_to_list()`; `board_to_exponents()`; `board_to_grid()`; `board_to_text()`; `move_board()`; `move_batch()`; `count_empty()`; `empty_cells()`; `best_tile()`; `tile_sum()`; `valid_moves_mask()`; `valid_directions()`; `has_valid_move()`; `spawn_tile()`; `new_game_board()`; `StepResult`; `step_board()`; `dihedral_symmetries()` |
| `nettrainer/core/experiments.py` | 562 | 19.8 | 5076 | `expand_search_space()`; `generate_or_load_dataset()`; `generate_or_load_dataset_with_games()`; `split_by_game()`; `legal_move_mask()`; `evaluate_network_games()`; `SweepRunner` (cancel, is_running, start_async, run_sync) |
| `nettrainer/core/fast_model.py` | 160 | 6.3 | 1602 | `PredictionResult`; `compute_decision_path()`; `FastBootModel` (layer_weights, export_weights, predict, trace_path_for) |
| `nettrainer/core/games.py` | 556 | 20.4 | 5212 | `GameError`; `generate_game_id()`; `GameInstance` (state_dict, to_mcp_state); `replay_game()`; `GameManager` (create_game, start_game, get_open_game, list_open_games, get_state_dict, apply_move, …) |
| `nettrainer/core/lens/__init__.py` | 53 | 1.2 | 296 | – |
| `nettrainer/core/lens/controller.py` | 232 | 8.5 | 2174 | `LensController` (reference_for, set_reference, wait_ready, close, observe_move, reset_live, …) |
| `nettrainer/core/lens/exam.py` | 224 | 7.7 | 1971 | `ExamSet` (save, load); `generate_exam_positions()`; `build_exam()`; `ExamResult`; `evaluate_exam()` |
| `nettrainer/core/lens/regret.py` | 156 | 5.3 | 1363 | `normalized_regret()`; `teacher_margin()`; `board_category()`; `canonical_board()`; `canonical_set()`; `MoveLens`; `score_move()`; `LensTracker` (observe, reset, summary) |
| `nettrainer/core/messages.py` | 470 | 13.9 | 3553 | `DecisionPath`; `BestTileTriple`; `MoveStats`; `RecordSummary`; `ReadyEvent`; `SnapshotEvent`; `MoveLensInfo`; `MoveEvent`; `GameOverEvent`; `RecordEvent`; `SweepProgressEvent`; `RunDoneEvent`; `SweepDoneEvent`; `McpStatusEvent`; `LensCategory`; `LensExam`; `LensLive`; `LensEvent`; `ErrorEvent`; `CommandMessage`; `is_critical_event()`; `coalesce_events()`; `EventSequencer` (last, next, stamp); `parse_event()` |
| `nettrainer/core/model.py` | 169 | 6.2 | 1580 | `encode_board()`; `encode_boards()`; `Net2048` (forward, forward_with_activations, layer_weights, predict, trace_path_for, save_checkpoint, …) |
| `nettrainer/core/session/__init__.py` | 19 | 0.4 | 107 | – |
| `nettrainer/core/session/cli.py` | 59 | 2.3 | 579 | `cli_main()` |
| `nettrainer/core/session/live.py` | 754 | 30.1 | 7704 | `LiveSession` (optimizer, optimizer, snapshot, emit_snapshot, run, pause, …) |
| `nettrainer/core/session/records.py` | 359 | 13.7 | 3497 | `RecordMixin`; `MoveStats_from_session()` |
| `nettrainer/core/session/teaching.py` | 308 | 12.1 | 3096 | `TeachingMixin` (start_teaching_game, agent_make_move, end_teaching_game, get_teaching_game_state, preview_teaching_game, hint_teaching_game, …) |
| `nettrainer/core/storage/__init__.py` | 33 | 1.0 | 254 | `Storage` |
| `nettrainer/core/storage/games.py` | 439 | 14.4 | 3677 | `GameStorageMixin` (create_game, append_game_moves, finish_game, get_game, get_game_moves, list_games, …) |
| `nettrainer/core/storage/schema.py` | 165 | 5.6 | 1423 | `utc_now_iso()`; `StorageBusyError`; `StorageBase` (close, model_path, dataset_path, exam_path, logs_dir) |
| `nettrainer/core/storage/sweeps.py` | 165 | 5.6 | 1439 | `SweepStorageMixin` (create_sweep, update_sweep_status, save_run, get_sweep, list_sweeps, get_run, …) |
| `nettrainer/core/teacher.py` | 374 | 11.7 | 2992 | `TeacherDecision`; `eval_corner()`; `eval_score()`; `eval_space()`; `choose_move()` |
| `nettrainer/core/training.py` | 150 | 4.3 | 1096 | `effective_cpu_threads()`; `set_cpu_threads()`; `seed_all()`; `create_optimizer()`; `train_batch()`; `train_batch_tensors()`; `evaluate_tensors()` |
| `nettrainer/gui/__init__.py` | 1 | 0.0 | 6 | – |
| `nettrainer/gui/backend.py` | 439 | 16.8 | 4296 | `TrainerBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …); `LocalBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …); `ServiceBackend` (start_backend, stop_backend, configure, create_session, update_session, run, …) |
| `nettrainer/gui/i18n/__init__.py` | 107 | 4.0 | 1035 | `load_ts_catalog()`; `check_missing_translations()`; `Translator` (language, locale, set_language, tr_text, fmt_float, fmt_int, …) |
| `nettrainer/gui/main.py` | 461 | 19.8 | 5056 | `open_app_settings()`; `MainWindow` (exp_view, exp_view_built, eventFilter, keyPressEvent, open_settings, open_help, …); `main()` |
| `nettrainer/gui/resources.py` | 15 | 0.5 | 139 | `gui_asset_path()` |
| `nettrainer/gui/theme.py` | 491 | 18.0 | 4604 | `mix()`; `tile_colors()`; `qcolor()`; `relative_luminance()`; `contrast_ratio()`; `build_stylesheet()`; `build_palette()`; `ThemeManager` (mode, tokens, is_dark, set_mode) |
| `nettrainer/gui/views/__init__.py` | 1 | 0.0 | 4 | – |
| `nettrainer/gui/views/_live_panels.py` | 450 | 17.7 | 4533 | `speed_label_key()`; `CollapsiblePanel` (collapsed, set_title, set_help_tooltip, set_tokens, set_collapsed); `LivePanelsMixin` |
| `nettrainer/gui/views/analysis.py` | 183 | 7.1 | 1819 | `AnalysisSummaryWidget` (retranslate, set_tokens, set_data, update_analysis, effects_text) |
| `nettrainer/gui/views/experiments/__init__.py` | 9 | 0.4 | 94 | – |
| `nettrainer/gui/views/experiments/controls.py` | 253 | 8.3 | 2124 | `_ToggleGroup` (retranslate, selected_values); `SearchSpaceControlsMixin` (build_search_space) |
| `nettrainer/gui/views/experiments/results.py` | 246 | 9.8 | 2503 | `export_runs_csv()`; `export_runs_json()`; `ResultsPanelMixin` |
| `nettrainer/gui/views/experiments/view.py` | 250 | 9.7 | 2487 | `ExperimentsView` (set_backend, set_tokens, retranslate, current_run_count, on_sweep_progress, on_run_done, …) |
| `nettrainer/gui/views/live.py` | 562 | 24.1 | 6182 | `LiveTrainingView` (set_backend, set_ready, set_tokens, apply_theme, set_reduce_motion, retranslate, …) |
| `nettrainer/gui/views/play.py` | 66 | 2.3 | 580 | `HumanPlayControls` (set_2d_mode, retranslate) |
| `nettrainer/gui/views/settings.py` | 204 | 8.5 | 2166 | `SettingsDialog` |
| `nettrainer/gui/widgets/__init__.py` | 1 | 0.0 | 4 | – |
| `nettrainer/gui/widgets/_net3d_math.py` | 138 | 4.8 | 1235 | `animation_duration_for_speed()`; `project_points()`; `draw_level_labels()` |
| `nettrainer/gui/widgets/board2d.py` | 82 | 3.1 | 795 | `Board2DWidget` (set_tokens, set_board, paintEvent) |
| `nettrainer/gui/widgets/common/__init__.py` | 35 | 0.6 | 162 | – |
| `nettrainer/gui/widgets/common/charts.py` | 323 | 13.0 | 3334 | `KpiTile` (set_value, set_caption); `ProbabilityBars` (sizeHint, set_tokens, set_labels, set_values, state, paintEvent); `LegendWidget` (set_tokens, set_labels, paintEvent); `SegmentedBars` (set_tokens, set_empty_text, set_rows, paintEvent); `Card` (set_title) |
| `nettrainer/gui/widgets/common/icons.py` | 260 | 9.1 | 2326 | `ui_font()`; `make_icon()`; `caption()`; `divider()`; `StatusDot` (set_state, set_bold, text, sizeHint, paintEvent); `TileBadge` (set_tokens, set_label, set_value, value, paintEvent) |
| `nettrainer/gui/widgets/curve.py` | 312 | 12.6 | 3219 | `style_plot()`; `LearningCurveWidget` (is_built, showEvent, ensure_plot, set_tokens, set_axis_labels, append_point, …) |
| `nettrainer/gui/widgets/lens_panel.py` | 215 | 8.6 | 2204 | `LearningLensPanel` (set_tokens, retranslate, on_lens, describe_move) |
| `nettrainer/gui/widgets/net3d.py` | 712 | 29.1 | 7440 | `Network3DWidget` (hidden_sizes, animating, current_state, set_tokens, set_labels, set_reduce_motion, …) |
| `nettrainer/gui/widgets/parallel.py` | 265 | 10.8 | 2758 | `ParallelCoordinatesWidget` (set_labels, set_tokens, set_data, mousePressEvent, paintEvent); `HeatmapWidget` (set_tokens, set_heatmap, paintEvent) |
| `nettrainer/gui/widgets/records.py` | 219 | 9.2 | 2361 | `BestTileBar` (retranslate, set_tokens, set_reduce_motion, update_tiles, values); `RecordsPanel` (retranslate, update_records); `TileLadderWidget` (set_tokens, retranslate, update_ladder, text) |
| `nettrainer/gui/widgets/tour.py` | 149 | 5.1 | 1294 | `GuidedTourDialog`; `HelpDialog` (load_guide) |
| `nettrainer/mcpserver/__init__.py` | 1 | 0.1 | 14 | – |
| `nettrainer/mcpserver/_game_tools.py` | 333 | 14.4 | 3693 | `GameToolsMixin` |
| `nettrainer/mcpserver/_teaching_tools.py` | 88 | 3.8 | 975 | `TeachingToolsMixin` (read_resource, get_prompt) |
| `nettrainer/mcpserver/http.py` | 145 | 4.8 | 1232 | `is_local_origin()`; `verify_bearer_token()`; `make_mcp_http_handler()`; `create_mcp_asgi_app()`; `EmbeddedMcpHttpServer` (start, stop) |
| `nettrainer/mcpserver/schemas.py` | 400 | 14.2 | 3641 | `TeachingBridge` (start_teaching_game, agent_make_move, end_teaching_game, get_teaching_game_state, preview_teaching_game, hint_teaching_game) |
| `nettrainer/mcpserver/server.py` | 167 | 6.3 | 1623 | `NetTrainerMcpServer` (handle_jsonrpc, call_tool) |
| `nettrainer/mcpserver/stdio.py` | 72 | 2.1 | 541 | `main()` |
| `nettrainer/service/__init__.py` | 1 | 0.1 | 13 | – |
| `nettrainer/service/app.py` | 88 | 2.7 | 703 | `create_app()`; `main()` |
| `nettrainer/service/routes.py` | 211 | 7.4 | 1882 | `StepRequest`; `health()`; `create_session()`; `update_session()`; `step_session()`; `run_session()`; `pause_session()`; `session_stream()`; `get_records()`; `reset_records()`; `list_games()`; `start_sweep()`; `get_sweep()`; `cancel_sweep()`; `sweep_stream()`; `download_model()` |
| `nettrainer/service/stream.py` | 144 | 5.1 | 1309 | `EventQueue`; `StreamHub` (subscribe, unsubscribe, stamp, publish); `stream_websocket()` |
| `nettrainer/worker/__init__.py` | 1 | 0.0 | 10 | – |
| `nettrainer/worker/main.py` | 307 | 11.1 | 2852 | `run_worker()`; `main()` |
