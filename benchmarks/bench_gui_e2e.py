"""End-to-end GUI responsiveness benchmark (real worker process, offscreen or real platform).

Measures: import + window-shown time, worker ready time, 5 ms PreciseTimer lateness during
turbo training and during an 8-run sweep, events per type, per-drain and per-handler costs.

Env: BENCH_TURBO_S (default 30), BENCH_SWEEP (1/0), BENCH_DEPTH (teacher depth, default 3),
     BENCH_HIDDEN (e.g. "64,64,64,64"), NETTRAINER_DATA_DIR (set to a scratch dir!).
Run: QT_QPA_PLATFORM=offscreen NETTRAINER_DATA_DIR=... uv run python bench_gui_e2e.py
"""
from __future__ import annotations

import os as _os
import tempfile as _tempfile

# Never read or write the user's real UI settings (registry on Windows).
_os.environ.setdefault("NETTRAINER_SETTINGS_FILE", _os.path.join(_tempfile.mkdtemp(), "bench.ini"))

import time

T_START = time.perf_counter()

import collections
import os
import statistics
import sys

from PySide6.QtCore import QElapsedTimer, QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

import nettrainer.gui.main as gm
from nettrainer.gui import backend as be
from nettrainer.gui.views import experiments as ev
from nettrainer.gui.views import live as lv
from nettrainer.gui.widgets import curve as cv
from nettrainer.gui.widgets import net3d as n3

T_IMPORTED = time.perf_counter()

TURBO_S = float(os.environ.get("BENCH_TURBO_S", "30"))
DO_SWEEP = os.environ.get("BENCH_SWEEP", "1") == "1"
DEPTH = int(os.environ.get("BENCH_DEPTH", "3"))
HIDDEN = [int(x) for x in os.environ.get("BENCH_HIDDEN", "").split(",") if x]

costs: dict[str, list[float]] = collections.defaultdict(list)
ev_count: collections.Counter[str] = collections.Counter()
drain_sizes: list[int] = []


def timed(name, fn):
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            costs[name].append((time.perf_counter() - t0) * 1000)
    wrapper.__name__ = fn.__name__
    return wrapper


# Patch class methods BEFORE instances are created / signals connected.
import cProfile as _cp
PROF = _cp.Profile()
_om = lv.LiveTrainingView.on_move
def _prof_on_move(self, e):
    if os.environ.get("BENCH_PROFILE") == "1":
        PROF.enable(); 
        try: return _om(self, e)
        finally: PROF.disable()
    return _om(self, e)
lv.LiveTrainingView.on_move = timed("live.on_move", _prof_on_move)
lv.LiveTrainingView.on_snapshot = timed("live.on_snapshot", lv.LiveTrainingView.on_snapshot)
ev.ExperimentsView.on_sweep_progress = timed("exp.on_sweep_progress", ev.ExperimentsView.on_sweep_progress)
ev.ExperimentsView.on_run_done = timed("exp.on_run_done", ev.ExperimentsView.on_run_done)
n3.Network3DWidget.paintEvent = timed("net3d.paintEvent", n3.Network3DWidget.paintEvent)
cv.LearningCurveWidget.append_point = timed("curve.append_point", cv.LearningCurveWidget.append_point)

from nettrainer.core.config import AppSettings as _AS
gm.MainWindow._load_settings = lambda self: _AS(run_mode="local", language="en", theme="light")
gm.MainWindow._save_settings = lambda self, s: None
gm.MainWindow._restore_geometry = lambda self: None
_orig_dispatch = be.TrainerBackend._dispatch_event_dict


def _dispatch(self, data):
    ev_count[data.get("type")] += 1
    t0 = time.perf_counter()
    _orig_dispatch(self, data)
    costs["dispatch." + str(data.get("type"))].append((time.perf_counter() - t0) * 1000)


be.TrainerBackend._dispatch_event_dict = _dispatch
_orig_poll = be.LocalBackend._poll_pipe


def _poll(self):
    before = sum(ev_count.values())
    t0 = time.perf_counter()
    _orig_poll(self)
    n = sum(ev_count.values()) - before
    if n:
        costs["backend._poll_pipe(drain)"].append((time.perf_counter() - t0) * 1000)
        drain_sizes.append(n)
    # check backlog
    if self._conn is not None and n >= 20:
        costs["drain_hit_cap_20"].append(1)


be.LocalBackend._poll_pipe = _poll


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


class LatencyProbe:
    """5 ms PreciseTimer; lateness = actual gap - 5 ms (NFR-UI test procedure)."""

    def __init__(self):
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(5)
        self.timer.timeout.connect(self._tick)
        self.clock = QElapsedTimer()
        self.last = None
        self.late: list[float] = []

    def start(self):
        self.late.clear()
        self.clock.start()
        self.last = self.clock.nsecsElapsed()
        self.timer.start()

    def stop(self):
        self.timer.stop()

    def _tick(self):
        now = self.clock.nsecsElapsed()
        self.late.append((now - self.last) / 1e6 - 5.0)
        self.last = now

    def report(self, label):
        L = self.late
        if not L:
            print(label, "no ticks")
            return
        print(f"[{label}] ticks={len(L)} late_mean={statistics.mean(L):.2f} p50={pct(L,50):.2f} "
              f"p99={pct(L,99):.2f} max={max(L):.2f} ms  >50ms:{sum(1 for x in L if x > 50)} "
              f">20ms:{sum(1 for x in L if x > 20)} >10ms:{sum(1 for x in L if x > 10)}")


def main():
    global T_START
    app = QApplication(sys.argv)
    T_APP = time.perf_counter()
    win = gm.MainWindow(start_backend=False, show_tour=False)
    T_WIN = time.perf_counter()
    win.show()
    app.processEvents()
    T_SHOWN = time.perf_counter()
    print(f"import GUI modules: {(T_IMPORTED-T_START)*1000:.0f} ms; QApplication: {(T_APP-T_IMPORTED)*1000:.0f} ms; "
          f"MainWindow(): {(T_WIN-T_APP)*1000:.0f} ms; show+first processEvents: {(T_SHOWN-T_WIN)*1000:.0f} ms; "
          f"TOTAL to window: {(T_SHOWN-T_START)*1000:.0f} ms (excl. interpreter start)")

    # tab switch + theme switch timings
    for i in (1, 0, 1, 0):
        t0 = time.perf_counter(); win.tabs.setCurrentIndex(i); app.processEvents()
        costs["tab_switch"].append((time.perf_counter() - t0) * 1000)
    for mode in ("dark", "light", "dark", "light"):
        t0 = time.perf_counter(); win.theme_manager.set_mode(mode); app.processEvents()
        costs["theme_switch"].append((time.perf_counter() - t0) * 1000)
    for lang in ("en", "fr", "de", "en"):
        t0 = time.perf_counter(); win.translator.set_language(lang); app.processEvents()
        costs["language_switch"].append((time.perf_counter() - t0) * 1000)

    def dump_costs(title):
        print(f"--- handler costs ({title}) ---")
        for k, v in sorted(costs.items()):
            if v and not k.startswith(("tab_", "theme_", "language_")):
                print(f"  {k:32s} n={len(v):6d} mean={statistics.mean(v):7.3f} p95={pct(v,95):7.3f} max={max(v):7.3f} ms")

    probe = LatencyProbe()
    state = {"ready_t": None, "sweep_done": False}
    T_BACKEND = time.perf_counter()


    def on_ready(_evt):
        state["ready_t"] = time.perf_counter()


    win.backend.ready.connect(on_ready)
    win.backend.sweep_done.connect(lambda _e: state.__setitem__("sweep_done", True))
    probe.start()
    win.backend.start_backend()


    def wait_until(pred, timeout_s):
        loop = QEventLoop()
        t_end = time.perf_counter() + timeout_s
        chk = QTimer(); chk.setInterval(20)
        chk.timeout.connect(lambda: loop.quit() if (pred() or time.perf_counter() > t_end) else None)
        chk.start(); loop.exec(); chk.stop()


    def spin(seconds):
        loop = QEventLoop()
        QTimer.singleShot(int(seconds * 1000), loop.quit)
        loop.exec()


    wait_until(lambda: state["ready_t"] is not None, 60)
    probe.stop()
    probe.report("startup (worker spawning)")
    if state["ready_t"] is None:
        p = win.backend._proc
        print("NO READY; events:", dict(ev_count), "alive:", p.is_alive() if p else None, "exit", p.exitcode if p else None)
        dump_costs("startup")
        win.backend.stop_backend()
        return
    print(f"worker ready after: {(state['ready_t'] - T_BACKEND)*1000:.0f} ms")
    dump_costs("startup")
    spin(0.5)

    # configure session
    changes = {"speed": 1.0, "depth": DEPTH}
    win.live_view.speed_slider.setValue(100)
    win.backend.update_session({"depth": DEPTH})
    if HIDDEN:
        win.net3d_hidden = HIDDEN
        win.live_view.net3d.rebuild(HIDDEN)
        win.backend.update_session({"hidden": HIDDEN})
    spin(0.5)
    for k in list(costs):
        if not k.startswith(("tab_", "theme_", "language_")):
            costs[k].clear()
    ev_count.clear(); drain_sizes.clear()

    win.tabs.setCurrentIndex(0)
    probe.start()
    win.backend.run()
    t0 = time.perf_counter()
    spin(TURBO_S)
    dur = time.perf_counter() - t0
    probe.stop()
    win.backend.pause()
    probe.report(f"turbo training {TURBO_S:.0f}s depth={DEPTH} hidden={HIDDEN or 'default'}")
    print("events/s:", {k: round(v / dur, 1) for k, v in ev_count.items()})
    if drain_sizes:
        print(f"drains={len(drain_sizes)} msgs/drain mean={statistics.mean(drain_sizes):.2f} max={max(drain_sizes)}")


    def _unused_dump(title):
        print(f"--- handler costs ({title}) ---")
        for k, v in sorted(costs.items()):
            if v and not k.startswith(("tab_", "theme_", "language_")):
                print(f"  {k:32s} n={len(v):6d} mean={statistics.mean(v):7.3f} p95={pct(v,95):7.3f} max={max(v):7.3f} ms")


    dump_costs("turbo")
    spin(0.5)

    if DO_SWEEP:
        from nettrainer.core.config import SearchSpace
        for k in list(costs):
            if not k.startswith(("tab_", "theme_", "language_")):
                costs[k].clear()
        ev_count.clear(); drain_sizes.clear()
        space = SearchSpace(optimizer=["adam", "sgd"], lr=[0.003, 0.01], batch_size=[32, 64],
                            hidden=[[32, 16]], epochs=[3], teacher=["corner"], depth=[2], samples=600)
        win.tabs.setCurrentIndex(1)
        probe.start()
        t0 = time.perf_counter()
        win.backend.start_sweep(space)
        wait_until(lambda: state["sweep_done"], 600)
        dur = time.perf_counter() - t0
        probe.stop()
        probe.report(f"8-run sweep ({dur:.1f}s)")
        print("events/s:", {k: round(v / dur, 1) for k, v in ev_count.items()})
        dump_costs("sweep")

    print("--- UI switches ---")
    for k in ("tab_switch", "theme_switch", "language_switch"):
        v = costs[k]
        print(f"  {k:16s} n={len(v)} mean={statistics.mean(v):.1f} max={max(v):.1f} ms")

    win.backend.stop_backend()
    if os.environ.get("BENCH_PROFILE") == "1":
        import pstats; pstats.Stats(PROF).sort_stats("tottime").print_stats(15)


if __name__ == '__main__':
    main()
