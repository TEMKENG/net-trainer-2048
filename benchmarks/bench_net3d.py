"""net3d paint benchmark with MoveEvent-shaped data (same sizes as bench_widgets.py)."""
import random, statistics, sys, time
from PySide6.QtWidgets import QApplication
from nettrainer.core.messages import DecisionPath
from nettrainer.gui.widgets.net3d import Network3DWidget
app = QApplication(sys.argv); rng = random.Random(0)
print("platform:", app.platformName())
for hidden in ([32, 16], [64, 64, 64, 64]):
    w = Network3DWidget(); w.resize(940, 700); w.show(); app.processEvents(); w._timer.stop()
    w.rebuild(hidden)
    sizes = [16, *hidden, 4]
    acts = [[rng.random() for _ in range(16)]] + [[max(0.0, rng.gauss(0.2, 0.5)) for _ in range(n)] for n in hidden] + [[0.4, 0.3, 0.2, 0.1]]
    nodes = [[rng.randrange(n)] for n in sizes]
    edges = [[li, nodes[li][0], nodes[li + 1][0]] for li in range(len(sizes) - 1)]
    board = [rng.choice([0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) for _ in range(16)]
    w.update_state(board=board, prev_board=board, activations=acts, probs=[0.4, 0.3, 0.2, 0.1], valid=[True, True, True, False],
                   net_move=0, teacher_move=1, agree=False, path=DecisionPath(nodes=nodes, edges=edges),
                   teacher_path=DecisionPath(nodes=nodes, edges=edges))
    w._timer.stop()
    for label, phase in (("final", 1.0), ("mid-animation", 0.5)):
        w._anim_t = phase
        ts = []
        for i in range(60):
            w._yaw += 0.01
            t0 = time.perf_counter(); w.repaint(); ts.append((time.perf_counter() - t0) * 1000)
        ts.sort()
        print(f"net3d repaint 940x700 {hidden} {label:13s} mean={statistics.mean(ts):6.2f} p95={ts[56]:6.2f} max={ts[-1]:6.2f} ms")
    w.close()
