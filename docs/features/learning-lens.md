# Learning Lens (Regret & Held-Out Exam)

Measure what the network genuinely generalized instead of relying on noisy raw teacher agreement.

## Features
- **Per-move regret:** Measures how much value the network lost relative to the best and worst legal moves (`0 %` = optimal, `100 %` = worst legal or illegal move).
- **Near-tie awareness:** Flags positions where the top two legal moves are within `5 %` of the spread so harmless misses stand apart from real mistakes.
- **Held-out exam (160 positions):** Fixed, seeded board set split into *Opening*, *Midgame*, *Endgame*, and *Crowded board* (40 each), excluded from training and guarded against replay-buffer leakage across all 8 board symmetries.
- **Side-effect-free evaluation:** Runs under `torch.no_grad()` without changing weights, optimizer state, or RNG.

## How to use
1. Start training in **Live training**; the **Learning Lens** panel updates on the right column.
2. Check **Exam accuracy**, **Exam regret**, **Blunders**, and **Near-ties (live)** alongside the per-phase bars.
3. Open **Progress** to compare the solid *Live agreement* curve against the dashed *Exam accuracy* curve.

![Progress chart and held-out exam curve in dark mode](../images/progress-exam-dark.png)
