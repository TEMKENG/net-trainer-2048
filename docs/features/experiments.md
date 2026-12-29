# Hyperparameter Experiments & Sweeps

Compare optimizers, learning rates, batch sizes, layer topologies, and teachers systematically via cross-product sweeps.

## Features
- **Search space builder:** Toggle multiple values per parameter (**Optimizer**, **Learning rate**, **Batch size**, **Layers**, **Epochs**, **Heuristic**, **Look-ahead**) and verify the exact run count before launching.
- **Main effects & Shapley contributions:** Shows how each setting shifts agreement, loss, or score on average and why the best run beat the mean.
- **Parallel coordinates & sortable run table:** Spot winning combinations at a glance and click any row to inspect run details.
- **Export:** Export sweep results directly via **Export CSV** or **Export JSON**.

## How to use
1. Switch to the **Experiments** tab (`Ctrl+2`).
2. Toggle two or more values under **Search space** and set **Samples** and **Seed**.
3. Click **Start experiments** (live training pauses automatically during the sweep).
4. Switch metrics between **Agreement**, **Loss**, and **Score**, then export results if needed.

![Experiments tab dark mode with Shapley bars and parallel coordinates](../images/experiments-dark.png)

![Experiments tab light mode](../images/experiments-light.png)
