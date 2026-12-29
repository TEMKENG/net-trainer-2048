# User Guide

This guide matches the built-in help inside the application (section 11 of the requirements).

## The first minute

Open the app on the **Live training** tab and press **Start** (`Space`). A heuristic teacher plays 2048 while the neural network predicts each move and learns from every correction.

![Live training light mode](../images/live-training-light.png)

## Reading the 3D network view

- **Blue**: neuron activations and the network's predicted move arrow.
- **Orange**: strongest contributing decision path from the chosen arrow down to the driving tiles.
- **Green ring**: the teacher's correct move.
- **Red arrow and wave**: shown on a miss as the correction flows backward.

Drag to rotate, scroll to zoom, and double-click to reset the camera.

## Playing yourself

In **Teacher**, select **I play**. Use Arrow keys, `W/A/S/D`, or the on-screen buttons. Switch between **3D with network** and **2D board** at any time.

## Learning Lens

The *Learning Lens* panel (right column, under *Last decision*) shows what the network has really learned:

- **Regret** of the last move.
- **Exam accuracy** on 160 held-out positions (the dashed line in *Progress*).
- **Blunders.**
- **Near-ties**: positions where a miss is harmless.
- **Skills by game phase.**

Details: [Learning Lens](../learning-lens.md).

## Running experiments

Open the **Experiments** tab, toggle multiple values per setting, verify the cross-product run count, and press **Start experiments**. Compare runs via main effects, parallel coordinates, learning curves, and exact Shapley contributions.

![Experiments tab showing main effects, Shapley contributions, and parallel coordinates](../images/experiments-dark.png)

## Shortcuts

| Key | Action |
|---|---|
| `Space` | Start or pause |
| `N` | Play one step |
| Arrows / `W A S D` | Move (in *I play* mode) |
| `Ctrl+1`, `Ctrl+2` | Switch tabs |
| `Ctrl+,` | Settings |
| `F1` | Built-in help |
