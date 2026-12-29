# Live Training & 3D Network Tower

Watch a PyTorch MLP play and learn 2048 in real time with its activations, decision path, and teacher correction overlaid on the board.

## Features
- **3D network tower & 2D board toggle:** Switch anytime between **3D network** and **2D board**.
- **Color-coded decision cues:** Blue shows activations and the predicted move, orange highlights the strongest decision path, a green ring marks the teacher's move, and a red cross/wave flags a miss.
- **KPI strip & progress chart:** Track run state, rolling agreement (last 100 moves), loss, score, moves, games, and best-tile badges (`game`, `session`, `all time`).
- **Speed & layer controls:** Slide **Speed** smoothly from step-by-step inspection to turbo mode, or press **Step** (`N`) for a single move.
- **Light, dark, and multilingual UI:** Supports Light/Dark/System themes plus English, German, and French.

## How to use
1. Open the **Live training** tab (`Ctrl+1`).
2. Wait until the bottom status bar shows **Connected**.
3. Press **Start** (`Space`) for continuous training or **Step** (`N`) to inspect one move.
4. Drag to rotate the 3D view, scroll to zoom, and double-click to reset the camera.

![Live training dark mode with 3D network tower and Learning Lens](../images/live-training-dark.png)

![Live training light mode](../images/live-training-light.png)
