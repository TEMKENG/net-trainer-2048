# Using 2048 Net Trainer

<a name="first-minute"></a>
## The first minute

You open the app and see the **Live training** tab. On the left is a tower: a 2048 board at the bottom, a neural network above it, four arrows on top. On the right are panels with numbers.

Press **Start** (`Space`). A teacher begins to play 2048. Before each move the network guesses what the teacher will do. After each move it is corrected. You are watching it learn.

<a name="network-view"></a>
## Reading the network view

Follow one move from bottom to top:

1. **Blue rises through the network.** Bigger and bluer means more active. Grey means silent.
2. **An orange path appears.** These are the neurons that pushed hardest for the move the network chose.
3. **One arrow turns blue.** That is the network's move.
4. **A green ring marks the teacher's move.**
5. **Blue arrow inside the green ring:** the network was right. **Red arrow and red wave:** the network was wrong and updates its weights.
6. **The board moves.** Then the next move starts.

Drag to rotate, scroll to zoom, double-click to reset the camera.

<a name="progress"></a>
## Following the progress

Open **Progress**. *Agreement* shows how often the network picked the teacher's move over the last 100 moves. Random guessing gives about 25 %. **Best so far** and the **Best tile** bar show game, session, and all-time bests.

<a name="teacher"></a>
## Changing the teacher

Choose a heuristic (*Hold the corner*, *Collect points*, *Make room*, *Random playouts*), adjust look-ahead (1–10 moves), choose whose move is played (*Teacher* or *Network*), or switch to **I play** or **AI agent**.

<a name="human-play"></a>
## Playing yourself

Choose **I play** in **Teacher**. Play with arrow keys, W/A/S/D, or the four buttons under the view. Switch between **3D with network** and **2D board** at any time.

<a name="training"></a>
## Changing the training

Adjust batch size, steps per move, replay buffer size, learning rate, and optimizer while training runs.

<a name="network-layout"></a>
## Changing the network

Add or remove hidden layers (1–4 layers, 2–128 neurons each) and press **Rebuild network**.

<a name="experiments"></a>
## Learning Lens

Agreement alone is a noisy yardstick: in many positions two moves are almost equally good, so a "miss" there costs nothing. The **Learning Lens** panel shows what the network has really learned:

- **Regret** of each move: how much value the network's move loses compared with the teacher's best move, as a share of the gap between the best and the worst legal move (0 % = as good as the teacher). It is shown under *Last decision*.
- **Exam accuracy**: a fixed set of 160 positions from separate games, labelled once by the reference teacher and never trained on. Positions that appear in the training buffer (also rotated or mirrored) are skipped. The exam runs about every 100 moves; its result is the dashed line in the *Progress* chart.
- **Blunders**: exam positions where the network's move is closer to the worst move than to the best one.
- **Near-ties**: positions where the two best moves are almost equal. Agreement on clear positions versus near-ties tells you whether misses are harmless.
- **Skills by game phase**: exam accuracy for openings, midgames, endgames and crowded boards.

When you teach yourself or an AI agent teaches, the exam uses *Hold the corner* (look-ahead 2) as the reference.

## Running experiments

In **Experiments**, toggle one or more values per setting. Every combination becomes one run with identical starting weights and cached teacher data. Press **Start experiments**.

<a name="results"></a>
## Reading the results

Inspect **Effect of each setting**, **Parallel coordinates**, **Run table**, and click any run to see its learning curve, **Why this result?** (Shapley contributions), and **View live**.

<a name="agents"></a>
## Letting an AI play

Open **Settings → AI agents**, enable **Allow AI agents**, copy the setup snippet for Claude Code, Claude Desktop, or Codex, and ask the agent to play 2048.

<a name="settings"></a>
## Settings

Change language (German, English, French), theme (System, Light, Dark), reduce motion, win target, CPU threads, run mode, and AI agents at any time.

<a name="shortcuts"></a>
## Shortcuts

- `Space`: Start or pause
- `N`: Play one step
- `Arrow keys` / `W/A/S/D`: Play a move (when you are the teacher)
- `Ctrl+1` / `Ctrl+2`: Switch tabs
- `Ctrl+,`: Open settings
- `F1`: Open this guide
- Double-click on the 3D view: Reset camera
