# 2048 Net Trainer: Requirements

> **Historical baseline specification (~35k tokens).** Current as-built architecture and refinements live in [Architecture](architecture.md), [ADR 0002: Event flow](adr/0002-event-flow.md), [Learning Lens](learning-lens.md), and [MCP Server](mcp.md). Automated coding agents should **stop reading here** unless verifying a specific `FR-*` / `NFR-*` clause by ID.



## 1. What we are building

### 1.1 Goal

A desktop app in which a small, fully connected neural network learns to play 2048.

The network does not learn from reward. It imitates a teacher. The teacher is a heuristic that looks a few moves ahead, a human who plays the game, or an AI agent such as Claude or Codex.

The app does three things:

1. It shows the learning live: the board, the network, the move it picks, and the correction.
2. It runs experiments over ranges of settings, so you can see which setting changes the result and by how much.
3. It lets AI agents play 2048 through the Model Context Protocol (MCP), on their own or as the network's teacher.

The project is also a learning project for PyTorch, Qt, Docker and CI/CD. Some architecture choices exist for that reason. They are marked.

### 1.2 In scope

- A 2048 game engine
- A teacher with four heuristics and adjustable look-ahead
- A configurable network with live training after every move
- A mode in which a human plays and acts as the teacher
- An MCP server through which AI agents play, and can teach
- Experiments as a cross product over value ranges, with analysis
- A Qt desktop UI, and a training service in a Docker container
- Tests, builds and releases through CI/CD

### 1.3 Out of scope for version 1

- Reinforcement learning
- Board sizes other than 4 × 4
- User accounts, multi-user operation, cloud hosting
- Mobile and web UIs

### 1.4 Non-commercial

The app is not sold. It has no license keys, no accounts, no telemetry and no network access beyond `localhost`.

## 2. Glossary

| Term | Meaning |
|---|---|
| Board | 4 × 4 cells. Each cell is empty or holds a power of two. |
| Move | Up, down, left or right. |
| Teacher | The source of the "correct" move: a heuristic, a human or an agent. Its move becomes the training label. |
| Look-ahead | How many of its own moves the teacher simulates. |
| Sample | A pair: a board (16 numbers) and the correct move. |
| Buffer | The last N samples (replay buffer). |
| Batch | Samples drawn at random for one training step. |
| Agreement | Share of positions where the network picks the teacher's move. |
| Run | One training with one fixed combination of settings. |
| Sweep | All runs produced from one search space. |
| Search space | The values chosen for each setting. |
| Win target | The tile that ends a game as won. Default 32768. |
| Session | One live training, from start until the app closes or the network is rebuilt. |
| Player | Whoever chooses the move that is actually played: the teacher, the network, a human or an agent. Not always the teacher (4.1.8). |
| Game | One play from the first two tiles to *won*, *lost* or *abandoned*. Every game has an id. |
| Best tile | The largest tile reached: in a game, a session, a sweep, or across all stored games. |
| Agent | An AI model that plays through the MCP server, for example Claude or Codex. |
| MCP | Model Context Protocol. The open protocol through which an AI client calls the tools of a server. |
| MCP client | The program the agent runs in, for example Claude Code, Claude Desktop or Codex. It starts the MCP server or connects to it. |
| Free game | An agent game that does not teach the network. |
| Teaching game | An agent game whose moves are training samples for the live session. |

## 3. Architecture

This section describes the system from the outside in: who uses it (3.1), which processes run (3.2), which modules exist and what they may import (3.3), who owns which state (3.4), how a move travels through the system (3.5), how it is installed (3.6), where it keeps its files (3.7), what happens when something fails (3.8), and why it is built this way (3.9).

`docs/architecture.md` contains the same views (15.4).

### 3.1 Context

```mermaid
flowchart LR
  U((User)) -->|plays, trains, compares| APP[2048 Net Trainer]
  A((AI agent: Claude, Codex)) -->|MCP tools| APP
  APP -->|reads and writes| FS[(Data folder: SQLite, models, data sets)]
  DEV((Developer)) -->|push, tag| CI[CI/CD]
  CI -->|packages, image, docs| APP
```

| Actor | Wants | Through |
|---|---|---|
| User | Watch a network learn, play, run experiments | The Qt window |
| AI agent | Play 2048, teach the network | The MCP server |
| Developer | Change the code safely, release it | The repository and CI/CD |

The app talks to nothing outside the computer (1.4). Every endpoint listens on `127.0.0.1`.

### 3.2 Processes

Problem: one process that draws the window, trains a network and answers an AI agent would stutter (D-10). So the work is split across processes, each with one job.

```mermaid
flowchart TB
  subgraph Host[The user's computer]
    UI[UI process: PySide6, no PyTorch]
    W[Worker process: core and PyTorch, optional MCP over HTTP]
    STDIO[MCP stdio process: nettrainer-mcp]
    AC[MCP client: Claude Code, Codex]
    DB[(Data folder)]
  end
  subgraph Docker[Docker container, optional]
    SVC[Service process: FastAPI, core and PyTorch, MCP at /mcp]
    VOL[(Volume /data)]
  end
  UI <-->|pipe: commands and events| W
  UI <-->|REST and WebSocket| SVC
  AC <-->|stdio| STDIO
  AC <-->|Streamable HTTP| W
  AC <-->|Streamable HTTP| SVC
  W --> DB
  STDIO --> DB
  SVC --> VOL
```

| Process | Started by | Runs | Imports PyTorch | Writes |
|---|---|---|---|---|
| UI | The user | Window, views, settings | No (D-13) | Its settings (`QSettings`) |
| Worker | The UI, in local mode | Live session, sweeps, optional MCP endpoint | Yes | Data folder |
| Service | Docker | Same as the worker, plus REST, WebSocket and the MCP endpoint | Yes | Volume `/data` |
| MCP stdio | The MCP client | Agent games, without training | No | Data folder |

| ID | Requirement |
|---|---|
| ARC-01 | In local mode the UI starts exactly one worker process and stops it when the window closes. |
| ARC-02 | The UI talks to one backend at a time: the worker or the service. The run mode decides which. |
| ARC-03 | Inside the worker and the service, one thread owns the live session. Other threads, including the MCP endpoint, hand it commands through a queue. No two threads change a session at the same time. |
| ARC-04 | The MCP stdio process never trains a network. Teaching needs a live session, and only the worker and the service have one. |

### 3.3 Modules and what they may import

```mermaid
flowchart BT
  engine --> numpy[(NumPy)]
  teacher --> engine
  model --> engine
  training --> model
  games --> engine & teacher & storage
  session --> games & model & training
  experiments --> games & training
  worker --> session & experiments & mcpserver
  service --> session & experiments & mcpserver
  mcpserver --> games & teacher & messages
  gui --> messages & config
```

An arrow means "imports". Nothing else is allowed.

| Module | Job | May import |
|---|---|---|
| `core.engine` | The rules of 4.1: board, move, new tile, end of game | NumPy, standard library |
| `core.teacher` | Heuristics, look-ahead search | `core.engine` |
| `core.model` | Network, board encoding, decision path | PyTorch, `core.engine` |
| `core.training` | Buffer, training step, optimizers, seeds | PyTorch, `core.model` |
| `core.storage` | SQLite and files in the data folder | Standard library |
| `core.games` | The life of a game (4.1.7), game ids, players, records, best tile | `core.engine`, `core.teacher`, `core.storage` |
| `core.session` | One live session: the sequence of 4.4 | `core.games`, `core.model`, `core.training` |
| `core.experiments` | Search space, cross product, runner | `core.games`, `core.training` |
| `core.analysis` | Main effects, Shapley contributions | NumPy |
| `core.messages` | Typed commands and events (9.4) | Pydantic |
| `core.config` | Typed configuration (8.1) | Pydantic |
| `worker` | Entry point of the worker process | `core`, `mcpserver` |
| `service` | REST, WebSocket, mounts the MCP endpoint | FastAPI, `core`, `mcpserver` |
| `mcpserver` | MCP tools, resources and prompt; the stdio entry point | MCP SDK, `core.games`, `core.teacher`, `core.messages`. Teaching goes through an interface that the worker or the service passes in. |
| `gui` | Windows, views, charts, themes, translations | PySide6, pyqtgraph, `core.messages`, `core.config` |

| ID | Requirement |
|---|---|
| ARC-05 | `core` imports nothing from `gui`, `service`, `worker` or `mcpserver`, and none of PySide6, FastAPI or the MCP SDK. |
| ARC-06 | `gui` imports only `core.messages` and `core.config` from `core`. It never imports PyTorch (D-13). |
| ARC-07 | Only `core.storage` touches the database and the data folder. |
| ARC-08 | The rules of this section are import-linter contracts. CI fails on any violation, so the diagram cannot drift from the code. |

### 3.4 Who owns which state

Problem: when two parts of a program change the same thing, they get in each other's way. So every piece of state has exactly one owner. Everyone else asks the owner.

| State | Owner | Others get it through |
|---|---|---|
| Live session: current game, network weights, optimizer, buffer, statistics | The session thread in the worker or the service | Events (9.4); they change it with commands |
| Teaching game of an agent | The live session. It is the session's current game. | MCP tools; events |
| Free agent games | `core.games` in the process that hosts the MCP endpoint | MCP tools |
| A sweep and its runs | The sweep thread in the worker or the service | Events; REST |
| Finished games, moves, records, runs, epochs | The SQLite file | `core.storage`, called by the backend |
| Models and data sets | Files in the data folder | `core.storage` |
| Window settings (theme, language, layout) | The UI process (`QSettings`) | – |
| Settings the worker needs (threads, win target, AI agents) | The UI process | The `configure` command |

| ID | Requirement |
|---|---|
| ARC-09 | The UI keeps no state of its own about a game or a session. It draws what the latest event says. |
| ARC-10 | A game is written to the database when it starts and when it ends. Its moves are written in batches at least every 2 seconds. A crash loses at most the last 2 seconds of moves. |

### 3.5 Runtime flows

These flows show local mode. In service mode the pipe is replaced by REST and WebSocket (9.3). Everything else is the same.

#### 3.5.1 Start-up

```mermaid
sequenceDiagram
  participant U as User
  participant UI as UI process
  participant W as Worker process
  U->>UI: open the app
  UI->>UI: show the window within 2 s (NFR-UI-07)
  UI->>W: start the process
  W->>W: import PyTorch, open the database
  W-->>UI: ready (version, threads, records)
  UI->>UI: enable Start
  opt AI agents allowed
    W->>W: open the MCP endpoint on 127.0.0.1:8765
    W-->>UI: mcp_status (address, agents)
  end
```

#### 3.5.2 One move with a heuristic teacher

```mermaid
sequenceDiagram
  participant S as Session thread
  participant N as core.model
  participant T as core.teacher
  participant TR as core.training
  participant G as core.games
  participant UI as UI process
  S->>N: predict(board)
  N-->>S: probabilities, activations, decision path
  S->>T: best_move(board, heuristic, look-ahead)
  T-->>S: correct move, value of each move
  S->>TR: add the sample, train S steps of B samples
  TR-->>S: loss
  S->>G: play the player's move
  G-->>S: new board, gain, new tile, status, best tile
  S-->>UI: move event (rate-limited, 9.5)
  opt the game ended
    S->>G: store the game
    S-->>UI: game_over, and record if one was beaten
  end
```

#### 3.5.3 One move by a human

1. The user presses a key. The UI sends `step(direction)` and does not wait.
2. The session thread checks the move. An invalid move returns an `error` event with the code `INVALID_MOVE`. Nothing else happens.
3. The prediction for this board already exists. It was computed when the board appeared (FR-HUM-06).
4. The session plays the move, sends the `move` event, and computes the prediction for the next board.
5. Training for the move is queued. The queue length is part of every `move` event.

#### 3.5.4 One move by an agent that teaches

```mermaid
sequenceDiagram
  participant A as Agent (MCP client)
  participant M as MCP endpoint (worker)
  participant S as Session thread
  participant UI as UI process
  A->>M: tools/call make_move(game_id, left, note)
  M->>S: agent_move(game_id, left, note)
  S->>S: check the game id and the move
  S->>S: the prediction for this board already exists
  S->>S: play the move, add a tile
  S-->>UI: move event (player agent, note)
  S-->>M: board, gain, new tile, status, network guess
  M-->>A: tool result
  S->>S: train on (board, left) in the background
```

#### 3.5.5 One move by an agent in a free game

The same as 3.5.4, without the session: the MCP endpoint calls `core.games` directly, and nothing is trained. This is the only kind of game the stdio server offers.

#### 3.5.6 A sweep

```mermaid
sequenceDiagram
  participant UI as UI process
  participant X as Sweep thread
  participant T as core.teacher
  participant TR as core.training
  participant G as core.games
  participant DB as core.storage
  UI->>X: start_sweep(search space)
  X->>X: pause the live session (FR-UI-04)
  loop each teacher and look-ahead
    X->>T: play games, collect samples (or load the cached set)
    X-->>UI: sweep_progress (samples, best tile of the teacher)
  end
  loop each run
    X->>TR: train the epochs
    X-->>UI: sweep_progress (epoch, metrics)
    X->>G: 5 test games, the network plays
    X->>DB: store the run, its epochs and its games
    X-->>UI: run_done (metrics, best tile)
  end
  X-->>UI: sweep_done
```

### 3.6 Deployments

| Setup | What runs | When to use it |
|---|---|---|
| A. Desktop | UI and worker on the user's computer. Optional MCP endpoint `http://127.0.0.1:8765/mcp`. | The default. No Docker needed. |
| B. Desktop and container | UI on the computer. Service in Docker on `127.0.0.1:8000`, MCP at `http://127.0.0.1:8000/mcp`. | Learning Docker; keeping training apart from the desktop. |
| C. Agent only | `nettrainer-mcp`, started by the MCP client over stdio. No window. | An agent plays on its own. Its games appear in the app's records later. |

A and C use the same data folder, so they see each other's games. The container in B uses its own volume. Bind-mount the data folder into the container to share it.

### 3.7 Files and configuration

The data folder is the system's application data location, as Qt reports it (`QStandardPaths.AppDataLocation`):

| System | Data folder |
|---|---|
| Windows | `%APPDATA%\NetTrainer` |
| macOS | `~/Library/Application Support/NetTrainer` |
| Linux | `~/.local/share/NetTrainer` |
| Container | `/data` |

```
NetTrainer/
├── nettrainer.sqlite      # games, moves, sweeps, runs, epochs
├── models/<run_id>.pt
├── data/<teacher>-<depth>-<samples>-<seed>-<win_target>.npz
└── logs/                  # JSON logs, one file per day, 7 days kept
```

Environment variables override the settings:

| Variable | Meaning | Default |
|---|---|---|
| `NETTRAINER_DATA_DIR` | The data folder | See the table above |
| `NETTRAINER_THREADS` | CPU threads for training | Cores minus one |
| `NETTRAINER_LOG_LEVEL` | `debug`, `info`, `warning` or `error` | `info` |
| `NETTRAINER_MCP_PORT` | Port of the MCP endpoint in local mode | `8765` |
| `NETTRAINER_MCP_TOKEN` | Bearer token of the MCP endpoint over HTTP | Generated on first start |
| `NETTRAINER_MCP_HINTS` | Whether agents may ask for hints | `true` |

### 3.8 When something fails

| Failure | What the user sees | What the system does |
|---|---|---|
| The worker process crashes | A message that training stopped, with *Restart* | The UI starts a new worker. Stored games and runs are safe. The live network is lost unless it was saved. |
| The service cannot be reached | The status bar says *disconnected*; controls wait | It reconnects with growing pauses (FR-WS-06) |
| The database is busy | Nothing, unless it lasts | It waits up to 5 seconds (SQLite busy timeout), then sends an `error` event `STORAGE_BUSY` |
| The data folder is not writable | A message naming the folder, with *Choose another folder* | Training continues in memory. Nothing is stored. |
| The port of the MCP endpoint is taken | The setting shows the port as busy | The endpoint stays off until the user picks another port |
| An MCP client disconnects during a game | The game shows *waiting for the agent* | The game stays open. The agent continues with its game id. After 24 hours without a move the game is abandoned. |
| An agent sends an invalid move | *Last decision* shows the rejected move | The tool returns `INVALID_MOVE` with the valid moves. The game does not change. |

### 3.9 Decisions

Each decision states the problem first, then the choice, then the reason.

**D-01: `core` knows nothing about Qt or HTTP.**
Problem: logic that lives inside widgets cannot be tested without a screen and cannot run in a container.
Decision: `core` imports neither PySide6 nor FastAPI.
Why: the same code runs in tests, in the desktop app and in the service.

**D-02: `core.engine` depends on NumPy only.**
Problem: the engine is called millions of times, by the teacher's search, by data generation and by test games. It is also needed where PyTorch is not, for example when a human simply plays.
Decision: the engine is plain game rules. A single board is handled with Python integers. Many boards at once are handled with NumPy arrays. No PyTorch, no Qt.
Why:
- *Speed.* A PyTorch call has a fixed overhead per operation. For one tiny board that overhead is larger than the work. A measurement on the development machine gave about 1.4 million single-board moves per second in pure Python and about 70 million per second for NumPy batches.
- *Start-up and tests.* Importing PyTorch takes seconds. Engine tests should run in milliseconds and without PyTorch installed.
- *Clear boundary.* The engine produces boards. `core.model` turns boards into tensors. Only one place knows about tensors.

**D-03: two run modes behind one interface.**
Problem: Docker is a goal of the project, but the app must also work on a machine without Docker.
Decision: an abstract `TrainerBackend` with two implementations. `LocalBackend` runs `core` in a worker process (D-10). `ServiceBackend` talks to the container. Views only know `TrainerBackend`.
Why: the UI code is identical in both modes. The mode is a setting.

**D-04: the UI stays out of the container.**
Problem: showing a Qt window from inside a container needs different tricks on Windows, macOS and Linux.
Decision: the image contains the service only.

**D-05: PySide6.**
Problem: PyQt6 is GPL or commercial. PySide6 is LGPL.
Decision: PySide6. It is the official Qt binding, and the LGPL places no condition on our own source code.
Why this is settled: the app is non-commercial, so no commercial license is needed either way.

**D-06: SQLite stores runs and games.**
Problem: a sweep produces up to 300 runs, each with one row of metrics per epoch. Live play produces one result per game. We need to keep all of it across restarts, sort and filter it ("all Adam runs, best agreement first"), ask "what is the best score so far?", and not lose data when a training crashes halfway.
Decision: one SQLite file, written only by `core.storage`. Network weights stay in ordinary files. The database stores their paths.
Why SQLite and not JSON files: sorting, filtering and "best so far" are one query instead of loading every file. A write either happens completely or not at all.
Why SQLite and not a database server: it is a single file, it needs no extra process or container, and the driver ships with Python. It adds no dependency.
How it fits the architecture:
- In local mode the worker process writes to the file in the user's data folder.
- In service mode the service writes to the file in the container's volume.
- The MCP stdio process writes to the same file as the worker (setup C in 3.6).
- The UI never opens the database. It asks its backend.
- So several processes may write. SQLite lets one writer in at a time and makes the others wait. The database runs in WAL mode with a busy timeout, and every write is one short transaction, so the wait stays in milliseconds.

**D-07: live updates are pushed, not polled.**
Problem: in service mode the UI must show every move as it happens. With plain HTTP the UI would have to ask "anything new?" many times per second.
Decision: one WebSocket per session. The service pushes a message after each move. Commands still go over REST.
Section 9 walks through it step by step.

**D-08: CPU only.**
Problem: a GPU build of PyTorch is several gigabytes, needs a second Docker image and gives slightly different numbers than the CPU. For networks this small it is also no faster, because moving a batch to the GPU costs more than computing it.
Decision: all training and inference runs on the CPU.
Why: one build, one image, one set of numbers, a small download.

**D-09: reproducible by default.**
Problem: if two runs differ in a setting and also in their random start, you cannot tell which one caused the difference.
Decision: every run stores its full configuration and its seed. Same configuration, same seed, same machine: same numbers.

**D-10: computation runs in its own process.**
Problem: Python lets only one thread execute Python code at a time. A teacher search in a worker thread would take time away from the UI thread, and the window would stutter.
Decision: in local mode, engine, teacher and training run in a separate worker process. It exchanges messages with the UI through a pipe. In service mode the container is that separate process.
Why: the UI never competes with the computation for the interpreter. This is what makes section 5.2 reachable.

**D-11: the MCP server is a third adapter over `core`.**
Problem: an AI agent cannot click buttons. It needs functions it can call, each with a description it can read.
Decision: an MCP server offers the game as tools. Like the service, it is a thin adapter over `core`. It runs in two ways: over stdio, started by the MCP client, or over Streamable HTTP inside the worker or the service.
Why MCP: Claude, Codex and most other agent tools speak it, so one server serves all of them. Why two transports: stdio needs no running app and no open port. HTTP inside the running app lets the user watch the agent and lets the agent teach the network.

**D-12: games are held by id, not by connection.**
Problem: an agent may reconnect, run several games, or think for minutes between moves. MCP revision 2026-07-28 also removed protocol sessions: every call stands alone.
Decision: `start_game` returns a game id. Every other game tool takes it as an argument. The game lives on the server under that id.
Why: a game survives a reconnect, and the server behaves the same for older and newer protocol revisions.

**D-13: the UI process never imports PyTorch.**
Problem: importing PyTorch takes seconds and hundreds of megabytes.
Decision: only the worker, the service and the tests import it. The UI speaks in messages (`core.messages`).
Why: the window opens fast (NFR-UI-07) and stays small.

## 4. Functional requirements

"Must" marks a requirement. "Should" marks something wanted but optional.

### 4.1 The game: rules and how it is played

This section is the rule book. It is normative. `core.engine` implements it, `docs/game-rules.md` repeats it, and the MCP server hands it to agents (9.9). Every example in it is an automated test (section 16).

#### 4.1.1 Board and directions

The board has 4 rows and 4 columns. Row 0 is at the top, row 3 at the bottom. Column 0 is on the left, column 3 on the right. A cell is named by `(row, column)`. In a flat list of 16 values, cell `(r, c)` has the index `4·r + c`:

```
          col 0  col 1  col 2  col 3
row 0       0      1      2      3
row 1       4      5      6      7
row 2       8      9     10     11
row 3      12     13     14     15
```

A cell is empty (stored as `0`) or holds a tile: 2, 4, 8, and so on up to 32768.

| Direction | Number | Tiles move toward |
|---|---|---|
| up | 0 | row 0 |
| down | 1 | row 3 |
| left | 2 | column 0 |
| right | 3 | column 3 |

The numbers are used wherever a direction is stored as a number: network output, messages, data sets, the database.

On screen, the 2D board shows row 0 at the top. The 3D view shows row 0 at the back and row 3 at the front, so *up* pushes the tiles away from you (FR-VIS-05).

#### 4.1.2 Start

A new game starts with an empty board. Two tiles appear, one after the other, by the rule in 4.1.5. Score and move count are 0.

#### 4.1.3 A move

A move works on four lines at once: the four rows for *left* and *right*, the four columns for *up* and *down*. Each line is read from the side the tiles move toward, its *front*:

| Direction | Lines | Each line is read from |
|---|---|---|
| left | rows 0 to 3 | column 0 to column 3 |
| right | rows 0 to 3 | column 3 to column 0 |
| up | columns 0 to 3 | row 0 to row 3 |
| down | columns 0 to 3 | row 3 to row 0 |

For each line:

1. Take its tiles in reading order and drop the empty cells.
2. Walk through the tiles from the front. If a tile equals the next one, both become one tile of twice the value, and the walk continues after the pair. Otherwise the tile stays, and the walk continues with the next tile.
3. Write the result back starting at the front. Fill the rest of the line with empty cells.

A tile merges at most once per move. A tile created by a merge never merges again in the same move.

The move is **valid** if at least one cell changed. Otherwise it is **invalid**: nothing happens, no tile appears, and the move count stays the same.

One line, moved left (`.` is empty):

| Before | After | Gain | What it shows |
|---|---|---|---|
| `2 2 . .` | `4 . . .` | 4 | Two equal tiles merge |
| `2 2 2 .` | `4 2 . .` | 4 | The pair nearest the front merges first |
| `2 2 2 2` | `4 4 . .` | 8 | Two pairs, two merges |
| `4 4 8 .` | `8 8 . .` | 8 | A new 8 does not merge again in the same move |
| `2 . 2 4` | `4 4 . .` | 4 | Gaps close before tiles merge |
| `. . . 2` | `2 . . .` | 0 | A tile slides without merging |
| `2 4 8 16` | `2 4 8 16` | 0 | Nothing changes in this line |

Moving right reads the line from the other end: `2 2 2 .` becomes `. . 2 4`.

A whole board, moved up:

```
before          after up
2 . 2 4         4 4 4 4
2 4 . .         4 . 2 .
. . 2 .         . . . .
4 . 2 .         . . . .
```

Column 0 reads `2 2 . 4` from the top and becomes `4 4 . .`. Column 2 reads `2 . 2 2` and becomes `4 2 . .`. Columns 1 and 3 only slide. The gain is 4 + 4 = 8.

#### 4.1.4 Score

The **gain** of a move is the sum of the tiles created by merging. The **score** of a game is the sum of all gains. Sliding and new tiles add nothing. In the board above, the move gains 8.

#### 4.1.5 New tile

After every valid move one tile appears, unless the move won the game (4.1.6):

1. One of the empty cells is chosen. Each has the same chance.
2. The tile is a 2 with a chance of 0.9 and a 4 with a chance of 0.1.

After a valid move there is always at least one empty cell: either a tile moved and left its cell, or two tiles merged into one.

Every game has its own random generator, created from the game's seed. It draws the cell first and the value second. The same seed and the same moves always give the same game.

#### 4.1.6 End of a game

After every valid move, in this order:

1. **Won.** If a tile equal to the win target exists, the game ends at once. No tile appears.
2. Otherwise a new tile appears (4.1.5).
3. **Lost.** If no direction is valid any more, the game ends.

A game can also be **abandoned**: the player ends it early, for example with *Rebuild network*, the MCP tool `end_game`, or by closing the app.

The win target is 2048, 4096, 8192, 16384 or 32768. The default is 32768 (FR-ENG-08). The game ends as soon as the win target appears, so no tile larger than 32768 can ever exist (FR-ENG-07).

How long a game takes: merging never changes the sum of all tiles, and every new tile adds 2 or 4, on average 2.2. A tile of value V needs a sum of at least V. So on average a game needs at least about 930 moves to reach 2048, and at least about 14,900 moves to reach 32768.

#### 4.1.7 The life of a game

```mermaid
stateDiagram-v2
  [*] --> playing: two tiles appear
  playing --> playing: valid move
  playing --> won: the win target appears
  playing --> lost: no valid move left
  playing --> abandoned: ended early
  won --> [*]
  lost --> [*]
  abandoned --> [*]
```

An invalid move does not change the state. Every game records its id, seed, win target, player, the agent's name for agent games, start and end time, moves, score, best tile, status, and whether hints were used (FR-AGT-10).

#### 4.1.8 Who chooses the move

Two roles are easy to mix up:

- The **teacher** says which move is correct. That move becomes the training label.
- The **player** chooses the move that is actually played.

Usually they are the same. They differ when the network plays (FR-LIV-04): the teacher still labels every board, but the network's move is played.

| Player | How it chooses | Where | Its moves teach the network |
|---|---|---|---|
| Teacher (heuristic) | Look-ahead search (4.2) | Live training | Yes |
| Network | The most probable valid move (FR-NET-04) | Live training, test games of a sweep | No. The teacher still labels each board. |
| Human | Keys or buttons | Live training with *I play* | Yes |
| Agent | The MCP tool `make_move` | A teaching game in live training, or a free game | Yes in a teaching game, no in a free game |

Records are kept per player (FR-REC-05).

#### 4.1.9 Requirements for the engine

| ID | Requirement |
|---|---|
| FR-ENG-01 | The engine implements 4.1.1 to 4.1.6 exactly. |
| FR-ENG-02 | The gain of a move follows 4.1.4. Tiles that only slide, and new tiles, add nothing. |
| FR-ENG-03 | An invalid move changes nothing: no tile, no move count, no gain (4.1.3). |
| FR-ENG-04 | New tiles follow 4.1.5: a uniform empty cell, a 2 with 90 %, a 4 with 10 %. |
| FR-ENG-05 | A game is **lost** when no valid move is left after the new tile. |
| FR-ENG-06 | A game is **won** as soon as a tile with the win target appears. Play stops. No further tile appears. |
| FR-ENG-07 | No tile is ever larger than 32768. |
| FR-ENG-08 | The win target is configurable: 2048, 4096, 8192, 16384 or 32768. The default is 32768. It applies to live training, human play, agent games, data generation and test games. |
| FR-ENG-09 | All randomness in the engine comes from a generator created from a seed, drawn in the order of 4.1.5. |
| FR-ENG-10 | The engine offers a single-board API and a batch API (many boards per call). |
| FR-ENG-11 | The internal board representation is an implementation choice. It must meet NFR-01 and NFR-02. A 64-bit board with a precomputed row table is the recommended way to get there. |
| FR-ENG-12 | Every example in 4.1 is an automated test. |
| FR-ENG-13 | A stored game can be replayed from its seed and its list of moves. The replay reaches the same board and score. |

### 4.2 Teacher

| ID | Requirement |
|---|---|
| FR-TCH-01 | Four heuristics can be selected: *Hold the corner*, *Collect points*, *Make room*, *Random playouts*. |
| FR-TCH-02 | The look-ahead is adjustable from 1 to 10 moves. |
| FR-TCH-03 | For the first three heuristics the search alternates two steps: for each possible new tile it takes the average, for each own follow-up move it takes the maximum (expectimax). |
| FR-TCH-04 | The first 3 moves are searched in full, with the new tile placed on up to 6 empty cells (up to 3 when the look-ahead is 4 or more). Further moves are played greedily: the move with the best immediate evaluation. |
| FR-TCH-05 | *Hold the corner* evaluates a board as: sum of tile value times cell weight. Weights follow a snake line from one corner, each a quarter of the one before. Plus 0.6 per empty cell. |
| FR-TCH-06 | *Collect points* evaluates a line of play as: sum of the scores gained along the way, plus 0.5 per empty cell. |
| FR-TCH-07 | *Make room* evaluates a board as: 3 per empty cell, minus 0.45 times the sum of exponent differences between neighbours, plus the exponent of the largest tile. |
| FR-TCH-08 | *Random playouts* plays 14 games with random moves per starting move, each for the chosen number of moves. The value is the average of points gained plus 2 per empty cell. |
| FR-TCH-09 | The teacher returns the best move, the value of all four moves and the list of valid moves. |
| FR-TCH-10 | An evaluation must not consist only of the sum of tile values. A move never changes that sum, so it cannot tell moves apart. |

### 4.3 Network

| ID | Requirement |
|---|---|
| FR-NET-01 | Input: 16 values. Each is the cell's exponent divided by 15. Empty is 0. |
| FR-NET-02 | 1 to 4 hidden layers with 2 to 128 neurons each, ReLU activation. |
| FR-NET-03 | Output: 4 values. Softmax turns them into one probability per move. |
| FR-NET-04 | The chosen move is the most probable *valid* move. |
| FR-NET-05 | Initial weights use He initialisation and come from a seed. |
| FR-NET-06 | A model can be saved and loaded together with its configuration. |

### 4.4 Live training

The order within one move is binding:

1. The network predicts a move for the current board.
2. The teacher names the correct move.
3. Board and correct move go into the buffer as one sample.
4. The network trains: S steps, each on B samples drawn at random from the buffer. In each step the error (cross-entropy) is averaged over the batch, then the weights are updated once.
5. Only then is the move played and the new tile spawned.

This is the logical order. It says what the network knows at each point. It does not mean the screen waits for training. When a human or an agent plays, the next prediction does not wait either: it uses the weights of that moment, and samples queue up (FR-HUM-06, 3.5.3, 3.5.4).

| ID | Requirement |
|---|---|
| FR-LIV-01 | Agreement is computed from steps 1 and 2, before the network trains on that board. |
| FR-LIV-02 | These can be changed while training runs: batch size (1 to 512), steps per move (1 to 16), buffer size (1 to 10000), learning rate, optimizer. |
| FR-LIV-03 | Optimizers: SGD, SGD with momentum 0.9, Adam, AdamW (weight decay 0.01). |
| FR-LIV-04 | The user chooses whose move is played: the teacher's or the network's. |
| FR-LIV-05 | A batch is drawn without replacement whenever the buffer holds at least B samples. |
| FR-LIV-06 | The buffer rejects a board it already holds. This can be switched off. |
| FR-LIV-07 | Should: each sample is also stored in its 8 rotations and reflections, with the move rotated to match. |
| FR-LIV-08 | Changing the teacher or the heuristic empties the buffer. The weights stay. |
| FR-LIV-09 | Speed is adjustable from single step to turbo (several moves per screen update). |
| FR-LIV-10 | The view shows: agreement over the last 100 moves, loss, moves, score, games, the learning curve, and the best tile (FR-REC-10). |
| FR-LIV-11 | The view shows the five steps above as a short list, filled with the current settings. |

### 4.5 Human play

| ID | Requirement |
|---|---|
| FR-HUM-01 | A human plays with the arrow keys, W/A/S/D or on-screen buttons. Every move is a training sample. |
| FR-HUM-02 | While a human plays, the view does not rotate. Left and right on screen match left and right in the game. |
| FR-HUM-03 | The user can switch between the 3D view with the network and a plain 2D board in the classic 2048 look. |
| FR-HUM-04 | An invalid move is rejected and creates no sample. |
| FR-HUM-05 | The network's prediction is computed before the human's move and shown after it, so it does not influence the player. This can be switched off. |
| FR-HUM-06 | The board reacts to a key press at once. The prediction for a board is computed as soon as that board appears. Training for a move runs in the background and never delays the next move. If the player is faster than training, samples wait in a queue. |

### 4.6 Best results

Problem: while a game runs, the current score means little without something to compare it to.

| ID | Requirement |
|---|---|
| FR-REC-01 | The live view always shows a "Best so far" panel next to the current values. |
| FR-REC-02 | The panel shows four records: highest score, largest tile, longest game in moves, highest agreement over 100 moves. |
| FR-REC-03 | Each record is shown twice: for this session and for all time. |
| FR-REC-04 | The panel updates after every move. When the running game beats a record, the new value is shown at once and marked as a new record. It does not wait for the game to end. |
| FR-REC-05 | Records are kept separately per player: teacher, network, human, and each agent by name. A network should not be compared to the teacher's scores. |
| FR-REC-06 | Records are kept per win target. A game that stops at 2048 is not compared with one that may run to 32768. |
| FR-REC-07 | Every finished game is stored (4.6 reads its all-time values from these rows). |
| FR-REC-08 | While a sweep runs, the results area shows the best run so far for the selected metric. It updates after every finished run. |
| FR-REC-09 | The user can reset the all-time records. The app asks for confirmation first. |

#### Best tile during training

Problem: the score grows slowly and says little at a glance. The best tile is what a 2048 player looks at, and it should never be hidden in a panel.

| ID | Requirement |
|---|---|
| FR-REC-10 | During live training the control bar under the network view always shows the best tile, three times: in the running game, in this session, and of all time for this player and win target. Each is drawn as a small tile in its board colour, with its number. |
| FR-REC-11 | When the running game reaches a tile larger than the session's best, that tile is highlighted for two seconds, and the learning curve gets a mark at that move, labelled with the tile. With *Reduce motion* the highlight is a still colour. |
| FR-REC-12 | The *Progress* panel shows a tile ladder: for every tile from 256 up to the win target, how many games of this session reached it, and what share of the games that is. |
| FR-REC-13 | During a sweep: while the teacher generates data, the progress line shows the best tile the teacher has reached. Each finished run shows the best tile of its test games. The results header shows the best tile of all runs so far and which run reached it. The run table has a column *Best tile*. |
| FR-REC-14 | Agent games follow the same rules. `get_records` returns the best tile per agent (9.9.2). |

### 4.7 Experiments

| ID | Requirement |
|---|---|
| FR-EXP-01 | For each setting the user selects one or more values: optimizer, learning rate, batch size, layers, epochs, heuristic, look-ahead. |
| FR-EXP-02 | The user can type own values: epochs 1 to 300, learning rate up to 1, batch size 1 to 512, layers as a list such as `48,24`. |
| FR-EXP-03 | The sweep is the cross product of all selected values. The number of runs is shown before the start. The upper limit per sweep is a setting (default 300). |
| FR-EXP-04 | **Same start for all.** All runs of a sweep use the same seed for initial weights, batch order and test games. Runs with the same layers start from identical weights. |
| FR-EXP-05 | Runs with the same teacher and look-ahead use the same data set. It is generated once and cached. |
| FR-EXP-06 | The data set is split deterministically: 80 % training, 20 % validation, **grouped by game** so near-identical positions of one game never appear in both parts. Runs also report `val_acc_legal` (most probable *legal* move, as in live agreement). |
| FR-EXP-07 | One epoch passes once over all training samples, without replacement. |
| FR-EXP-08 | After each epoch the run records agreement and loss on the validation data and loss on the training data. |
| FR-EXP-09 | After training, each network plays 5 test games alone. Recorded: mean score, best tile, games won. The win target ends a game as won. |
| FR-EXP-10 | If the loss becomes infinite or not a number, the run is marked as diverged and the sweep continues. |
| FR-EXP-11 | A sweep can be cancelled. Finished runs are kept. |
| FR-EXP-12 | Should: several seeds per combination, reported as mean and spread. This separates chance from real effect. |
| FR-EXP-13 | Sweeps and runs are stored and can be reopened later. |

### 4.8 Analysis

| ID | Requirement |
|---|---|
| FR-ANA-01 | **Main effects.** For each setting and value: the mean of the metric over all runs with that value, plus the worst and the best run. |
| FR-ANA-02 | **Parallel coordinates**, as in TensorBoard's HParams view. One line per run, from its settings to its results. Colour follows the selected metric. A click selects the run. |
| FR-ANA-03 | **Learning curves.** Metric per epoch. The selected run is highlighted, all others sit in the background. |
| FR-ANA-04 | **Run table.** Only the columns that differ, plus the metrics. Sortable. Details appear only after a run is selected. |
| FR-ANA-05 | **Contribution per setting (Shapley).** For the selected run: how each setting moves the result away from the mean of all runs. Computed exactly on the full grid, without a surrogate model. |
| FR-ANA-06 | **Interactions.** A heat map for two selectable settings: mean metric per pair of values. |
| FR-ANA-07 | The metric can be switched: agreement, loss, score. |
| FR-ANA-08 | Export: runs as CSV and JSON, charts as PNG. Should: metrics in TensorBoard format. |
| FR-ANA-09 | A trained network from a run can be loaded into the live view. |

### 4.9 Network view

Problem: a list of numbers does not show how a network decides. The view must let you watch one decision travel through the network, and see what happens when it is wrong.

#### What you see

| ID | Requirement |
|---|---|
| FR-VIS-01 | The view is a 3D scene built as a tower. From bottom to top: the board, the input layer, the hidden layers, the output. |
| FR-VIS-02 | **Board.** A flat 4 × 4 plate. Each tile is a block. A higher value makes the block taller and moves its colour along one colour ramp. The number floats above the tile and is never hidden by the network. |
| FR-VIS-03 | **Input layer.** 16 neurons in a 4 × 4 grid, each exactly above its cell. A vertical beam joins each cell to its neuron. |
| FR-VIS-04 | **Hidden layers.** Each layer is a flat grid of spheres, as square as possible. Layers are stacked with equal spacing. The tower's height is fixed: with more layers the spacing shrinks, with more neurons the spheres shrink, so the whole network stays in view. |
| FR-VIS-05 | **Output.** Four arrows placed like a compass seen from the front: up at the back, down at the front, left on the left, right on the right. Each arrow points in its direction of play. |
| FR-VIS-06 | **Connections.** A line joins every neuron to every neuron of the next layer. At rest the lines are faint. |
| FR-VIS-07 | **Labels.** At the left edge, one label per level: *Board*, *Input · 16 cells*, *Layer 1 · 32*, and so on, *Output · 4 moves*. Labels stay level with their layer when the camera moves. |
| FR-VIS-08 | **Legend.** A legend for the colours is always visible under the scene. |
| FR-VIS-09 | When the network is rebuilt, the scene is rebuilt to match. |

#### Which neurons fire, and when

Every move plays this sequence. The time it takes follows the speed setting.

| Step | Trigger | What fires | How it looks |
|---|---|---|---|
| 1. Forward pass | The network predicts | Every neuron, by its activation | A wave from bottom to top, one layer after the other. A neuron grows and shifts from grey to blue with its activation. A line shifts to blue with its signal (weight times activation, scaled per layer). A neuron with activation 0 stays grey. |
| 2. Decision path | The prediction is done | The neurons and connections that contributed most to the chosen move | They turn orange, their lines become thick, and they pulse slowly. The path reaches down through the input neurons and beams to the tiles that drove the decision. |
| 3. Chosen move | | The arrow of the predicted move | It turns blue and grows with its probability. Arrows of invalid moves are dimmed. |
| 4. Teacher's answer | The teacher, or the human, names the correct move | The arrow of the correct move | A green ring appears around it. |
| 5a. Hit | Prediction and teacher agree | Path and arrow | One short, stronger pulse. The arrow stays blue inside the green ring. |
| 5b. Miss | They differ | The chosen arrow, then the whole network | The arrow turns red. A red wave runs from top to bottom through all layers, stronger on lines that carried more signal. It shows the correction flowing back. |
| 6. Move | Training for this move is done | The board | Tiles take their new places. The new tile pops in. |

| ID | Requirement |
|---|---|
| FR-VIS-10 | The sequence above is binding, in this order. |
| FR-VIS-11 | **Rule for the decision path.** Start at the chosen output. For each neuron on the path, follow the incoming connection with the largest positive weight times activation. Also follow the second largest if it reaches at least 35 % of the largest. Repeat down to the input layer. |
| FR-VIS-12 | The path is computed in `core`, not in the view. Both backends deliver the same path. |
| FR-VIS-13 | **Fixed meanings.** Blue: the network's activity and prediction. Orange: the decision path. Green: the teacher. Red: the correction. Grey: inactive. These hold everywhere in the app, including the bars in *Last decision*. |
| FR-VIS-14 | Colour is never the only signal. Activity also shows as size, the path as thickness and pulse, the teacher as a ring, the correction as a wave. |
| FR-VIS-15 | In turbo mode there is no animation. The scene shows the finished state of the latest move: activations, path, chosen arrow, ring, and red arrow on a miss. |
| FR-VIS-16 | A setting *Reduce motion* removes pulse, wave and automatic rotation. The same states are shown as still colours. |
| FR-VIS-17 | Should: on a miss, the path that leads to the teacher's move is shown as well, in green and thinner. It shows what should have fired. |

#### Moving around

| ID | Requirement |
|---|---|
| FR-VIS-18 | Dragging rotates the scene. The mouse wheel zooms. A double click resets the view. |
| FR-VIS-19 | When a heuristic teaches and nobody touches the view, it rotates slowly. When a human plays, the view is fixed to the front (FR-HUM-02). |
| FR-VIS-20 | Should: pointing at a neuron shows its layer, its activation and its three strongest inputs. A click keeps its connections highlighted until the next click. |

### 4.10 Light and dark mode

| ID | Requirement |
|---|---|
| FR-THM-01 | Three choices: *System*, *Light*, *Dark*. *System* follows the operating system and is the default. |
| FR-THM-02 | Switching takes effect at once, without a restart. |
| FR-THM-03 | Everything follows the theme: widgets, charts, the 3D scene, tooltips, dialogs. |
| FR-THM-04 | The classic 2D board keeps its own tile colours in both themes. |
| FR-THM-05 | All colours come from one token file with a light and a dark value per token. No widget defines a colour of its own. |
| FR-THM-06 | Text has a contrast ratio of at least 4.5 : 1 against its background in both themes. |
| FR-THM-07 | The choice is remembered. |

### 4.11 Language

| ID | Requirement |
|---|---|
| FR-I18N-01 | The UI is available in German, English and French. |
| FR-I18N-02 | German is the default on first start, whatever the operating system's language is. |
| FR-I18N-03 | The language is chosen in the settings and switches at once, without a restart. |
| FR-I18N-04 | Every text the user sees goes through Qt's translation system. Source strings are English. |
| FR-I18N-05 | Numbers and dates follow the chosen language (for example `0,003` in German and French, `0.003` in English). |
| FR-I18N-06 | The service returns error codes, not sentences. The UI turns codes into translated text. |
| FR-I18N-07 | A missing translation falls back to English and fails the CI check (section 14). |
| FR-I18N-08 | The choice is remembered. |

### 4.12 Computation on the CPU

| ID | Requirement |
|---|---|
| FR-CPU-01 | All training and inference runs on the CPU. The app does not use a GPU, even when one is present. |
| FR-CPU-02 | Only the CPU build of PyTorch is installed and shipped, in the desktop package and in the Docker image. |
| FR-CPU-03 | Training uses at most "cores minus one" threads, so one core is always free for the UI. A setting can lower the number. PyTorch intra-op parallelism is additionally capped at 2 threads, because for these small networks more threads are slower and take CPU from the UI (see docs/performance.md). |
| FR-CPU-04 | The number of threads is stored with every run, because it affects the run's time. |

### 4.13 AI agents

Problem: you want to see how an AI such as Claude or Codex plays 2048, compare it with the heuristics and the network, and let it teach the network. An agent cannot use a window. It needs tools.

| ID | Requirement |
|---|---|
| FR-AGT-01 | An MCP server lets an agent read the rules, start games, see the board, preview and play moves, ask for a hint, and read records. The interface is in 9.9. |
| FR-AGT-02 | The server works with any MCP client. Claude Code, Claude Desktop and Codex are tested (section 16). |
| FR-AGT-03 | There are two ways to connect: over stdio, where the MCP client starts `nettrainer-mcp` itself, and over Streamable HTTP, served by the running app or the service (3.6). |
| FR-AGT-04 | Over HTTP the endpoint is off until the user switches on *Allow AI agents* in the settings. |
| FR-AGT-05 | **Teaching.** In live training the user can choose *AI agent* as the teacher. The next game an agent starts with `teach_network: true` becomes the session's game. Each of its moves is a training sample, like a human's move (3.5.4). |
| FR-AGT-06 | Only one game can teach at a time. A second request gets the error `TEACHING_BUSY`. |
| FR-AGT-07 | The user watches a teaching game like any other live game: network view, *Last decision*, best tile, records. If the agent sends a note with its move, *Last decision* shows it. |
| FR-AGT-08 | **Free games.** Without teaching, an agent plays on its own. Free games are not shown in the network view, but they count for the agent's records. Should: the *Teacher* panel lists running agent games, and the user can watch one on the 2D board. |
| FR-AGT-09 | Every agent game stores the agent's name and all of its moves with their notes. |
| FR-AGT-10 | **Hints.** An agent can ask the teacher for a suggestion. A game in which it did is marked *assisted*. Assisted games are kept apart in the records. The user can switch hints off. |
| FR-AGT-11 | **Previews.** An agent can see what each direction would do before it moves. This is not a hint: it applies the rules of 4.1, not a strategy. |
| FR-AGT-12 | The rules an agent gets (`get_rules` and the resource `nettrainer://rules`) are generated from the same source as 4.1. |
| FR-AGT-13 | Limits: at most 16 open games per server; a game without a move for 24 hours is abandoned; `make_moves` takes at most 50 moves per call. |
| FR-AGT-14 | The settings show ready-to-copy setup for Claude Code, Claude Desktop and Codex, with the current address and token filled in (9.9.9). |

## 5. Non-functional requirements

Reference machine for all timing targets: a current laptop with four or more CPU cores.

### 5.1 Speed of the core

| ID | Requirement |
|---|---|
| NFR-01 | Engine, single board: at least 500,000 moves per second on one core. Batch: at least 10 million moves per second. |
| NFR-02 | Teacher with look-ahead 3: at most 15 ms per decision. |

How these targets were set: a quick measurement of a table-based engine on the development machine gave 1.4 million single-board moves per second in pure Python, 70 million per second in NumPy batches, and 3 ms per teacher decision with a trivial evaluation. The targets leave room for slower machines and for the real evaluations. They need no native extension.

### 5.2 Responsiveness

Problem: "you must not feel any delay" cannot be tested. These numbers can.

| ID | Requirement |
|---|---|
| NFR-UI-01 | Every click, key press and drag shows a visible reaction within 100 ms. |
| NFR-UI-02 | In human play the board shows the move within 50 ms of the key press. Training never delays it (FR-HUM-06). |
| NFR-UI-03 | The network view renders at 60 frames per second while you rotate or zoom, and never below 30 while training runs. This holds for networks up to 4 × 64 neurons. |
| NFR-UI-04 | Nothing in the UI thread runs longer than 10 ms. All computation happens in the worker process or in the service (D-10). |
| NFR-UI-05 | Sliders and selections take effect while you move them. There is no "Apply" button. |
| NFR-UI-06 | Switching tabs takes at most 100 ms. Switching theme or language takes at most 300 ms. |
| NFR-UI-07 | The window is visible and usable within 2 seconds of starting the app. PyTorch loads in the background. Until it is ready, *Start* shows a loading state. |
| NFR-UI-08 | Anything that takes longer than 1 second shows its progress and can be cancelled. The window never freezes. |
| NFR-UI-09 | In service mode a control changes its look at the click and settles when the service confirms. If the confirmation takes more than 300 ms, that one control shows a waiting state. The rest of the UI stays usable. |
| NFR-UI-10 | All of the above also hold during turbo training and during a sweep. |

How this is tested: a timer in the UI thread fires every 5 ms. During 60 seconds of turbo training and during a sweep of 8 runs, no tick may arrive more than 50 ms late. A second test sends scripted key presses and measures the time until the board is repainted.

### 5.3 Other

| ID | Requirement |
|---|---|
| NFR-03 | Same configuration, same seed, same machine: identical metrics. |
| NFR-04 | Runs on Windows, macOS and Linux. |
| NFR-05 | Service and trainer write structured logs (JSON) with an adjustable level. |
| NFR-06 | Line coverage of `core` is at least 90 %. |
| NFR-07 | Chart colours remain distinguishable with colour-vision deficiency. |
| NFR-08 | The service accepts connections from `localhost` only, unless configured otherwise. |
| NFR-09 | All settings (theme, language, threads, run mode, last values, window geometry, collapsed panels, AI agents) survive a restart. |

### 5.4 MCP server

| ID | Requirement |
|---|---|
| NFR-MCP-01 | Over HTTP on the same computer, `make_move` answers within 50 ms in 95 % of calls. Teaching never delays the answer. |
| NFR-MCP-02 | `get_hint` with look-ahead 3 answers within 100 ms. |
| NFR-MCP-03 | The stdio server is ready within 1 second. It does not import PyTorch. |
| NFR-MCP-04 | Section 5.2 holds while an agent plays. |
| NFR-MCP-05 | The stdio server writes only MCP messages to standard output. Its logs go to standard error and to the log folder. |

## 6. Technology

| Area | Choice | Note |
|---|---|---|
| Language | Python 3.11 or newer | Type hints throughout |
| UI | PySide6 (Qt 6) | D-05 |
| Charts | pyqtgraph | Parallel coordinates as a custom widget |
| 3D | `pyqtgraph.opengl` | Prototype first; Qt 3D is the fallback |
| Learning | PyTorch 2.x, CPU build | D-08 |
| Service | FastAPI, Uvicorn | REST and WebSocket |
| UI networking | `QNetworkAccessManager`, `QWebSocket` | Both run in the Qt event loop |
| Local backend | `multiprocessing` | D-10 |
| AI agents | `mcp`, the official MCP Python SDK | Stdio and Streamable HTTP; the HTTP endpoint runs on Uvicorn |
| Architecture checks | import-linter | ARC-08 |
| Configuration | Pydantic | |
| Storage | SQLite through `sqlite3` | D-06 |
| Translations | Qt Linguist (`.ts`, `.qm`) | |
| Packaging | uv, `pyproject.toml`, lock file | |
| Quality | Ruff, mypy, pytest, pytest-qt, Hypothesis | |
| Docs | MkDocs Material, mkdocstrings | Section 15 |
| Delivery | Docker (service), PyInstaller (UI) | |

Exact minimum versions are fixed at project start and pinned in the lock file.

Should: if a later profile shows the engine or teacher as the bottleneck, add a compiled path (Numba or a native extension). It is not needed to meet section 5.

## 7. Project layout

```
net-trainer-2048/
├── pyproject.toml
├── uv.lock
├── README.md
├── CONTRIBUTING.md
├── CHANGELOG.md
├── mkdocs.yml
├── docs/
│   ├── index.md
│   ├── requirements.md        # this document
│   ├── architecture.md        # section 3 in full
│   ├── game-rules.md          # section 4.1
│   ├── mcp.md                 # setup and tool reference for agents
│   ├── adr/                   # one file per decision
│   └── how-to/
├── src/nettrainer/
│   ├── core/
│   │   ├── engine.py
│   │   ├── teacher.py
│   │   ├── model.py
│   │   ├── training.py
│   │   ├── games.py           # life of a game, players, records, best tile
│   │   ├── session.py         # one live session (4.4)
│   │   ├── experiments.py
│   │   ├── analysis.py
│   │   ├── storage.py
│   │   ├── messages.py        # commands and events (9.4)
│   │   └── config.py
│   ├── worker/
│   │   └── main.py            # entry point of the worker process
│   ├── service/
│   │   ├── app.py
│   │   ├── routes.py
│   │   └── stream.py
│   ├── mcpserver/
│   │   ├── server.py          # tools, resources, prompt (9.9)
│   │   ├── http.py            # Streamable HTTP: Origin and token checks
│   │   └── stdio.py           # entry point nettrainer-mcp
│   └── gui/
│       ├── main.py
│       ├── backend.py         # TrainerBackend, LocalBackend, ServiceBackend
│       ├── theme.py           # tokens, light and dark
│       ├── i18n/              # de.ts, en.ts, fr.ts
│       ├── help/              # user guide: en (source), de, fr
│       ├── views/             # live, play, experiments, analysis, settings
│       └── widgets/           # board2d, net3d, curve, parallel, records, tour
├── tests/
│   ├── core/  service/  mcpserver/  gui/
├── docker/
│   ├── Dockerfile
│   └── compose.yaml
└── .github/workflows/
    ├── ci.yaml
    └── release.yaml
```

## 8. Data model

### 8.1 Configuration

```python
class NetConfig(BaseModel):
    hidden: list[int] = [32, 16]           # 1 to 4 layers, 2 to 128 neurons each

class TeacherConfig(BaseModel):
    kind: Literal["corner", "score", "space", "playouts", "human", "agent"] = "corner"
    depth: int = 3                          # 1 to 10

class GameConfig(BaseModel):
    win_target: Literal[2048, 4096, 8192, 16384, 32768] = 32768

class TrainConfig(BaseModel):
    optimizer: Literal["sgd", "momentum", "adam", "adamw"] = "adam"
    lr: float = 0.003
    batch_size: int = 32
    steps_per_move: int = 4                 # live training only
    buffer_size: int = 3000                 # live training only
    epochs: int = 15                        # experiments only
    seed: int = 42
    threads: int | None = None              # None means cores minus one

class McpConfig(BaseModel):
    allowed: bool = False                   # HTTP endpoint on or off (FR-AGT-04)
    port: int = 8765
    token: str                              # generated on first start
    hints: bool = True                      # FR-AGT-10
    max_open_games: int = 16

class SearchSpace(BaseModel):               # one list of values per setting
    optimizer: list[str]
    lr: list[float]
    batch_size: list[int]
    hidden: list[list[int]]
    epochs: list[int]
    teacher: list[str]
    depth: list[int]
    samples: int = 3000
    seed: int = 42
    win_target: int = 32768
```

### 8.2 Database

```sql
CREATE TABLE sweeps (
  id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
  space_json TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE runs (
  id TEXT PRIMARY KEY, sweep_id TEXT NOT NULL REFERENCES sweeps(id),
  config_json TEXT NOT NULL, threads INTEGER NOT NULL, status TEXT NOT NULL,
  val_acc REAL, val_loss REAL, score_mean REAL, best_tile INTEGER,
  wins INTEGER, seconds REAL, model_path TEXT
);
CREATE TABLE epochs (
  run_id TEXT NOT NULL REFERENCES runs(id), epoch INTEGER NOT NULL,
  train_loss REAL, val_loss REAL, val_acc REAL,
  PRIMARY KEY (run_id, epoch)
);
CREATE TABLE games (
  id TEXT PRIMARY KEY,
  session_id TEXT, run_id TEXT REFERENCES runs(id),
  started_at TEXT NOT NULL, ended_at TEXT,
  player TEXT NOT NULL,            -- teacher | network | human | agent
  agent_name TEXT,                 -- agents only
  teacher TEXT,                    -- heuristic that labelled the moves, if any
  seed INTEGER NOT NULL, win_target INTEGER NOT NULL,
  status TEXT NOT NULL,            -- playing | won | lost | abandoned
  score INTEGER NOT NULL, best_tile INTEGER NOT NULL, moves INTEGER NOT NULL,
  assisted INTEGER NOT NULL DEFAULT 0,
  invalid_attempts INTEGER NOT NULL DEFAULT 0,
  best_agreement REAL
);
CREATE TABLE game_moves (
  game_id TEXT NOT NULL REFERENCES games(id),
  n INTEGER NOT NULL,              -- 1, 2, 3, ...
  direction INTEGER NOT NULL,      -- 0 up, 1 down, 2 left, 3 right (4.1.1)
  gain INTEGER NOT NULL,
  spawn_cell INTEGER, spawn_value INTEGER,   -- NULL when the move won
  note TEXT,                       -- agents only, at most 280 characters
  PRIMARY KEY (game_id, n)
);
```

All-time records are a query on `games`, for example the highest score or the best tile for one player and one win target. The tile ladder (FR-REC-12) counts the games whose `best_tile` reaches each value. There is no separate records table that could go out of sync.

Moves are always stored for human and agent games. For heuristic and network games they are off by default, because a turbo session plays thousands of moves a minute. Boards are not stored: seed and moves reproduce them (FR-ENG-13). The stored new tiles let a replay check itself.

Files: models in `models/<run_id>.pt`, data sets in `data/<teacher>-<depth>-<samples>-<seed>-<win_target>.npz`.

## 9. Interfaces

Three interfaces connect the parts of section 3:

- REST and WebSocket between the UI and the service (9.1 to 9.6, 9.8).
- The backend contract that the UI uses in both run modes (9.7). In local mode it runs over a pipe.
- The MCP server for AI agents (9.9).

Sections 9.1 to 9.6 describe service mode.

### 9.1 The problem

REST is question and answer. The UI asks, the service replies, the connection closes. That is right for commands such as "create a session" or "pause".

It is wrong for live training. The service plays several moves per second. The UI cannot know when the next one is ready. It would have to ask again and again.

A WebSocket is a connection that stays open. Either side can send a message at any time. So the service can say "here is the next move" the moment it exists.

### 9.2 The rule

- **Commands go from the UI to the service over REST.** They are rare and each needs a clear answer: accepted or rejected.
- **Events go from the service to the UI over the WebSocket.** They are frequent and need no answer.

### 9.3 One session, step by step

```mermaid
sequenceDiagram
  participant UI as Qt UI
  participant S as Service
  UI->>S: POST /sessions (network, teacher, training)
  S-->>UI: 201, session id
  UI->>S: open WebSocket /sessions/{id}/stream
  S-->>UI: snapshot (full current state)
  UI->>S: POST /sessions/{id}/run
  S-->>UI: 202 accepted
  loop every move
    S-->>UI: move (board, probabilities, path, stats)
  end
  UI->>S: PATCH /sessions/{id} (batch size 64)
  S-->>UI: 200
  S-->>UI: record (new best score)
  S-->>UI: game_over (won or lost)
  UI->>S: POST /sessions/{id}/pause
  S-->>UI: 200
```

When a human plays, the move is a command: `POST /sessions/{id}/step` with the direction. The result arrives as a `move` event like any other.

### 9.4 Messages

Every message is JSON with a `type` field.

| Type | Sent when | Content |
|---|---|---|
| `ready` | The worker has started | Version, threads, records |
| `snapshot` | A client connects | Full state: configuration, board, stats, records |
| `move` | A move was played | See example below |
| `game_over` | A game ends | Result (won or lost), score, largest tile, moves |
| `record` | A record is beaten | Which record (score, best tile, longest game, agreement), old and new value |
| `sweep_progress` | A run advances | Run number, epoch, current metrics, best tile so far |
| `run_done` | A run finishes | Final metrics, best tile, rank so far |
| `sweep_done` | The sweep ends or is cancelled | Number of runs, best run, best tile |
| `mcp_status` | The MCP endpoint or its agents change | On or off, address, connected agents, open games |
| `error` | Something fails | Error code and parameters, no sentence (FR-I18N-06) |

```json
{
  "type": "move",
  "seq": 1832,
  "player": "teacher",
  "note": null,
  "board": [2, 4, 8, 16, 0, 0, 2, 4, 0, 0, 0, 2, 0, 0, 0, 0],
  "valid": [true, true, false, true],
  "probs": [0.61, 0.07, 0.02, 0.30],
  "net_move": 0,
  "teacher_move": 3,
  "agree": false,
  "activations": [[0.09, 0.18], [0.0, 0.42], [0.31, 0.0]],
  "path": {"nodes": [[3, 7], [5, 12], [2]], "edges": [[0, 3, 5], [1, 5, 2]]},
  "loss": 1.08,
  "stats": {
    "score": 9412, "moves": 311, "agreement": 0.58, "games": 4, "queue": 0,
    "best_tile": {"game": 512, "session": 1024, "all_time": 2048}
  }
}
```

### 9.5 Rules for the stream

| ID | Requirement |
|---|---|
| FR-WS-01 | There is one WebSocket per live session and one per sweep. |
| FR-WS-02 | The first message after connecting is a `snapshot`. The UI can draw everything from it. |
| FR-WS-03 | `move` messages are limited to 30 per second. In turbo mode the service sends the newest move and skips those in between. |
| FR-WS-04 | `game_over`, `record`, `run_done`, `sweep_done`, `mcp_status` and `error` are never skipped. |
| FR-WS-05 | Every message carries a rising sequence number. |
| FR-WS-06 | If the connection drops, the UI shows that, tries again with growing pauses, and resynchronises from the new `snapshot`. Training in the service continues meanwhile. |
| FR-WS-07 | The UI never blocks while waiting for a message. Messages arrive as Qt signals. |

### 9.6 On each side

**Service.** Training runs in a background thread. After each move it hands the state to the event loop, which sends it to the connected client. The training thread never waits for the network.

**UI.** `ServiceBackend` owns a `QWebSocket`. Each incoming text message is parsed and emitted as a Qt signal, for example `move_played(MoveState)`. Views connect to these signals.

### 9.7 Local mode has no WebSocket

In local mode there is no network at all. The worker process sends the same messages through a pipe, with the same rate limit. A small reader in the UI turns each message into the same Qt signal.

```python
class TrainerBackend(QObject):
    snapshot = Signal(object)
    move_played = Signal(object)
    game_over = Signal(object)
    record_set = Signal(object)
    sweep_progress = Signal(object)
    run_done = Signal(object)
    sweep_done = Signal(object)
    mcp_status = Signal(object)
    failed = Signal(object)

    def configure(self, settings: AppSettings) -> None: ...

    def create_session(self, config: SessionConfig) -> None: ...
    def update_session(self, changes: dict) -> None: ...
    def run(self) -> None: ...
    def pause(self) -> None: ...
    def step(self, move: int | None = None) -> None: ...
    def start_sweep(self, space: SearchSpace) -> None: ...
    def cancel_sweep(self) -> None: ...
    def set_agents_allowed(self, allowed: bool) -> None: ...
```

`LocalBackend` and `ServiceBackend` both implement this. A view cannot tell which one it has. That is why the WebSocket appears nowhere in the views.

### 9.8 REST endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness, version |
| POST | `/sessions` | Create a live session |
| PATCH | `/sessions/{id}` | Change settings while it runs |
| POST | `/sessions/{id}/step` | Play one move, optionally the human's |
| POST | `/sessions/{id}/run`, `/pause` | Start and stop continuous play |
| WS | `/sessions/{id}/stream` | Events of the session |
| GET | `/records` | Best results, by player and win target, with best tile and tile ladder |
| GET | `/games` | Stored games, filterable by player, agent and status |
| DELETE | `/records` | Reset all-time records |
| POST | `/sweeps` | Submit a search space and start |
| GET | `/sweeps/{id}` | Stored results of a sweep |
| DELETE | `/sweeps/{id}` | Cancel |
| WS | `/sweeps/{id}/stream` | Events of the sweep |
| GET | `/runs/{id}/model` | Download a model |
| POST | `/mcp` | MCP endpoint, Streamable HTTP (9.9) |

### 9.9 MCP server for AI agents

The server offers ten tools, three resources and one prompt. With them an agent plays a whole game without help from the user.

#### 9.9.1 Protocol and transports

| ID | Requirement |
|---|---|
| MCP-01 | The server implements MCP revision 2026-07-28, the current revision when this was written. It also serves clients that still use revisions 2025-11-25 or 2025-06-18 with their `initialize` handshake. The official Python SDK handles the negotiation. |
| MCP-02 | **Stdio.** The command `nettrainer-mcp` starts the server on standard input and output (NFR-MCP-05). |
| MCP-03 | **Streamable HTTP.** One endpoint that accepts POST: `http://127.0.0.1:8765/mcp` in the app, `http://127.0.0.1:8000/mcp` in the service. |
| MCP-04 | The HTTP endpoint is reachable from `127.0.0.1` only. In the container it listens inside the container, and Compose publishes the port on `127.0.0.1` only. |
| MCP-05 | The HTTP endpoint checks the `Origin` header of every request and answers 403 to any origin that is not local. This blocks web pages that try to reach the endpoint through DNS rebinding. |
| MCP-06 | The HTTP endpoint requires a bearer token. The app generates it on first start; the user can show, copy and regenerate it. A request without the right token gets 401. Stdio needs no token, because only the user's own client can start it. |
| MCP-07 | Games are held by game id, never by connection (D-12). |
| MCP-08 | `tools/list` always returns the tools in the order of 9.9.2, so clients can cache it. |
| MCP-09 | Every tool declares an input schema and an output schema. It returns its result twice: as structured content that matches the output schema, and as short text for clients that only read text. |
| MCP-10 | Tools that change nothing carry the annotation `readOnlyHint: true`. No tool is destructive. `end_game` is idempotent. |
| MCP-11 | Mistakes the agent can fix (unknown game, invalid move, bad argument) come back as tool results with `isError: true`, an error code (9.9.5) and one sentence saying what to do next. Protocol errors are only for malformed requests. |
| MCP-12 | The agent's name is the client name its MCP client sends. The `agent_label` argument of `start_game` overrides it, for example to record the model: "Claude Opus 5.5". |

#### 9.9.2 Tools

| # | Tool | Arguments | What it does | Read-only |
|---|---|---|---|---|
| 1 | `get_rules` | – | Returns the rules of 4.1 with the coordinate system and the examples | Yes |
| 2 | `start_game` | `win_target?` (2048 to 32768, default from the settings), `seed?`, `teach_network?` (default false), `agent_label?` | Starts a game. Returns its id and its state. | No |
| 3 | `get_state` | `game_id` | Returns the state of a game (9.9.3) | Yes |
| 4 | `preview_moves` | `game_id` | For each direction: whether it is valid, the board after the move but before the new tile, the gain, the empty cells | Yes |
| 5 | `make_move` | `game_id`, `direction` (`up`, `down`, `left`, `right`), `note?` (at most 280 characters) | Plays one move (9.9.4) | No |
| 6 | `make_moves` | `game_id`, `directions` (1 to 50), `note?` | Plays the moves in order. Stops at the first invalid move or when the game ends. | No |
| 7 | `get_hint` | `game_id`, `heuristic?`, `look_ahead?` (1 to 10) | Asks the teacher for the best move and the value of each move. Marks the game *assisted*. | No |
| 8 | `end_game` | `game_id` | Abandons a game that is still playing | No |
| 9 | `list_games` | `status?`, `agent?`, `limit?` (default 20) | Lists games, newest first | Yes |
| 10 | `get_records` | `player?`, `win_target?` | Best score, best tile, longest game and tile ladder, per player and per agent | Yes |

#### 9.9.3 The state of a game

Every tool that touches a game returns its state:

```json
{
  "game_id": "g_k3v9q2mx7d4a",
  "status": "playing",
  "win_target": 32768,
  "board": [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2]],
  "board_text": "   2    .    .    .\n   .    .    .    .\n   .    .    .    .\n   .    .    .    2",
  "score": 0,
  "moves": 0,
  "best_tile": 2,
  "empty_cells": 14,
  "valid_moves": ["up", "down", "left", "right"],
  "assisted": false,
  "teaching": false
}
```

- `board[r][c]` is row `r`, column `c`, as in 4.1.1. The first inner list is the top row.
- `board_text` is the same board for reading: one row per line, `.` for empty.
- `valid_moves` lists the directions that change the board. It is empty when the game is over.
- `game_id` is random and hard to guess (at least 60 bits).

#### 9.9.4 The result of a move

```json
{
  "moved": true,
  "direction": "left",
  "gain": 4,
  "spawned": {"row": 2, "col": 3, "value": 2},
  "state": {"...": "as in 9.9.3"},
  "network": {
    "predicted": "up",
    "probabilities": {"up": 0.48, "down": 0.05, "left": 0.41, "right": 0.06},
    "agreed": false
  }
}
```

- `spawned` is `null` when the move won the game.
- `network` appears only in a teaching game. It is the network's guess for the board before the move.
- `make_moves` returns one short entry per played move (direction, gain, new tile) and the final state.

#### 9.9.5 Error codes

| Code | When | The message tells the agent |
|---|---|---|
| `UNKNOWN_GAME` | No game has this id | To call `list_games` or `start_game` |
| `GAME_OVER` | The game has ended | How it ended, and to start a new game |
| `INVALID_MOVE` | The direction does not change the board | The valid moves |
| `BAD_ARGUMENT` | An argument is out of range | The allowed range |
| `TOO_MANY_GAMES` | 16 games are open | Which games are open, and that `end_game` closes one |
| `TEACHING_OFF` | `teach_network` is true, but the user has not chosen *AI agent* as teacher, or the server runs over stdio | That a free game is possible |
| `TEACHING_BUSY` | Another game is teaching | Which agent is teaching |
| `HINTS_OFF` | The user switched hints off | That `preview_moves` is still allowed |

An invalid move raises the game's `invalid_attempts` count and changes nothing else.

#### 9.9.6 Resources and prompt

| URI | Content |
|---|---|
| `nettrainer://rules` | The rules, as `get_rules` returns them |
| `nettrainer://games/{game_id}` | The state of one game (9.9.3) |
| `nettrainer://records` | The records, as `get_records` returns them |

The prompt `play_2048` takes `win_target` (default 2048) and `teach` (default false). It tells the agent to read the rules, start a game, look at `preview_moves` before each decision, add a short note to each move, and play to the end. It suggests 2048 because a game to 32768 takes about 15,000 moves (4.1.6).

#### 9.9.7 A game, step by step

```mermaid
sequenceDiagram
  participant A as Agent
  participant M as MCP server
  A->>M: get_rules
  M-->>A: rules, coordinates, examples
  A->>M: start_game(win_target 2048)
  M-->>A: game_id and state
  loop while the status is playing
    A->>M: preview_moves(game_id)
    M-->>A: what each direction would do
    A->>M: make_move(game_id, left, "keep the 64 in the corner")
    M-->>A: gain, new tile, state
  end
  A->>M: get_records(player agent)
  M-->>A: best score, best tile, tile ladder
```

#### 9.9.8 What an agent sees in a session

The server gives every client these instructions, in the field the protocol provides for them, so the agent knows how to start:

> This server plays 2048. Call `get_rules` once, then `start_game`. Pass the returned `game_id` to every other tool. Use `preview_moves` to see what each direction does before you move. Directions are `up`, `down`, `left`, `right`; row 0 is the top row.

#### 9.9.9 Connecting a client

The settings show these snippets with the real address and token (FR-AGT-14). Client configuration formats change, so the snippets are checked against each client's documentation before every release.

Claude Code, over stdio:

```bash
claude mcp add nettrainer -- nettrainer-mcp
```

Claude Code, over HTTP against the running app:

```bash
claude mcp add --transport http nettrainer http://127.0.0.1:8765/mcp \
  --header "Authorization: Bearer $NETTRAINER_MCP_TOKEN"
```

Claude Desktop, in `claude_desktop_config.json`:

```json
{ "mcpServers": { "nettrainer": { "command": "nettrainer-mcp" } } }
```

Codex, in `~/.codex/config.toml` (the Codex CLI, the IDE extension and the desktop app share this file):

```toml
# over stdio
[mcp_servers.nettrainer]
command = "nettrainer-mcp"

# or over HTTP, against the running app
[mcp_servers.nettrainer-app]
url = "http://127.0.0.1:8765/mcp"
bearer_token_env_var = "NETTRAINER_MCP_TOKEN"
```

## 10. User interface

### 10.1 Two tabs

Problem: watching one network learn and comparing many networks are two different jobs. On one screen each would get in the other's way.

| ID | Requirement |
|---|---|
| FR-UI-01 | The main window has exactly two tabs: *Live training* and *Experiments*. |
| FR-UI-02 | *Live training* is for one network: you watch it learn, move by move. *Experiments* is for many networks: you train them over ranges of settings and compare the results. |
| FR-UI-03 | A tab shows a small activity mark on its label while something runs in it. |
| FR-UI-04 | Switching tabs never stops a sweep. Live training pauses while a sweep runs, because both share the CPU. The *Live training* tab says so and offers to continue afterwards. |
| FR-UI-05 | There is one bridge between the tabs: *View live* on a finished run loads that network into *Live training* and switches to it. |
| FR-UI-06 | Settings and help are not tabs. They open from a gear icon and a question-mark icon at the top right. |
| FR-UI-07 | A status bar shows the run mode (local or service), the connection state, the number of CPU threads in use, and the state of AI agents (FR-UI-20). |

### 10.2 The *Live training* tab

```
┌───────────────────────────────────────────────────────────────────────────┐
│ [ Live training ]  [ Experiments ]                                ⚙   ?  │
├───────────────────────────────────────────┬───────────────────────────────┤
│                                           │ Last decision                 │
│  Output           ↑                       │ Miss. The network wanted      │
│  4 moves        ←   →                     │ left, the teacher picks up.   │
│                   ↓                       │  ↑  ███░░░░░░░  30 %  ◯       │
│                                           │  ↓  █░░░░░░░░░   7 %          │
│  Layer 2       ● ● ● ●                    │  ←  ██████░░░░  61 %          │
│  16            ● ● ● ●                    │  →  ░░░░░░░░░░   2 %          │
│                                           ├───────────────────────────────┤
│  Layer 1     ● ● ● ● ● ● ● ●              │ Best so far      now    best  │
│  32          ● ● ● ● ● ● ● ●              │ Score          9,412  23,432  │
│                                           │ Best tile        512   2,048  │
│  Input         ● ● ● ●                    ├───────────────────────────────┤
│  16 cells      ● ● ● ●                    │ ▸ Teacher                     │
│                                           │ ▸ Progress                    │
│  Board         ▇ ▅ ▃ ▂                    │ ▸ Training                    │
│                ▂ ▂ ▁ ▁                    │ ▸ Steps of a move             │
│                                           │ ▸ Network layout              │
│  ■ path  ■ network  ◯ teacher  ■ fix      │                               │
├───────────────────────────────────────────┤                               │
│ [ ▶ Start ]  [ Step ]   Speed ───●────    │                               │
│ Best tile  ▣ 512 game · 1,024 session     │                               │
│            ▣ 2,048 all time               │                               │
└───────────────────────────────────────────┴───────────────────────────────┘
```

| Area | What it shows | What you do there |
|---|---|---|
| Network view | The scene from 4.9 | Rotate, zoom |
| Control bar | Under the view. The best tile of the game, the session and all time (FR-REC-10). | *Start* / *Pause*, *Step*, speed. In human play: four arrow buttons and the switch between 3D and 2D board. |
| Last decision | One sentence in plain words. Four bars with the probability of each move. The teacher's move is outlined. | Read |
| Best so far | The records from 4.6, next to the current values | Reset |
| Teacher | Who teaches: a heuristic, you, or an AI agent | Choose the heuristic, the look-ahead, and whose move is played |
| Progress | Agreement, loss, moves, score, games, learning curve with marks for new best tiles, tile ladder | Read |
| Training | Optimizer, batch size, steps per move, buffer, learning rate. One sentence sums up the effect, for example "128 samples per move". | Change while it runs |
| Steps of a move | The five steps from 4.4 with the current values | Read |
| Network layout | Layers and neurons per layer | Add or remove layers, then *Rebuild network* |

| ID | Requirement |
|---|---|
| FR-UI-08 | The network view and the control bar are always visible. The right column scrolls. Its panels can be collapsed. |
| FR-UI-09 | The layout works from 1280 × 720 pixels upward. Below 1100 pixels wide, the right column moves under the view. |

### 10.3 The *Experiments* tab

```
┌───────────────────────────────────────────────────────────────────────────┐
│ [ Live training ]  [ Experiments ● ]                               ⚙   ?  │
├────────────────────────────────┬──────────────────────────────────────────┤
│ Search space                   │ Results           run 7 of 16  ▓▓▓▓░░░░  │
│                                │ Best: run 5, 60 % · best tile 1,024      │
│ Optimizer    [SGD] [Adam] AdamW│                                          │
│ Learn. rate  [0.001] [0.01] 0.1│ ( Agreement )  ( Loss )  ( Score )       │
│              [ own value  + ]  │                                          │
│ Batch size   [32]   [ + ]      │ Effect of each setting                   │
│ Layers       [32,16]   [ + ]   │   Adam   ████████  60 %  (56–62)         │
│ Epochs       [15]   [ + ]      │   SGD    ███████   56 %  (47–63)         │
│ Heuristic    [Hold the corner] │                                          │
│ Look-ahead   [3]   [ + ]       │ All runs: parallel coordinates           │
│                                │                                          │
│ Data 3000 · Seed 42            │ Run table (click a column to sort)       │
│ 2 × 2 = 4 runs                 ├──────────────────────────────────────────┤
│                                │ Run 5: settings, results, learning       │
│ [ ▶ Start experiments ]        │ curve, contribution of each setting      │
│                                │ [ View live ]                            │
└────────────────────────────────┴──────────────────────────────────────────┘
```

| ID | Requirement |
|---|---|
| FR-UI-10 | Left: the search space. For each setting the available values are buttons you switch on and off. Selected values look clearly different from unselected ones. |
| FR-UI-11 | The number of runs is shown as a calculation, for example "2 × 3 = 6 runs", and updates with every click. |
| FR-UI-12 | The search space stays visible while the results scroll. |
| FR-UI-13 | Right, from top to bottom: progress and best run so far, the metric switch, the effect of each setting, parallel coordinates, the run table. |
| FR-UI-14 | The details of a run appear only after you select it, in the table or by clicking its line. |
| FR-UI-15 | Before the first sweep, the results area explains what will appear there and what to do. |
| FR-UI-16 | The results header and the run table show the best tile (FR-REC-13). |

### 10.4 Usability

Problem: "intuitive" cannot be tested. These can.

| ID | Requirement |
|---|---|
| FR-UX-01 | The app works without configuration. After the first start, one click on *Start* begins a training with sensible defaults. |
| FR-UX-02 | Each tab has one primary action that stands out: *Start* in *Live training*, *Start experiments* in *Experiments*. |
| FR-UX-03 | Every control has a label in plain words and a tooltip. The tooltip says what the control is and what happens when you change it. |
| FR-UX-04 | A technical term is explained where it is used. Example: "Batch size: how many samples the network learns from in one step". |
| FR-UX-05 | The same thing has the same name and the same colour everywhere (section 2, FR-VIS-13). |
| FR-UX-06 | The app asks for confirmation only before something is lost: rebuilding the network, resetting records, cancelling a sweep. Nowhere else. |
| FR-UX-07 | An error message says what happened and what you can do about it. It never shows a stack trace. Details go to the log. |
| FR-UX-08 | A control that cannot be used right now is disabled, and its tooltip says why. |
| FR-UX-09 | An empty area says what will appear in it and how to get there. |
| FR-UX-10 | Every function can be reached with the keyboard. Shortcuts are shown in tooltips. |
| FR-UX-11 | The app remembers where you were: tab, panels, settings, last search space. |
| FR-UX-12 | **Acceptance test.** Three people who have never seen the app each get three tasks, without the guide: start a live training; play a game yourself; run a sweep with two optimizers and open the best run. Each task must succeed within two minutes for all three people. |

### 10.5 Built-in help

| ID | Requirement |
|---|---|
| FR-HELP-01 | At the first start a short tour points at five things: the two tabs, the network view, the legend, *Start*, and the *Teacher* panel. It can be skipped and replayed from the help. |
| FR-HELP-02 | The question-mark icon opens the user guide inside the app. Its content is section 11 of this document. |
| FR-HELP-03 | Every panel has its own small question mark. It opens the guide at the part about that panel. |
| FR-HELP-04 | The guide appears in the chosen language. It has one English source. German and French are translations of it. |
| FR-HELP-05 | The English guide is also published with the documentation (section 15). |

### 10.6 Technical rules

- Computation never runs in the UI's process (D-10).
- Messages from the backend reach the UI thread as Qt signals. Only the UI thread touches a widget.
- Arrow keys play a move only in human play, and only when no input field has the focus.

### 10.7 AI agents in the window

| ID | Requirement |
|---|---|
| FR-UI-17 | The settings have a section *AI agents*: the switch *Allow AI agents*, the address, the token (hidden, with *Show*, *Copy* and *Regenerate*), the switch *Allow hints*, the setup for each client with *Copy*, and a list of connected agents with their open games. |
| FR-UI-18 | In the *Teacher* panel, *AI agent* is a choice next to the heuristics and *I play*. If no agent is connected, the panel says how to connect one and offers *Set up AI agents*. |
| FR-UI-19 | While an agent teaches, *Last decision* names the agent and shows its note, for example: "Claude played left: keep the 64 in the corner." |
| FR-UI-20 | The status bar shows *AI agents: off*, *AI agents: ready* or *AI agents: 1 playing*. |

## 11. Using the app

This section is the user guide. The app shows the same text in its help (FR-HELP-02).

### 11.1 The first minute

You open the app and see the *Live training* tab. On the left is a tower: a 2048 board at the bottom, a neural network above it, four arrows on top. On the right are panels with numbers.

Press **Start**. A teacher begins to play 2048. Before each move the network guesses what the teacher will do. After each move it is corrected. You are watching it learn.

### 11.2 Reading the network view

Follow one move from bottom to top:

1. **Blue rises through the network.** Each neuron lights up as far as it is active. Bigger and bluer means more active. Grey means silent.
2. **An orange path appears.** These are the neurons that pushed hardest for the move the network chose. Follow the path down to the board to see which tiles the decision came from.
3. **One arrow turns blue.** That is the network's move. The larger the arrow, the surer the network.
4. **A green ring marks the teacher's move.**
5. **Blue arrow inside the green ring:** the network was right.
   **Red arrow and a red wave running down:** the network was wrong. The wave is the correction. The weights change a little.
6. **The board moves.** Then the next move starts.

The legend under the view repeats the colours. *Last decision* on the right says the same thing in a sentence.

Drag to rotate the view. Use the mouse wheel to zoom. Double-click to reset it.

### 11.3 Following the progress

Open **Progress**. *Agreement* tells you how often the network picked the teacher's move in the last 100 moves. Guessing gives about 25 %. The curve should rise within a few hundred moves.

**Best so far** shows the best score, the best tile and the longest game, for this session and for all time. When the running game beats a record, the panel marks it at once.

The **best tile** also sits under the view, next to *Start*: the largest tile of the running game, of this session, and of all time. When a game beats the session's best, the tile lights up and the learning curve gets a mark at that move. **Progress** shows how many games reached 256, 512, 1024 and so on.

Use the **speed** slider to slow down and study a single move, or push it to the right to train fast. **Step** plays exactly one move.

### 11.4 Changing the teacher

Open **Teacher**.

- **Heuristic** chooses how the teacher thinks. *Hold the corner* plays best. *Collect points* is greedy. *Make room* keeps the board empty. *Random playouts* tries random games.
- **Look-ahead** sets how many moves the teacher plans. More moves give a better teacher and a slower one.
- **Whose move is played** decides who steers the game. With *Teacher* the games last long. With *Network* you see the network's own mistakes, and the games end sooner.
- **AI agent** lets an AI such as Claude or Codex teach. See 11.10.

### 11.5 Playing yourself

In **Teacher**, choose *I play*. Now you are the teacher.

Play with the arrow keys, with W/A/S/D, or with the four buttons under the view. The view stops rotating, so left is left. The network guesses before each of your moves and learns from each one.

If you prefer a normal board, switch the view from *3D with network* to *2D board*. The network keeps learning in the background.

### 11.6 Changing the training

Open **Training**. You can change everything while the training runs.

- **Batch size:** how many samples the network learns from in one step.
- **Steps per move:** how many such steps follow each move.
- **Buffer:** how many past moves the samples are drawn from.
- **Learning rate:** how far the weights move in one step.
- **Optimizer:** the rule that moves them.

The line under the controls tells you what your choice adds up to. **Steps of a move** shows the whole sequence with your values.

### 11.7 Changing the network

Open **Network layout**. Add or remove layers, set the neurons per layer, then press **Rebuild network**. The tower changes shape.

A rebuilt network starts from zero. The app asks before it discards what was learned.

### 11.8 Running experiments

Go to the **Experiments** tab. Here you do not set up one training. You say which values you want to compare.

1. For each setting, click the values to include. Click **Adam** and **SGD** to compare two optimizers. Click three learning rates to compare three.
2. Need a value that is not there? Type it into the field and press **+**.
3. Read the line above the button: "2 × 3 = 6 runs". Every combination becomes one run.
4. Press **Start experiments**.

All runs start from the same weights and see the same data. So a difference in the result comes from the settings, not from luck.

### 11.9 Reading the results

- **Effect of each setting.** One bar per value: the average result of all runs with that value. The numbers in brackets are the worst and the best of those runs. A long bar with a narrow range is a safe choice.
- **Parallel coordinates.** One line per run, from its settings on the left to its results on the right. Dark lines are good runs. Look where the dark lines bundle: those values work.
- **Run table.** Click a column to sort. Click a row to open the run.
- **Run details.** The run's settings, its learning curve, and *Why this result?*: how much each setting pushed this run above or below the average.

Switch between **Agreement**, **Loss** and **Score** to judge by a different measure.

Press **View live** to load a run's network into *Live training* and watch it play.

### 11.10 Letting an AI play

An AI agent such as Claude or Codex can play through the app's MCP server.

1. Open the settings with the gear icon, go to **AI agents**, and switch on **Allow AI agents**.
2. Copy the setup for your client, for example Claude Code, and run it in a terminal.
3. Ask the agent: "Play a game of 2048 with the nettrainer tools."

To let the agent teach the network, first choose **AI agent** in **Teacher**. Then ask: "Start a game with teach_network and play it to the end." You see each of its moves in the network view. Its notes appear in **Last decision**.

The agent's results appear in **Best so far** under its own name. Games in which it asked for hints are marked *assisted*.

The app does not have to be open. Over stdio, the agent starts the server itself: `claude mcp add nettrainer -- nettrainer-mcp`. Those games appear in the records the next time you open the app.

A game to 32768 takes an agent about 15,000 moves. Start with 2048.

### 11.11 Settings

The gear icon opens the settings: language (German, English, French), theme (system, light, dark), reduce motion, win target, CPU threads, run mode, data folder, and AI agents. Changes apply at once.

### 11.12 Shortcuts

| Key | Action |
|---|---|
| Space | Start or pause |
| N | Play one step |
| Arrow keys, W/A/S/D | Play a move (when you are the teacher) |
| Ctrl+1, Ctrl+2 | Switch to *Live training*, *Experiments* |
| Ctrl+, | Open the settings |
| F1 | Open the guide |
| Double click on the view | Reset the camera |

## 12. Analysis: methods

**Main effects.** On a full grid, the mean per value is the exact main effect. Because all runs share one seed (FR-EXP-04), the random start is not a hidden cause.

**Shapley contributions.** For a run x and a subset S of settings, v(S) is the mean over all runs that agree with x on S. A setting's contribution is the weighted mean of what it adds across all subsets. The contributions sum exactly to "this result minus the mean of all runs".

**How the two relate.** Averaged over all runs with one value, the Shapley contribution equals the main effect minus the overall mean. So Shapley adds nothing to the aggregate view. What it adds is the breakdown of a single run. Neither shows interactions directly. The heat map does (FR-ANA-06).

**Incomplete search spaces.** If a later version samples the space at random instead of a full grid, a surrogate model (random forest) is fitted to the runs and explained with the `shap` library. The surrogate's fit quality is shown next to the result.

## 13. Docker

| ID | Requirement |
|---|---|
| DOC-01 | One image `nettrainer-service` with service and trainer, built in two stages. |
| DOC-02 | Slim Python base image with the CPU build of PyTorch (FR-CPU-02). |
| DOC-03 | The process does not run as root. |
| DOC-04 | Data lives in a volume mounted at `/data`: the SQLite file, models, data sets. |
| DOC-05 | A `HEALTHCHECK` calls `/health`. |
| DOC-06 | `compose.yaml` starts the service on `127.0.0.1:8000` with the volume. Settings come from environment variables. |
| DOC-07 | The image contains neither Qt nor test tools. |
| DOC-08 | Versions are pinned: lock file, base images by digest. |
| DOC-09 | The service also serves the MCP endpoint at `/mcp` on the same port (9.9). It reads the token from `NETTRAINER_MCP_TOKEN` and does not open the endpoint without one. |

Sketch:

```dockerfile
# Pin both images by digest in the real file.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra service
COPY src ./src

FROM python:3.12-slim
RUN useradd --create-home app && mkdir /data && chown app /data
WORKDIR /app
COPY --from=build /app /app
USER app
ENV PATH="/app/.venv/bin:$PATH" DATA_DIR=/data
VOLUME /data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "nettrainer.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 14. CI/CD

Platform: GitHub Actions. The steps carry over to GitLab CI.

**On every push and pull request (`ci.yaml`):**

1. Format and lint with Ruff.
2. Type check with mypy.
3. Tests of `core` and `service` on Linux, Windows and macOS, with a coverage report.
4. UI tests with pytest-qt, headless on Linux (`QT_QPA_PLATFORM=offscreen`), once per language and once per theme.
5. Responsiveness test from section 5.2.
6. Translation check: extract all UI strings and fail if German or French is missing one.
7. Build the documentation in strict mode. A broken link fails the build.
8. Build the Docker image and smoke-test it: start the container, call `/health`, open a stream, run a sweep of 2 runs, call `tools/list` on `/mcp`.
9. Reproducibility test: run the same small sweep twice. The metrics must match.
10. Architecture check: the import-linter contracts of 3.3 (ARC-08).
11. MCP test: a scripted MCP client plays 100 games to the end, over stdio and over HTTP, once with revision 2026-07-28 and once with 2025-11-25. It also checks that a foreign `Origin` gets 403 and a missing token gets 401.

**On a version tag `v*` (`release.yaml`):**

1. Build the image and push it (tags: version and `latest`).
2. Build the UI with PyInstaller for Windows, macOS and Linux.
3. Publish the documentation.
4. Create the release with packages, changelog and checksums.

**Rules:**

- The main branch is protected. Merging needs a green pipeline.
- Dependencies are cached (uv cache, Docker layers).
- Versions follow Semantic Versioning. Commit messages follow Conventional Commits.
- Dependencies are checked for updates once a week.
- Credentials live in the platform's secret store, never in the repository.

## 15. Documentation

### 15.1 Language

All documentation is in English: README, guides, architecture notes, decision records, docstrings, code comments, commit messages, issue and pull request texts. Identifiers in code are English too.

Only the UI is translated (4.11).

### 15.2 Style

The model is the way Matt Pocock writes teaching material: start from a problem the reader has, show the smallest thing that solves it, and say why it works.

| ID | Rule |
|---|---|
| DOCS-01 | Start with the problem. A reader should know within two sentences why the page exists. |
| DOCS-02 | Then show the solution as a small example that runs as written. |
| DOCS-03 | Then explain why. Say what the alternative was and why it lost. |
| DOCS-04 | Short sentences. Active voice. Address the reader as "you". |
| DOCS-05 | One idea per paragraph. One topic per page. |
| DOCS-06 | Define a term the first time it appears. Use the same word for the same thing everywhere (section 2 is the reference). |
| DOCS-07 | No filler: no "simply", "just", "obviously", "as mentioned above". |
| DOCS-08 | Every public function, class and module has a docstring: what it does, its parameters, what it returns, one example. |
| DOCS-09 | Comments explain why, not what. The code already says what. |
| DOCS-10 | Every example in the docs is executed in CI. An example that no longer runs fails the build. |

### 15.3 What exists

| Document | Content |
|---|---|
| `README.md` | What the app is, a screenshot, install and first training in under five minutes |
| `docs/requirements.md` | This document |
| `docs/architecture.md` | Section 3 in full (15.4) |
| `docs/game-rules.md` | Section 4.1. Its examples run as tests. |
| `docs/mcp.md` | How to connect each client, and the tool reference. The reference is generated from the server's tool schemas. |
| `docs/adr/` | One short file per decision: problem, decision, consequences |
| `docs/how-to/` | The user guide (section 11) and task guides: add a heuristic, add a language, run with Docker, let an agent play |

### 15.4 What the architecture document contains

Problem: an architecture that lives only in someone's head is lost when they leave, and a document that nobody updates lies.

| ID | Requirement |
|---|---|
| DOCS-11 | `docs/architecture.md` has these parts, in this order: context (3.1), processes (3.2), modules and their allowed imports (3.3), who owns which state (3.4), runtime flows (3.5), deployments (3.6), files and configuration (3.7), failures (3.8), and decisions (3.9) with one ADR file per decision. |
| DOCS-12 | Every diagram is Mermaid source in the repository, so it is reviewed like code. |
| DOCS-13 | A pull request that changes a process, a module boundary, a message, a stored table or an MCP tool updates the architecture document in the same pull request. The pull request template asks for it. |
| DOCS-14 | The import-linter contracts (ARC-08) keep 3.3 true. The CI build of the documentation fails on a broken link or a diagram that does not render. |
| API reference | Generated from docstrings |
| `CONTRIBUTING.md` | Set up, run tests, commit rules |
| `CHANGELOG.md` | Changes per version |

## 16. Tests

| Area | Content |
|---|---|
| Game rules | Every example of 4.1, including the whole board. A replay from seed and moves reaches the same board and score. A game ends at each possible win target, and no tile exceeds 32768. |
| Engine | Compare against a simple reference on 100,000 random boards. Single board and batch API give the same results. |
| Properties | With Hypothesis: a move never changes the sum of tile values. A move and its mirror image give mirrored results. After a valid move there is always an empty cell. |
| Teacher | Never returns an invalid move. Fixed positions with an expected move. Time limits from section 5. |
| Network and training | Layer shapes. Loss falls on a small data set with every optimizer. Same seed gives the same weights. |
| Decision path | For a fixed network and board, the path equals a hand-computed one. It always ends at the chosen output and starts at input neurons. |
| Network view | For a hit and for a miss, the scene holds the states from 4.9: path neurons marked, chosen arrow, ring, red arrow on a miss. A rebuilt network rebuilds the scene. |
| Responsiveness | The two tests described in 5.2. Start-up time. Tab, theme and language switch times. |
| Records and best tile | A new best is reported during the game. Records are separate per player, per agent and per win target. Reset empties them. The best tile shows game, session and all time; the tile ladder counts correctly; a sweep reports the best tile of the teacher and of each run. |
| Experiments | Size of the cross product. Identical start weights. A repeated sweep gives the same numbers. Cancel leaves a valid state. |
| Analysis | Shapley contributions sum to the difference from the mean. Their mean per value equals the main effect. |
| Storage | Write and read back sweeps, runs, epochs, games. A crash in the middle of a write leaves no half row. |
| Service | Every endpoint. The stream starts with a snapshot, respects the rate limit, never drops the events listed in FR-WS-04, and recovers after a reconnect. |
| Architecture | The import-linter contracts of 3.3. The UI process starts without PyTorch installed. |
| MCP server | Tools come in the order of 9.9.2, and every result matches its output schema. A scripted client plays games to the end over stdio and HTTP, with revisions 2026-07-28 and 2025-11-25. Every error code of 9.9.5 is triggered once. Foreign `Origin` gets 403, a missing token 401. The stdio server writes nothing but MCP messages to standard output. A teaching game trains the network and appears in the live view. NFR-MCP-01 to NFR-MCP-03. |
| Agents, by hand | At M8: Claude Code and Codex each play one game to 2048, or until they lose, using only the tool descriptions and `get_rules`. |
| UI | Starts without errors in each language and theme. Multi-select changes the run count. Human play creates samples. Switching 2D and 3D. Switching language and theme at runtime. Every control has a label, a tooltip and a keyboard path. The tour runs, can be skipped and replayed. The help opens at the right part from every panel. |
| Usability | The acceptance test FR-UX-12, run by hand at M3 and again at M6. |

## 17. Milestones

| Milestone | Content | Done when |
|---|---|---|
| M1 Core | Game rules document, engine, teacher, games, storage, tests, CI for lint, tests and import-linter, README, first version of the architecture document | NFR-01 and NFR-02 hold; every example of 4.1 passes; tests pass on three systems |
| M2 Learning | Network, live training, a command-line entry to try it | Agreement rises clearly above 25 % within 3000 moves |
| M3 UI I | Worker process, two tabs, 2D board, human play, records and best tile, curve, controls, themes, three languages, tour and help | Section 5.2 holds; first two tasks of FR-UX-12 pass |
| M4 UI II | 3D network view with the full firing sequence, network layout | All of 4.9 holds; NFR-UI-03 holds |
| M5 Experiments | Search space, cross product, runner, storage | A repeated sweep gives identical numbers |
| M6 Analysis | Main effects, parallel coordinates, curves, Shapley, heat map, export | All of 4.8 holds; FR-UX-12 passes in full |
| M7 Service and Docker | FastAPI, stream, image, Compose, `ServiceBackend` | The UI works against the container exactly as it does locally |
| M8 AI agents | MCP server over stdio and HTTP, teaching games, agent settings in the UI, `docs/mcp.md` | The MCP tests of section 16 pass; Claude Code and Codex each finish a game |
| M9 Release | Release pipeline, PyInstaller, published documentation | Installable packages come out of a tag |

Documentation is part of every milestone, not a milestone of its own.

## 18. Risks and open points

| Point | Level | Plan |
|---|---|---|
| `pyqtgraph.opengl` may be too basic, or too slow for 60 frames per second with a pulsing path | medium | Build a prototype at the start of M3, before the rest of the UI. Qt 3D is the fallback. |
| A separate worker process makes the local backend more complex than a thread | medium | It is the same message format the service uses, so the work is shared with M7 |
| "Intuitive" is a matter of opinion | medium | FR-UX-12 replaces opinion with a test on three new users |
| CPU-only training limits how large a sweep can be in reasonable time | low | These networks train in seconds; the sweep limit (FR-EXP-03) guards the rest |
| 16 input values limit how well the network can imitate the teacher (about 50 to 63 % in the prototype) | known | Plan an experiment with one-hot input, 16 × 16 values |
| One seed per combination can mislead | medium | Implement FR-EXP-12 early |
| Human moves are inconsistent, so agreement stays lower | known | Say so in the guide |
| Three languages add work to every UI change and to the guide | low | The translation check in CI catches missing texts |
| MCP clients speak different protocol revisions. Revision 2026-07-28 removed `initialize` and protocol sessions; many clients still use the older handshake. | medium | Use the official SDK, hold games by id (D-12), and test both revisions in CI |
| Agents are slow and cost money: a game to 32768 takes about 15,000 tool calls | known | `make_moves` plays up to 50 moves per call; the prompt suggests 2048 |
| Language models misread boards | known | Every state carries a text board and the list of valid moves; `preview_moves` shows each outcome |
| A local HTTP endpoint can be reached by other programs on the computer | medium | Off by default, `127.0.0.1` only, `Origin` check, bearer token |

**Open:**

- Which license does the source code get, if the repository becomes public?

## 19. Learning Lens (added 2026-11)

Regret-aware evaluation of the live network. It is pure measurement; training stays supervised imitation. Details: docs/learning-lens.md.

| ID | Requirement |
|---|---|
| FR-LENS-01 | For every heuristic-teacher move the session computes the network move's **regret**: value lost against the teacher's best move, as a share of the best-to-worst spread of legal moves (0 = as good as the teacher). It also computes the teacher margin and the near-tie flag. This happens before training (FR-LIV-01 order unchanged), and the values are sent with the `move` event. |
| FR-LENS-02 | A fixed, seeded **exam** of positions from games separate from training is labelled once by the reference teacher. The reference is the live heuristic teacher, or *Hold the corner* with look-ahead 2 when a human or agent teaches. The exam is built in the background and cached via `core.storage`. |
| FR-LENS-03 | The exam is evaluated every 100 moves and at most every 2 s, with legal-move masking. Positions in the replay buffer under any of the 8 symmetries are excluded. Evaluation must not change model, optimizer or RNG state (verified by test). |
| FR-LENS-04 | A `lens` event (coalescable, latest wins, about 1/s) carries the live rolling statistics and the latest exam result: accuracy, near-tie-aware accuracy, regret, blunder rate, flips and per-phase accuracy. |
| FR-LENS-05 | The Live tab shows the Lens panel: KPIs, an insight sentence and skills by game phase. The exam accuracy appears as a second series in the progress chart. All text is translated (DE/EN/FR); colours come from theme tokens. |

Event-flow refinements of FR-WS-03 and FR-WS-04 (move pacing at every speed, record pacing with a guaranteed final value) are recorded in docs/adr/0002-event-flow.md.

## Appendix A: Notes from an earlier prototype

This appendix is background. Nothing in it is a requirement.

An earlier Rust prototype of the game explored one way to make the engine fast. Three ideas from it are worth knowing:

- A board fits into one 64-bit number: 16 cells of 4 bits, each holding the tile's exponent. All 65536 possible rows can then be precomputed, and a move becomes four table look-ups. FR-ENG-11 recommends this approach but does not demand it.
- Computing the score by comparing the board before and after a move overcounts, because slid and spawned tiles are counted too. FR-ENG-02 states the correct rule on its own.
- An evaluation built on the sum of tile values cannot rank moves, because that sum does not change. FR-TCH-10 states this on its own.
