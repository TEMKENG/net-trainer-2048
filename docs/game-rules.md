# 2048 Game Rules

Every implementation of 2048 must agree on board coordinates, merge order, scoring, and game termination. This page is the normative rule book implemented by `nettrainer.core.engine` and served to AI agents via `get_rules` and `nettrainer://rules`.

## Board and directions

A board has 4 rows (0 = top, 3 = bottom) and 4 columns (0 = left, 3 = right). Flat index of `(r, c)` is `4 * r + c`.

| Direction | Number | Tiles move toward |
|---|---|---|
| `up` | `0` | row 0 |
| `down` | `1` | row 3 |
| `left` | `2` | column 0 |
| `right` | `3` | column 3 |

## Merge rules

For each line read from the front (direction of travel):
1. Drop empty cells (`0`).
2. Walk from the front; if two adjacent tiles are equal, merge them into one tile of double value and advance past both.
3. Pad the remaining cells with `0`.

A tile merges at most once per move. A move is valid only if at least one cell changes.

### Line examples (moving `left`, `.` is empty)

| Before | After | Gain |
|---|---|---|
| `2 2 . .` | `4 . . .` | `4` |
| `2 2 2 .` | `4 2 . .` | `4` |
| `2 2 2 2` | `4 4 . .` | `8` |
| `4 4 8 .` | `8 8 . .` | `8` |
| `2 . 2 4` | `4 4 . .` | `4` |
| `. . . 2` | `2 . . .` | `0` |
| `2 4 8 16` | `2 4 8 16` | `0` (invalid) |

## Score, new tiles, and end of game

- **Gain**: sum of newly merged tiles only. Sliding and spawned tiles add `0`.
- **Win check first**: if a tile equals `win_target` (`2048`, `4096`, `8192`, `16384`, or default `32768`), the game ends immediately as `won` with no new tile spawned.
- **New tile**: uniformly random empty cell first, then `2` (90%) or `4` (10%).
- **Loss check**: if no valid move remains after the spawn, the game ends as `lost`.
