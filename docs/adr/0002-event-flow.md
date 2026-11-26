# ADR 0002: Event sequencing, coalescing and record pacing

Status: accepted (2026-11-26) · Supersedes nothing · Refines FR-WS-03, FR-WS-04

## Context

Profiling showed the desktop UI falling behind the worker during turbo training:

| Measurement (before) | Value |
|---|---|
| Move events at speed 0.94 (not "turbo", so not rate-limited) | ~200 / s |
| `record` events in turbo, depth 1–2 | 84–124 / s (a session score/length record on almost every move) |
| One UI pipe drain (max 20 events, each fully rendered) | 256–400 ms mean, 1.04 s max |
| `seq` numbers | three independent counters; `ready` and `snapshot` both had `seq = 1` |
| `StreamHub` with a full queue | dropped the *incoming* move; for critical events it evicted the oldest item, which could itself be critical |

## Decisions

**D-14: One sequencer per transport.** `core.messages.EventSequencer` stamps `seq` once, in the worker
`emit` and per channel in `service.stream.StreamHub`. Producers may keep their own counters. Clients
receive strictly increasing numbers.

**D-15: Coalescing in one shared function.** `core.messages.coalesce_events` applies these rules:

1. Order is preserved.
2. A training move replaces the directly preceding move of the same game only when no other event lies
   between them.
3. Human and agent moves are never coalesced.
4. A snapshot supersedes directly preceding training moves and snapshots.
5. Critical events (`CRITICAL_EVENT_TYPES`) are never dropped.
6. `new_session_best_tile` flags are OR-ed.
7. Consecutive `sweep_progress` events keep only the latest.

`LocalBackend` reads everything available within a 4 ms budget and dispatches the coalesced batch once per
16 ms tick. The `StreamHub` queue drops only the oldest non-critical events.

**D-16: Move pacing at every speed.** The session emits at most 30 move events per second at every speed
(FR-WS-03). It always emits the final move of a game and every move that reaches a new best tile, so the
board shown next to `game_over` is never stale.

**D-17: Record pacing (refines FR-WS-04).** `best_tile` records are always sent at once. For `score`,
`longest_game` and `agreement` records, the *first* record of each game is still sent at once. Later
improvements in the same game are combined into at most one event per 0.5 s, keeping the original
`old_value`. The latest combined value is always sent before `game_over` or `snapshot`. No record is lost.
Only intermediate values of a record that grows on every move are skipped.

FR-REC-04 (records panel updates after every move) is unaffected: the panel reads the record summary that
every move event carries.

## Consequences

- Events per second, the drain time and the 5 ms timer lateness are measured in
  `docs/performance.md`. Contract tests are in `tests/test_contracts.py` and `tests/test_event_flow.py`.
- Clients that counted record events to measure "moves in a record game" must use `MoveEvent.records`
  instead.
