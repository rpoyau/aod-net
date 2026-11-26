# Game series and duonic motor verification

Compile the native Pure-Wave `.dec` daemons (`game/daemon.dec` and `marie/daemon.dec`) with `net-host/build.sh` and `net-host/build-marie.sh`, then run the Node.js verification suites. All `.mjs` runners use Node.js built-in modules only.

```sh
net-host/build.sh "$AOD_DEC" /tmp/aod-net
net-host/build-marie.sh "$AOD_DEC" /tmp/aod-marie

node tests/run-series.mjs /tmp/aod-net game/net.dec "$AOD_DEC/stdlib" /tmp/aod-series-results
node tests/marie-series.mjs /tmp/aod-marie "$AOD_DEC/stdlib" /tmp/aod-marie-series
node tests/marie-doors.mjs /tmp/aod-marie "$AOD_DEC/stdlib" /tmp/aod-marie-doors
node tests/marie-touches.mjs /tmp/aod-marie "$AOD_DEC/stdlib" /tmp/aod-marie-touches
node tests/duonic-motors.mjs "$AOD_DEC/target/release/aodc" "$AOD_DEC/stdlib"
```

### Tic-tac-toe series (`tests/run-series.mjs`)

The self-play session resets the board after each terminal state and retains the same native `.dec` daemon process for all 128 games. Both players use the daemon's `move` command over `/net/bus`. The independent checker counts the board cells, tests the eight winning lines with bitmasks, checks the returned motor against the actual next square, and rejects any out-of-turn, occupied-cell or post-terminal move. At every cut it verifies the latest receipt, the cumulative total per contact, and the motor against the legal contacts with the highest retained current. An equal current selects the first legal contact in row-major order.

- `selfplay.jsonl` records each starting status and the status after each actual move. A second independent daemon runs the identical session with one additional passive status request before every move. The runner requires byte-for-byte identical transcripts.
- `controls.jsonl` records rejected commands, checks that the full status row survives each rejection, and tests complete externally supplied X wins, O wins, and draws.
- `matched-history.jsonl` records two controlled prior histories at the same cut. Each begins with a different six-move O win and then receives the same nine-move draw. The probes have identical present boards, sides, most recent receipts, game counts and cut numbers. The runner verifies a different next actual square, a common square with prior contributions removed, and restoration of each original choice.
- `paired-opponent.jsonl` compares retained and fresh nets over 32 paired games. The retained arm keeps one process. The fresh arm uses a new process for each game. Roles alternate, with the net playing X in odd games. The opponent uses a predeclared permutation for each game and takes its first empty cell. Both arms use the same role and permutation. Its permutation is independent of the moves or outcomes of prior games.
- `summary.json` reports exact counts and transcript SHA-256. `changedByRemoval` counts active decisions that differ when the retained contributions are zeroed in the same status readout. It is distinct from a count of wins or a measure of general playing strength.

Each status row stores 74 integers. Offsets are zero-based.

| Offsets | Fields |
|---|---|
| 0–7 | Completed games, ply, side, outcome (2 = active), last square, selected square, selected with retention removed, selected with retention restored |
| 8–16 | Current board (`0` empty, `1` X, `-1` O) |
| 17–25 | Most recent per-contact residual |
| 26–27 | Most recent terminal cut (`-1` at start), current cut |
| 28–36 | Board that produced the most recent receipt |
| 37 | Terminal pulse (X win +1, O win −1, draw 0) |
| 38–46 | Isolated mark returns |
| 47–55 | Isolated pulse returns |
| 56–64 | Joint returns |
| 65–73 | Per-contact sums since the session began |

### Duonic sensor–motor and `DN01` TCP bus (`tests/duonic-motors.mjs`)

`tests/duonic-motors.mjs` checks every `.dec` source file across `game/`, `marie/`, and `motors/`:

1. Runs `aodc fmt --check` and `aodc audit-dec --json` (requiring all 6 ontological audit hooks to pass).
2. Verifies exact 3-mode output parity (`aodc run`, `aodc jit -O2`, and standalone `aodc build -O2` ELF inside the Linux container sandbox) across all five closed-loop sensor–motor controllers (`bounce_paddle.dec`, `ballistic_aim.dec`, `chiral_rotor.dec`, `blackjack_threshold.dec`, `maze_navigator.dec`).
3. Spawns `motors/duonic_bus_daemon.dec` (`--mount tcp-listen:127.0.0.1:0:/net/bus`) and `motors/duonic_bus_plant.dec` (`--mount tcp:127.0.0.1:<port>:/net/bus`) as two separate processes exchanging binary `DN01` frames over loopback TCP across Exact VM, ORC LLJIT `-O2`, and standalone AOT `-O2` binaries, asserting 24/24 catches and causal carriage divergence (`actual != removed`, `restored == actual`).

### Python compatibility packing (`tests/test_packed.py`)

The ZeroMQ tick format and the native daemon status text format are unchanged. The Python bridge packs each board projection into three bytes immediately after parsing it. Cell zero occupies the least-significant two bits of the first byte. The nine data lanes use 00 for empty, 01 for X and 10 for O. The upper six padding bits in the last byte are zero. The packet reader rejects 11 in a stored trit lane.

`PageCache.pack(i1, i2, weight)` accepts a numeric weight or a pair of integer operands. New records contain two little-endian unsigned 32-bit IDs, the ASCII format tag `R1`, and a canonical exact ratio. For −1, 0 and +1, the one-byte payload contains a denominator trit in its low lane and a numerator trit in its next lane. Other ratios use the native little-endian 64-bit compact word when the denominator occupies at most 30 lanes and the two components together occupy at most 31. Reading from the low end, this word contains the denominator, one 11 separator and the numerator. Spilled ratios have a four-byte little-endian numerator byte length followed by both packed components. Each component stores a balanced integer in two-bit lanes, least-significant first.

`PageCache.unpack` returns `(i1, i2, Fraction)` for new `R1` records and `(i1, i2, float)` for historical 10-byte binary16 records. `PageCache` uses integer cut indices (`self.cut`) for GPU/RAM tier eviction and persists SSD entries via `rocksdbpy` when installed or Python's standard `sqlite3` fallback otherwise.

Run `PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_packed.py -v` (and with `-O`) to exercise the native status parser, all 19,683 3×3 boards, exact ratio boundaries, integer cut eviction, and persisted SSD close/reopen round-trips.
