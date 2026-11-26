# Verification suites

Build the three native Pure-Wave `.dec` daemons (`kernel/daemon.dec`, `game/daemon.dec`, and `marie/daemon.dec`), then run the Node.js and Python verification suites. All runners use standard-library modules only.

```sh
./net-host/build-kernel.sh "$AOD_DEC" /tmp/aod-kernel
./net-host/build.sh "$AOD_DEC" /tmp/aod-net tic-tac-toe
./net-host/build-marie.sh "$AOD_DEC" /tmp/aod-marie

node tests/duonic-motors.mjs "$AOD_DEC/target/release/aodc" "$AOD_DEC/stdlib"
node tests/run-series.mjs /tmp/aod-net game/net.dec "$AOD_DEC/stdlib" /tmp/aod-series-results
node tests/marie-series.mjs /tmp/aod-marie marie/net.dec "$AOD_DEC/stdlib" marie/fixtures/patterns.json /tmp/aod-marie-series
node tests/marie-doors.mjs /tmp/aod-marie marie/gate.dec "$AOD_DEC/stdlib" /tmp/aod-marie-doors
node tests/marie-touches.mjs /tmp/aod-marie marie/net.dec "$AOD_DEC/stdlib" /tmp/aod-marie-touches
AOD_KERNEL_BIN=/tmp/aod-kernel PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_packed.py -v
```

### Universal `OperativeNet` and `DN02` multi-plant TCP bus (`tests/duonic-motors.mjs`)

1. Runs `aodc fmt --check` and `aodc audit-dec --json` (`6/6` ontological hooks) across all 14 `.dec` files in `kernel/`, `game/`, `marie/`, and `plants/`.
2. Verifies exact 3-mode output parity (`aodc run`, `aodc jit -O2`, and standalone container-sandboxed `aodc build -O2` ELF) across all five `NOT-SELF` plants (`plants/bounce.dec`, `plants/ballistic.dec`, `plants/chiral_rotor.dec`, `plants/threshold.dec`, `plants/maze.dec`) driven by the unmodified `stdlib::aod::net::OperativeNet`.
3. Spawns `kernel/daemon.dec` (`--mount tcp-listen:127.0.0.1:0:/net/bus`) across `run`, `jit -O2`, and `aot -O2`, and connects `plants/bus_multi_plant.dec` over loopback TCP to drive both Ballistic Aim (`9/9` late hits) and Corridor Maze (`7/7` optimal exits) on the same unmodified daemon binary.

### Tic-tac-toe series (`tests/run-series.mjs`)

Retains one native `game/daemon.dec` process for 128 self-play games, checks byte-for-byte transcript parity against a passive-read shadow run, validates rejected commands (`controls.jsonl`), checks matched-history causal divergence and restoration (`matched-history.jsonl`), and runs 32 paired-opponent games (`paired-opponent.jsonl`).

Each status row stores 74 integers (zero-based offsets):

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

### Exact Trit-Boxed and `DN02` Python codecs (`tests/test_packed.py`)

`aodnet/packed.py` encodes 2-bit balanced trit streams, 8-byte 32-lane Trit-Boxed integers, canonical `[num][11][den]` compact/spilled exact ratios (rejecting IEEE-754 floats at the boundary), and `DN02` init/boundary/motor binary frames. `tests/test_packed.py` verifies all 19,683 3 × 3 boards, exact ratio boundaries, malformed-lane rejections, and all six `aodnet.games.*` Python `NOT-SELF` plants driving `kernel/daemon.dec` over live `DN02` streams.

### Language Cortex (`LCX`) speech grounding (`tests/speech-grounding.mjs`)

```sh
./net-host/build-lcx.sh "$AOD_DEC" /tmp/aod-lcx
node tests/speech-grounding.mjs /tmp/aod-lcx /tmp/aod-speech-grounding
```

Writes `protocol.json`, `utterances.jsonl`, and `summary.json` in the output directory, verifying:

- Pre-teaching `SILENCE` baseline and `"me"` as the retained first non-silent utterance during Hot Mary play (`marie-10x10`, `pilot-17`, `pilot-29`, tiles `0..49`).
- Held-out Hot Mary (`heldout-43`, `shuffled-43`, tiles `50..99`, renamed player tags) across self-choice + self-HOT, partner-choice + self-HOT, self-choice + peer-HOT, pre-action intention + motor slip, and occluded/ambiguous recipient controls (`unknown` vs. untaught `SILENCE` scored separately).
- Zero-retraining transfer of the same live `LcxAgent` into Tic-Tac-Toe across renamed player seats, paired self/partner square choices, motor slip, and forged impostor rejection (`teachCount == 0` and unchanged `speechRelations`).
- Surgical `remove_source 101` (agency) and `remove_source 201` (somatic contact) interventions at the saved pre-Tic-Tac-Toe checkpoint, forged-target restoration rejection, exact restoration recovery, fresh-net (`R = ∅`) control, and a capacity-starved (`speech_cap = 2`) failed-run ablation reporting exact eviction counts and errors.
