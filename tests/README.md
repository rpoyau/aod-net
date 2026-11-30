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

1. Runs `aodc fmt --check` and `aodc audit-dec --json` (`6/6` ontological hooks) across all 32 `.dec` files in `kernel/`, `lcx/`, `boards/`, `game/`, `marie/`, `plants/`, and `session.dec`.
2. Verifies exact 4-mode output parity (`aodc run` VM, serialized IR `aodc compile` → `aodc exec`, `aodc jit -O2`, and standalone container-sandboxed `aodc build -O2` ELF) across all five `NOT-SELF` plants (`plants/bounce.dec`, `plants/ballistic.dec`, `plants/chiral_rotor.dec`, `plants/threshold.dec`, `plants/maze.dec`) plus `lcx/transfer.dec`, `lcx/phrase_smoke.dec`, `lcx/stream_smoke.dec`, `boards/smoke_watch.dec`, `game/routed_smoke.dec`, `kernel/unified_smoke.dec`, and `kernel/sadar_chain_trace.dec`.
3. Spawns `kernel/daemon.dec` (`--mount tcp-listen:127.0.0.1:0:/net/bus`) across `run`, `jit -O2`, and `aot -O2`, and connects `plants/bus_multi_plant.dec` over loopback TCP to drive both Ballistic Aim (`9/9` late hits) and Corridor Maze (`7/7` optimal exits) on the same unmodified daemon binary.

### Tic-tac-toe series (`tests/run-series.mjs` and `tests/routed-ttt.mjs`)

`tests/run-series.mjs` retains one native `game/daemon.dec` process for 128 self-play games, checks byte-for-byte transcript parity against a passive-read shadow run (`5627c498...`), validates rejected commands (`controls.jsonl`), checks matched-history causal divergence and restoration (`matched-history.jsonl`), and runs 32 paired-opponent games (`paired-opponent.jsonl`).

`tests/routed-ttt.mjs` verifies the selectable routed learner (`game/routed.dec`, `game/daemon.dec`, and unified `session.dec`):

```sh
node tests/routed-ttt.mjs /tmp/aod-net /tmp/aod-session /tmp/routed-ttt.json
node tests/routed-ttt.mjs /tmp/aod-net /tmp/aod-session /tmp/routed-ttt-131k.json --full-131072
```

1. **Flat cut-8 intervention:** Passive `probe_contact_horizon 6 4` reproduces `[1,3,5,7] → [1,3,5,6] → [1,3,5,7]` with zero live-state mutation.
2. **Cap=1 terminal preview & `--keep-alive` persistence:** Double `peek 2` / `peek_inspect 2` agrees without mutating live receipt/cut/graph; committing once retains route `42 -> -1`, resets the board, and survives disconnect/reconnect on a Unix socket `--keep-alive` daemon.
3. **128-game rotating curriculum & 16-game observer blocks:** Verifies probe-on == probe-off (`193` allocated, `186` nonzero, `2d3d04182e...`), Game 9 eligibility (`475 -> (-1, 0)` vs. `75 -> (-1, -1)`), Cut 409 single-route removal/restoration (`8192: 5 → 1 → 5`), and exact 16-game block cut accounting.
4. **Independent pair vs. recursive held-out capacity & 3 teaching orders:** Evaluates `pair`, `recursive (cap = 4096)` across all three canonical teaching orders, and (with `--full-131072`) native `131,072`-game / `109,062`-route replay against the frozen `long.json` and `order-control.json` digests inside the default `16M` arena cap.
5. **Win/loss homeostasis, motivation & voluntary rest (`homeostatic` policy):** Verifies satiety tapering on consecutive wins, intensifying deficit urgency on consecutive losses, endogenous voluntary `rest_probe` / `rest` preserving 100% of learned routes against a matched forced-no-rest control, and both-color paired-opponent trials outperforming both fresh and raw `compat` baselines.
6. **Unified `session.dec` multi-organ check:** Verifies separate capacity/occupancy/eviction accounting across Hot Mary, Tic-Tac-Toe, `PhraseCortex`, and `MoveMemory`.

Each legacy `status` row stores 74 integers (zero-based offsets):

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

### Live compositional tutor (`tests/live-tutor.mjs`)

```sh
./net-host/build-session.sh "$AOD_DEC" /tmp/aod-session
node tests/live-tutor.mjs /tmp/aod-session --verify-all
node tests/live-tutor.mjs /tmp/aod-session /tmp/tutor-live.json --live
```

Runs the continuous Stage 1–3 open-session curriculum (`Hot Mary` → 4 `Tic-Tac-Toe` games + cup + withheld `"you left"` → `3 × 3` lamp tutor + `"What is sealed in the box?"` trap) against the native `session.dec` binary across `PromptScoped` (`99/99` accuracy), `AdditiveBag` R01 marginal cross-talk control, modulo-`100` vs. `101` vs. starved-capacity (`cap = 48`) shedding controls, `--blank` (`99/99` `"?"`), and `--permuted` symbol-arbitrariness controls.

### Watch-and-play Chess & Checkers (`tests/watch-chess-checkers.mjs`)

```sh
node tests/watch-chess-checkers.mjs lesson chess
node tests/watch-chess-checkers.mjs lesson checkers
node tests/watch-chess-checkers.mjs /tmp/aod-session watch
node tests/watch-chess-checkers.mjs /tmp/aod-session contrast
node tests/watch-chess-checkers.mjs /tmp/aod-session --verify-all
```

Extends the Stage 1–3 session into Stage 4 (`17` written Chess & Checkers rules, `10` unseen paraphrase quizzes `0/10 → 9/10` in `AdditiveBag` / `0/10 → 10/10` in `PromptScoped`, `24` watched Chess plies + `120` watched Checkers plies across `watch` (`144` moves, `257` occupied addresses), `contrast` (`144` + `106` moves, `329` occupied addresses), `no-watch` (`0` moves), `contrast-scoped`, and `contrast-reverse`, `11` held-out tactical/forced/demonstrator probes, `3` guided verbal self-cueing trials for `"knight"`, `"queen"`, and `"king"` with `actual` / `SILENCE` / `restored` checks, and `4` full games played from the starting board with `MoveMemory` frozen).

### Sparse language stream, unified games + curriculum, `.t3b` Ternary SSD, & optional search proxy (`tests/gpt1-teacher-stream.mjs`, `tests/test_tiers_and_teacher.py`, `tests/test_unified_session_cap.py`)

```sh
./net-host/build-stream.sh "$AOD_DEC" /tmp/aod-stream
./net-host/build-session.sh "$AOD_DEC" /tmp/aod-session
node tests/gpt1-teacher-stream.mjs /tmp/aod-stream /tmp/gpt1-stream.json
AOD_STREAM_BIN=/tmp/aod-stream PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_tiers_and_teacher.py -v
AOD_SESSION_BIN=/tmp/aod-session PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_unified_session_cap.py -v
```

Verifies multi-source provenance isolation (`1 = GPT-1 teacher`, `2 = live user`, `3 = kindergarten books`, `4 = live gameplay`, `5 = optional search proxy`, `6 = game rules`), grounded `"?"` (`-1`) refusal on withheld prompts, curiosity-triggered search firing only on `"?"` refusal, passive `probe_source` / `probe_route`, physical `remove_source` / exact `restore_source`, `40,478`-token GPT-1 vocabulary space sparse scaling (`10,240` steps), homeostatic satiety tapering & voluntary `rest_consolidate`, zero cross-organ interference while playing Hot Mary, Tic-Tac-Toe, and Chess/Checkers inside unified `session.dec`, exact CPU `.dec` == GPU `int64` slab parity, `.t3b` Ternary Branching Store `mmap` demand-hydration vs. SQLite compression, and tight-cap (`256`-route) eviction enforcement.

### Unified Pure-Wave `SELF` 6-Gate Respool/Unspool, Transfer, SADAR/REOS & Single-Lineage Chain Suite (`tests/test_unified_v5_respool.py`)

```sh
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_unified_v5_respool.py -v
PYTHONPATH=. python3 -O -W error::ResourceWarning -m unittest tests/test_unified_v5_respool.py -v
```

Verifies all six v5 architectural gates against the compiled Pure-Wave `kernel/unified_daemon.dec` binary, `GpuUnifiedSlab` (exact `int64`), and `.t3b` v2 Ternary Branching Store:

1. **Gate 1 (`A0–A16` invariants, 1D lag self-return & exact continuation across restart):** Verifies zero domain logic inside `kernel/unified.dec` / `kernel/unified_daemon.dec`, `A11–A12` proprioceptive ticket enforcement, `A7` dropout without erasure, `A9` cancelling `+w / -w` operativity surviving `rest_consolidate` and `.t3b` cold restart, `A15–A16` mindfulness stabilization (`RC-010`), 64-cut 1D lag-return regulation (+ exact cut-32 `.t3b` split-resume), FIFO `route_cap=2` eviction-order continuation (`[-1, 8, 9] == [-1, 8, 9]` uninterrupted vs. reopened), and mid-ticket restart preserving pending ticket `2`, sensory context, SADAR ring, and next ticket `3`.
2. **Gate 2 & 2b (`A8`/`A17` strict binary-octave `B0 → B1 → B2 → B3 → B4` contact/chain fusion, top-down `Expose↓`, & Tesseract/Octave metrics):** Rejects single/raw `B16` offers, duplicate `B0` contacts, duplicate parent fold IDs, rung-skipping offers (`B1 → B3`, `B2 → B4`), and `R04-NEW-041` same-scale impostors; verifies same-cut repeat idempotency (`closures=1, active=False`), independent `probe_fold` causal shifts, endogenous 5-octave binary link-closure climbing (`B0:2, B1:8, B2:4, B3:2, B4:1`, `00_8 -> 20_8`), top-down surprise peeling (`B4 → B3 → B2`), and bit-identical CPU `.dec` == GPU `int64` == `.t3b` cold restart parity.
3. **Gate 3 (Single live unified `SELF` across 4 worlds + books):** Plays leak-free 2-axis Hot Mary (`6/6` unseen rooms trained purely from post-choice hot/cold feedback, with anti-leakage ablations proving terminal-token-only, single-axis, and room-ID-only fail while X/Y gradient flips steer corners `6/6`), Tic-Tac-Toe on strictly unseen seeds (`100..109` vs. seeded opponent and `200..209` vs. independent minimax `O`, `0` losses), pairwise-bracket Chess & Checkers (`knight b1-a3` vs. `bishop f1-b5`), and kindergarten story continuation on one live daemon, persisted & reproduced across `.t3b` cold restart.
4. **Gate 4 (4-Arm Cross-Port Respooling, FIFO Retention & Controlled Transfer Matrix):** Evaluates 20 unseen symmetric tactical boards across `actual` (`B0+B1+B2` + text/search), physical `remove_port(text, search)` & `restore_port`, `flat_B0_only` ablation, and adversarial `misleading_advice` hijacking + endogenous `Exoshedding → Expose↓` recovery; runs the `own`/`tutor`/`both` FIFO retention sweep; and executes the 12-arm controlled transfer matrix (`route_cap ∈ {66, 2048} × source ∈ {fresh, related, disjoint} × target ∈ {aligned, cyclic}`) reporting realized cell counts alongside `route_cap`.
5. **Gate 5 (Cut-indexed SADAR densities, live REOS control sweeps, passive-observer byte-identity & playback/slip controls):** Verifies byte-identical `.t3b` checkpoints with tracing toggled on/off, exact cut-4 vs. cut-14 width-1 aging (`flux=2, reclosures=0` at cut 4 aging to `flux=0, returns=0` at cut 14), faithful replay equality vs. live-vs-fixed-tape divergence vs. fixed-outcome proprioceptive readout slip (`readout_y = 10` vs. `17` at `outcome = +1` flipping the next choice), balanced-sign `A9` transport (`rho_flux == 0, rho_trans == 1/2, rho_trans_per_return == 2, rho_bip == 1/16`), and scope-matched exact rational REOS shadow prices over `route_cap ∈ {32, 64, 256}` (`rho_b0 <= 1`, `rho_cell <= 1`) and cut-window width `|omega| ∈ {20, 40, 80}`.
6. **Gate 6 (Single-lineage `900029` chain, pure rest-cadence sweep, disabled-port regression & passive coverage/FRG decomposition):** Verifies the single `B4` fold lineage (`900029`) through parent exclusion/restoration (`cuts 176 → 187 → 198`), exact two-port excess `406` (`cut 242`, keeping the directed-return question open until interrupting a traced return changes a later pairing and restoring it recovers that pairing), motor flip `88 → 77 → 88` (`cut 252`), top-down surprise exposure (emitted `surplus = 2` with recipient admission unobserved, `cut 253`), and reclosure (`cut 275`); proves 8 counterfactual slot-`900029` reuse runs carry the 8 distinct ordered parent pairs `(50200, 30099)..(50207, 30099)`; separates pure maintenance-step (`rest`) cadence (`lags ∈ {8, 9, 32, 40}`, preserving all 9 sensory contacts with invariant score/fold outcome) from window eviction; enforces `0` folds learned on disabled `port 99` (`0` shift on restore); tests `sadar_coverage` truncation (`260 > 256`); and checks 3-way `.t3b` byte-identity across `off`, `on`, and `on + windows + coverage + frg_decompose`.

### Gate 7: Pure-Dec & Host Watched FIDE Chess Phases, Buried Text, Passive Tracing, Scaled `fold_cap` & Live CLI (`boards/chess_fide.dec`, `chess_phases.dec`, `tests/test_chess_phases_buried_text.py`)

```sh
"$AODC" build -O2 --stdlib "$AOD_DEC/stdlib" chess_phases.dec -o /tmp/chess_phases.elf && /tmp/chess_phases.elf --fuel 150000000
node tests/duonic-motors.mjs "$AOD_DEC/target/release/aodc" "$AOD_DEC/stdlib"
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_chess_phases_buried_text.py -v
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -O -W error::ResourceWarning -m unittest tests/test_chess_phases_buried_text.py -v
```

Verifies multiscale Chess phase learning from watching real Orthodox FIDE games, deeply buried phase-principle recall, passive SADAR/FRG tracing, and O(1) indexed `fold_cap` scaling past `4,096` both **natively in pure `aod-dec`** (`boards/chess_fide.dec` 4-mode VM/IR/JIT/AOT parity + `chess_phases.dec` JIT == AOT parity in ~`9.3s` AOT `-O2`, 6/6 `aodc audit-dec`) and across the `.t3b` v2 / GPU `int64` / CLI host stack:

1. **Pure FIDE legality & train/held-out isolation:** Replays all 8 training and 4 held-out games move-by-move under Orthodox FIDE rules (`0` position overlap past ply 6), verifies non-ply structural contrast (ply-16 early Berlin queen-trade endgame vs. ply-56 deep King's Indian middlegame), and validates all 24 extracted legal UCI move pairs.
2. **Held-out phase recognition, single-port ablations & counterfactual FEN flips:** Streams multi-paragraph prose burying 3 Chess phase principles past `M^C = 32` (`> 500` tokens) and watches all 8 training games (`stride=4`, `2` passes). Evaluates all 124 unseen held-out positions (`122/124`: Opening `25/25`, Middlegame `66/66`, Endgame `31/33`; `berlin_ply16 == endgame`, `kid_ply56 == middlegame`; exact CPU `.dec` == GPU `int64` parity), proves zero single-port shortcut (`material_only` collapses to `56/124` with `0/66` Middlegame; `development_only`, `structure_only`, and `board_only` refuse `124/124`), and confirms `8/8` counterfactual flips under `edit_remove_queens_only`, `edit_trade_queens_to_endgame`, and `edit_undevelop_to_opening`.
3. **Mechanism `(a)` vs. `(b)`, `A7` port ablation, `PORT_MISLEADING_ADVICE` + `Expose↓` recovery, passive SADAR/FRG tracing & cold `.t3b` restart:** Recalls all `3/3` buried 6-word rules after game watching, compares direct `M^C = 32` co-occurrence (`12/12` immediate vs. `0/12` buried > 32 tokens) against two-step endogenous recall (`12/12`), toggles `PORT_BOOK_TEXT` (`0/12 → 12/12`), hijacks with `PORT_MISLEADING_ADVICE` (`0–1/12`) and recovers (`12/12`, `27` endogenous shedding events) via `-1t` consequence feedback while the adversarial port stays live, verifies positive King's Indian ply-56 FRG cross-port excess (`+494` dev×mat, `+414` str×mat) + `.t3b` passive-observer byte-identity (`metrics` / `sadar_window` / `sadar_coverage` / `frg_decompose`), and reproduces all checks after a cold `.t3b` v2 process restart.
4. **Scaled `fold_cap` past `4,096`, negative controls, burial-depth / `--ssd-cap` eviction sweep & live CLI:** Proves `4,200` active folds admitted cleanly (`fold_cap = 4,200`, `4,201`-st refused, O(1) indexed lookup resolving `904199`, dynamic `set_fold_cap 8192` admitting `904200`) in both pure `chess_phases.dec` and live `unified_daemon.dec`; verifies `100%` refusal on a frozen net, `0/3` recall on a word-shuffled corpus, `3/3` recall at `442` and `1,095` tokens vs. `0/3` under starved `--ssd-cap 48` (`1,345` routes evicted), and end-to-end `python3 -m aodnet.unified_cli` persistence.

### Independent 6-Backend SADAR Chain & Self-Host Replay (`tests/verify-sadar-backends.mjs`)

```sh
node tests/verify-sadar-backends.mjs "$AOD_DEC/target/release/aodc" "$AOD_DEC/stdlib" "$AOD_DEC/self_host/aodc_self.dec"
```

Evaluates all six backends (`vm`, `ir_exec`, `jit_o2`, `aot_o2`, `stage2`, `stage3`) **independently** (never short-circuiting on first mismatch) across the original 638-byte R01 witness (`tests/fixtures/SADAR_Chain_Witness.dec`, SHA-256 `d75f37c0...`), the 803-byte full single-lineage trace (`kernel/sadar_chain_trace.dec`, SHA-256 `de1a7f35...`), and the Stage 2 language probes (tuple return/destructuring, structured `emit`, structural `==`/`!=`, typed `(b"": bytes)` & untyped `(b"")` pattern arms, and `stdlib` multi-file compilation).

### Gate 8: Interactive Hot Marie Identification Vertical Slice, Exact Oracle, Delayed Credit & Independent Scorer (`aodnet/inquiry.py`, `tests/test_inquiry.py`)

```sh
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest tests/test_inquiry.py -v
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -B -O -W error::ResourceWarning -m unittest tests/test_inquiry.py -v
```

Verifies the R01 interactive Hot Marie identification vertical slice over unmodified `kernel/unified_daemon.dec` (see `QUALIFICATION_R01.json` for the companion `aod-dec` multi-backend qualification table):

1. **Exact decision-tree oracle & R04 lookahead counterexample:** Verifies `marie/fixtures/patterns.json` (`4ea8dd61...`), 3 full-board 1-touch separators `[(4,6), (5,10), (6,9)]`, twin equivalence-class termination, and the `12` exact optimal vs. `13` immediate-split / 1-step-lookahead counterexample with explicit `host_supplied_features` tagging.
2. **2-candidate held-out generalization, single-port ablations & controls:** Trains strictly on `{marie-10x10, pilot-17, pilot-29}` and evaluates frozen on unseen `{heldout-43, shuffled-43}` (`18/18` `pilot-29 vs heldout-43` with `0` excess touches, including `(3,8)` right-distinguishing and `(4,4)` down-distinguishing both hidden outcomes with byte-identical blinded prefixes), single-port ablation collapse on `B1(81×82)` and `B1(85×86)`, `ambiguous_twins` → `UNRESOLVED` (`0` touches), `decisive_clue` → `NAME` (`0` touches / `0` tutor questions), `two_missing_ref` → voluntary `ASK_TUTOR` → `NAME`, and `two_misleading_tutor` physical-touch falsification.
3. **5-candidate Jane/Liz/Marie/Ada/Jo lesson, 3-way `.t3b` invariance, causal fold attribution & cold restart:** Verifies `[5, 2, 1]` on both `five_liz` (`SAFE→SAFE`) and `five_jo` (`SAFE→COLD`) from byte-identical blinded prefixes through touch 2 pre-reveal, `five_outside` (`HOT→[]` `OUTSIDE_KNOWN`), `five_swapped_aliases`, `five_wrong_forecast`, 3-way `.t3b` byte-identity (`silent == spoken == spoken+profile`), reversible `probe_fold` / `remove_fold` → `restore_fold` attribution on the same session, and exact cold `.t3b` restart parity (including exact native cuts).
4. **Delayed single-ticket credit contrast, all 6 scorer negative controls & CLI manifest:** Verifies `shaped > terminal > neutral (0)` under single-pending-ticket delayed credit (`peek` before `return_action`), confirms `score_episode` detects false accuracy claims, unsupported singletons, unasked clarifications, leaked targets, fallback-only answers, and unnecessary decisive-clue touches, and verifies `python3 -m aodnet.unified_cli ... inquiry --out-manifest`.

### Gate 9: Controlled Studies A–E, Computational Scaling Profile & Determinism Audit (`aodnet/inquiry_studies.py`, `tests/test_inquiry_studies.py`)

```sh
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest tests/test_inquiry_studies.py -v
AOD_UNIFIED_BIN=/tmp/aod-unified PYTHONPATH=. python3 -B -O -W error::ResourceWarning -m unittest tests/test_inquiry_studies.py -v
```

Verifies all five paired R01 Steps 3–4 controlled studies and the orthogonal 3-axis computational profile over unmodified `kernel/unified.dec` / `kernel/unified_daemon.dec`:

1. **Study A (Unaided exploration & Author → fresh Pupil guide transfer):** Verifies `surprise_guided` vs. `first_visit_only` vs. `neutral` on `marie-10x10` including controlled dynamic tile-flip separation (`+18` vs. `-24` vs. `0`), and frozen Author 5-line guide transfer to an independent blank Pupil on `heldout-43` (`authentic 32 > no_guide 15 > reversed 13`, 100% native `peek`).
2. **Study B (Two-daemon Tutor → fresh Pupil teach-back):** Runs independent Tutor and Pupil daemon processes (`full_explanations 18/18` vs. `facts_actions_only 0/18` and `shuffled_explanations 0/18` on complete reserve explanations & warranted IDs, while all three arms hold `18/18` informative probe selection).
3. **Study C (Interactive FIDE Chess watcher, transfer & TTT baselines):** Pauses `heldout_slav_defense_rook_endgame` at ply 14, queries legal facts, forks `e1g1` (`middlegame`) vs. `a1a2` (`opening`) without mutating the record, and resumes identically; verifies shared-code zero-shot transfer (`hot_marie_prior 20/20` vs. `fresh 0/20` & `unrelated_prior 0/20`), disjoint-recoding counterexample (`0/20` across all arms), held-out FIDE phase curves (`0 → 50 → 66/69` at budgets `0, 8, 32`), and paired 12-game TTT baselines (`9W/0D/3L`).
4. **Study D (Matched-occupancy age/reversal, reversible ablations, inheritance, growth-fork & capacity sweep):** Matches exact `b0_cells=10`, `active_folds=20` (`B0:10, B1:15, B2:5`), `rho_cell=15/512`, and `partial_baseline=15/20` across `young`, `old_reinforced`, and `neutral_elapsed`; verifies reversal inertia at lesson 12 (`young 2/2`, `neutral_elapsed 2/2`, `old_reinforced 0/2 → 2/2` at lesson 40 with `3/3` stable retention), reversible `without_chains`/`without_folds` ablations with exact restoration, immediate + continued learning across `fresh_full_restore`/`structure_only`/`motor_permuted`/`fresh_blank`, growth-fork (`fold_enabled=0` combined switch explicitly tagged), and `route_cap ∈ {8, 16, 64, 512}` saturation/refusal and plateau sweep.
5. **Study E (Cadence coupling, clamps, phase-slip sampler, lag sensor & `missing_premise` gate):** Verifies exact `3/4` (`[0,12,24,36,48]`), shifted B (`[3,15,27,39,51]`), detuned `3/5` (`[0,15,30,45]`), shuffled-trained ordered playback, and causal `-18` fold mask delta; continuous multi-octave ordered vs. shuffled zero B3+ overlap; clamp drive removal (`5 / 0 / 60`, autonomous oscillator counterexample); phase-slip sampler (`mixed_phase 16/16` vs. `edge_only 0/16`); explicit lag sensor (`32/32` tie-free vs. `constant_sensor_control 0/32` tie-free / `32` ties); and explicit `missing_premise` gate for named `1:2`/`3:3`/`3:4` family admission.
6. **Computational profile, CLI & AST determinism audit:** Sweeps observed history length (`M^C` bounded at `32`), active folds, and candidate menu size cleanly separated from host exact-oracle counts; verifies `inquiry-studies --study profile --out-json`, exact unmodified SHA-256 digests of `kernel/unified.dec` & `kernel/unified_daemon.dec`, and AST-verified zero floats, zero `random`, and zero wall-clock imports across all inquiry modules and tests.





