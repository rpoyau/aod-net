# AΩD-Net

`aod-net` couples external `NOT-SELF` environments and physical plants (`aodnet/games/{bounce,ballistic,blackjack,maze_nav,rotation,rotation_id}.py`) to the pure-`num` self-hosted `DN02` kernel (`stage2_num/dn02_kernel_daemon.dec`) compiled by the single canonical `dec` compiler in `rpoyau/aod` (`$AOD_ROOT/dec/src/dec.dec`, cold-start bootstrapped from `rpoyau/aod-dec`) via `stage2_num/build_stage2.sh` and `aodnet.bus.OperativeBusSession` over framed `AF_UNIX` sockets and `/net/bus` capability streams.

## Build and Verify the Canonical Self-Hosted Pure-`num` `DN02` Kernel (`rpoyau/aod` `dec/`, `stage2_num/`)

`stage2_num/dn02_kernel_daemon.dec` compiles directly to a standalone static libc-free Linux `x86_64` `ELF64` binary via the canonical pure-`num` self-hosted `dec` compiler in `rpoyau/aod` (`$AOD_ROOT/dec/src/dec.dec`, verified to `SHA256(stage2) == SHA256(stage3)` by `$AOD_ROOT/dec/bootstrap.sh` from the external Stage-0 seed pinned in `$AOD_ROOT/dec/BOOTSTRAP_SEED.json` and recorded under `stage2_selfhost_num` in [COMPATIBILITY.json](COMPATIBILITY.json)) with zero Rust runtime, zero LLVM, and zero lower numeric primitives:

```sh
"$AOD_ROOT/dec/bootstrap.sh" /tmp/dec-seed-linux-x86_64 "$AOD_ROOT/_build/bin/dec"
AOD_DEC_BIN="$AOD_ROOT/_build/bin/dec" ./stage2_num/build_stage2.sh "$AOD_ROOT" target/stage2_dn02_kernel
AOD_ROOT="$AOD_ROOT" AOD_DEC_BIN="$AOD_ROOT/_build/bin/dec" AOD_KERNEL_BIN="$PWD/target/stage2_dn02_kernel" \
  PYTHONPATH="$PWD" pytest -v tests/test_packed.py tests/test_stage2_af_unix.py tests/test_tiers_and_teacher.py
```

`stage2_num/dn02_kernel_daemon.dec` implements the universal `OperativeNet` (`S_k^+ = (X_k, M_k^C, R_k)`) over framed `DN02` streams (`stdio` capability pipes and `AF_UNIX` sockets, verified in `tests/test_stage2_af_unix.py` alongside `dec_fmt check` and `dec_audit ... strict_num`) with **zero domain or game rules**:

1. **Factorized state (`OperativeNet`, Main §8):** `PresentCoords` (`X_k`, `P_now(S_k^+) = X_k`), `ClosureMemory` (`M_k^C`, admitted contact prefixes, issued action lineage, and bounded outer-closure windows), and `RetainedRelation` (`R_k: [RetainedRelation]` with physical structural removal `remove_source_relations` and finite-capacity endogenous shedding).
2. **Proprioceptive action-return & outer folding (Manual §00):** Inbound `DuonicBoundaryFrame`s deliver `[DuonicPulse]` sensor contacts, an `admissible` motor hinge mask, certified return traversals `y` on the previously issued `action_id` (`r_a = y - u`, strictly enforcing `issue_cut < cut`), and optional `outer_close` window closure (`eq:awareness-carriage`).
3. **Mindfulness & Operative Self (`DuonicMotorFrame`):** Evaluates rational awareness response with optional reflexive query `q_k = -J_k` (`eq:mindfulness-stability`), computes `actual`, `removed` (`R = ∅`), and `restored` motor choices, and performs per-source structural removal `R_k \ R_{k,i}` to emit the active `operative_sources` set (`I_k^op`) and `SELF` / `BETWEEN` / `NOT-SELF` / `Null` role classification on every cut.

## Run `NOT-SELF` Python Plants and Tiered Store Stack (`aodnet/`)

The six Python modules under `aodnet/games/` (`bounce`, `ballistic`, `blackjack`, `maze_nav`, `rotation`, `rotation_id`) are pure `NOT-SELF` environments speaking length-prefixed `DN02` binary frames to `stage2_num/dn02_kernel_daemon.dec` via `aodnet.bus.OperativeBusSession` over framed capability streams or `AF_UNIX` sockets (zero IEEE-754 floats, zero `random`, zero external Python packages):

```sh
AOD_ROOT="$AOD_ROOT" AOD_DEC_BIN="$AOD_ROOT/_build/bin/dec" python3 -m aodnet.games.bounce
AOD_ROOT="$AOD_ROOT" AOD_DEC_BIN="$AOD_ROOT/_build/bin/dec" python3 -m aodnet.games.rotation_id
AOD_ROOT="$AOD_ROOT" AOD_DEC_BIN="$AOD_ROOT/_build/bin/dec" pytest -v tests/test_packed.py tests/test_stage2_af_unix.py
```

The pure-stdlib host package under `aodnet/` also provides exact zero-float wire codecs, tiered route storage, and curriculum tooling verified in `tests/test_packed.py` and `tests/test_tiers_and_teacher.py`:

- **Exact balanced-ternary & `DN02` codecs (`aodnet/packed.py`, `aodnet/bus.py`):** Encodes 2-bit balanced trit streams, 8-byte 32-lane Trit-Boxed integers, canonical `[num][11][den]` compact/spilled exact ratios (rejecting IEEE-754 floats at the boundary), and `DN02` init/boundary/motor frames over `OperativeBusSession`.
- **Exact zero-float CPU + GPU + Ternary SSD route tiers (`aodnet/tiers.py`, `aodnet/t3store.py`):** Pairs exact `torch.int64` GPU/CPU slab scoring (`GpuExactIntSlab`, zero floats) with the zero-omitting balanced-ternary 3-way compressed radix trie (`TernaryBranchStore` `.t3b`, direct `mmap` single-walk prefix hydration, `~10–14 B/route` with optional deterministic cut-indexed `--ssd-cap` eviction) and `SsdRouteStore` (`.sqlite`).
- **Grounded curriculum & opt-in `NOT-SELF` search proxy (`aodnet/curriculum.py`, `aodnet/search_proxy.py`, `aodnet/teacher.py`):** Streams kindergarten reading books + game rules (`curriculum`), plain text (`corpus`), JSONL (`jsonl`), HuggingFace GPT-1 (`gpt1-hf`), and an opt-in external search proxy (`--google-cse`, `--search-proxy-url`, or `--offline-search`) triggered strictly on `"?"` refusal under `source 5`.

---

## Historical Pre-Split v4/v5 Qualification Record

> **Archival Note:** The sections below document the preserved pre-split `rpoyau/aod-dec` `v4/net-duonic-io` (`aodc`, `aod-rt`, `$AOD_DEC/stdlib`) qualification surfaces (`kernel/daemon.dec`, `plants/*.dec`, `game/`, `marie/`, `lcx/`, `boards/`, `session.dec`, `kernel/unified*.dec`, and `chess_phases.dec`) recorded in the historical `aod_dec`, `aod_net`, `backends_verified`, and `qualification_evidence` blocks of [COMPATIBILITY.json](COMPATIBILITY.json) prior to isolating `rpoyau/aod-dec` as the external Stage-0 bootstrap seed (`f8a01dd`) and consolidating the canonical pure-`num` self-hosted `dec` compiler inside `rpoyau/aod` (`stage2_selfhost_num` in [COMPATIBILITY.json](COMPATIBILITY.json)). Active `DN02` builds and `aodnet.bus.OperativeBusSession` target `stage2_num/dn02_kernel_daemon.dec` via `$AOD_ROOT/dec/` as documented above.

### Legacy `v4/net-duonic-io` `aodc` Daemon & Standalone `.dec` Plants (`kernel/daemon.dec`, `plants/*.dec`)

Against a historical `rpoyau/aod-dec` `v4/net-duonic-io` checkout (`5b77a72c` in [COMPATIBILITY.json](COMPATIBILITY.json)):

```sh
cargo build --manifest-path "$AOD_DEC_V4/Cargo.toml" --locked --offline --release -p aod-rt -p aodc
AODC="$AOD_DEC_V4/target/release/aodc"
./net-host/build-kernel.sh "$AOD_DEC_V4" /tmp/aod-v4-kernel
"$AODC" run --fuel 50000000 --stdlib "$AOD_DEC_V4/stdlib" plants/bounce.dec
"$AODC" jit -O2 --fuel 50000000 --stdlib "$AOD_DEC_V4/stdlib" plants/maze.dec
node tests/duonic-motors.mjs "$AODC" "$AOD_DEC_V4/stdlib"
```

Five standalone Pure-Wave `.dec` plants under `plants/` (`bounce.dec`, `ballistic.dec`, `chiral_rotor.dec`, `threshold.dec`, `maze.dec`) and `plants/bus_multi_plant.dec` (driving multiple distinct plants sequentially against a single historical TCP `kernel/daemon.dec`, wrapping `stdlib::aod::net::OperativeNet` up to `65,535` `DN02` relations and optional `DN03` 64-bit capacity negotiation) were qualified identically across Exact VM, serialized IR (`aodc compile` → `aodc exec`), ORC LLJIT `-O2`, and container-sandboxed AOT `-O2`.

### Tic-Tac-Toe (`game/`)

`game/board.dec` (`NOT-SELF`) holds 3 × 3 board geometry, winning-line checks, and legal-square masks, while `ContactLearner` in `game/net.dec` and `RoutedNet` in `game/routed.dec` (`SELF`) use plain structs and `ShardIntTable` (zero `map[...]` syntactic sugar) to run:

- **Selectable routing modes** (`configure flat|pair|recursive <span 1..9> <cap> compat|homeostatic`):
  - Default `flat` + `compat` preserves the original 74-integer `status` response and 128-game trace (`5627c498...`) byte-for-byte.
  - Independent `pair` (`span = 2`) allocates its own length-2 bank without higher-order routes competing for its slots.
  - `recursive` (`span = 2..9`) forms higher-order routes over retained prefixes up to `cap` (`1..262,144+` via `ShardIntTable`), with separate `compat` (exact R03 cross-return replay) and `homeostatic` (win/loss homeostasis around setpoint `balance = 0`, satiety tapering on consecutive wins, intensifying deficit urgency on consecutive losses, closure overload fatigue, and endogenous voluntary `rest` retaining 100% of learned routes) policies.
- **Passive inspection & causal tracing:** `peek`, `peek_inspect`, `route_inspect` (versioned 56-int schema v2), `route_graph_page`, `route_get`, `probe_route`, `probe_contact`, `probe_contact_horizon`, `probe_bank`, `probe_eligibility`, `rest_probe`, `rest`, `eval_path`, `play_game`, and `play_game_next`.

```sh
"$AODC" run --fuel 30000000 --stdlib "$AOD_DEC_V4/stdlib" game/self_play.dec
./net-host/build.sh "$AOD_DEC_V4" /tmp/aod-net tic-tac-toe
./net-host/build-session.sh "$AOD_DEC_V4" /tmp/aod-session
node tests/routed-ttt.mjs /tmp/aod-net /tmp/aod-session
```

Enter `move`, `play 4`, `peek 4`, `status`, `configure ...`, `route_inspect`, `rest_probe 1`, `rest 1`, `next`, or `quit`. See [tests/README.md](tests/README.md) for the 74-integer status format, 56-integer route inspection schema, and `--full-131072` native qualification runner.

### Hot Mary and Two-Door Crossing (`marie/`)

The Marie game (`marie/net.dec`, `marie/gate.dec`, `marie/daemon.dec`) learns named 10 × 10 thermal fields (`marie/fixtures/fields.t2`, two balanced trits / four bits per cell), identifies boards from partial panels, recalls cells without touching, and selects doorways. See [marie/README.md](marie/README.md), `python3 tests/thermal_fields.py`, and `node tests/thermal_fields.mjs` to verify all 500 packed thermal cells.

### Language Cortex (`LCX`) Speech Grounding Across Games (`lcx/`)

`lcx/cortex.dec` couples a 100-contact task `OperativeNet` (`admissible: [bool; 100]` spanning 100-tile Hot Mary, 2-door crossings, and 9-square Tic-Tac-Toe without resetting) with an unprivileged 6-slot lexical `OperativeNet` (`0: SILENCE, 1: me, 2: partner, 3: unknown, 4: matched, 5: slipped`).

1. **Pre-execution intention vs. post-execution motor slip:** `lcx_propose_move` commits an `IssuedAction` in $M^C$ and emits a pre-action utterance (`WHO_INTENDED` + `intended_locus`) *before* `NOT-SELF` resolves the move. `lcx_observe_transition` checks `ancestor_action_id` against $M^C$ (rejecting disconnected impostors) and records both `intended_locus` and `realized_locus`, distinguishing intended landing (`matched`) from motor slip (`slipped`).
2. **Cross-game grounding of `"me"`:** Teaching `"me"` first during Hot Mary play binds agency (`WHO_CHOSE`, source `101`) to $M^C$ efference ancestry and sensation (`WHO_FELT`, source `201`) to admitted `BETWEEN` somatic contact—never to board coordinates or external player IDs. Carrying the same live `LcxAgent` into Tic-Tac-Toe with zero speech teaching preserves `"me"` vs. `"partner"` across renamed seats, held-out squares, and motor slips, while surgical removal (`remove_source 101` / `201`) and exact restoration (`restore_source`) isolate each operative relation independently.

```sh
"$AODC" run --fuel 150000000 --stdlib "$AOD_DEC_V4/stdlib" lcx/transfer.dec
./net-host/build-lcx.sh "$AOD_DEC_V4" /tmp/aod-lcx
node tests/speech-grounding.mjs /tmp/aod-lcx /tmp/aod-speech-grounding
```

### Multi-Stage Compositional Tutor and Chess & Checkers (`lcx/phrase.dec`, `boards/`, `session.dec`)

`session.dec` composes unmodified `marie/` (`Hot Mary`), `game/` (`Tic-Tac-Toe`), `lcx/phrase.dec` (`PhraseCortex`), and `boards/{frame,motor}.dec` (`BoardFrame`, `MoveMemory`) into a single Pure-Wave `.dec` binary via Plan 9 `namespace` `bind` mounts, using only plain flat `struct`s, slices, and sorted `KeyIndex` binary search (zero `map[...]` sugar):

1. **Compositional multi-word `PhraseCortex` (`lcx/phrase.dec`):** Stores plain `PhraseEntry` structs indexed by `KeyIndex` with oldest-event shedding, derives agency from `ClosureMemory` ($M_k^C$) `IssuedAction` ancestry (`efference_matched`), and supports both `AdditiveBag` (`57/99` on Stages 1–3 and `0/10 → 9/10` on rule quizzes) and `PromptScoped` question-scoped conjunctions (`99/99` on Stages 1–3, withheld `"you left"`, relocated + 1-pixel-noisy `arch`/`cross`, `"?"` on `"What is sealed in the box?"`, and `0/10 → 10/10` on unseen rule quizzes).
2. **64-square side-relative `BoardFrame` & `MoveMemory` (`boards/frame.dec`, `boards/motor.dec`):** Validates 8-rank boards, records watched (`+1t`) and unchosen contrast (`-1t`) legal moves via `measure_cross_return` in an `IntTable` (`KeyIndex` + `[int]`) across `watch` (`144` moves, `257` occupied addresses), `contrast` (`144` + `106` moves, `329` occupied addresses, `2/4` unseen mate-in-1 after Chess, `2/3` Checkers demonstrator choices), `no-watch` (`0` moves), and game-scoped `contrast-scoped` / `contrast-reverse`.

```sh
./net-host/build-session.sh "$AOD_DEC_V4" /tmp/aod-session
node tests/live-tutor.mjs /tmp/aod-session --verify-all
node tests/watch-chess-checkers.mjs lesson chess
node tests/watch-chess-checkers.mjs /tmp/aod-session watch
node tests/watch-chess-checkers.mjs /tmp/aod-session contrast
node tests/watch-chess-checkers.mjs /tmp/aod-session --verify-all
```

### Sparse Routed Language Stream & Unified Session (`session.dec`, `lcx/stream.dec`)

`lcx/stream.dec` (`TokenStreamNet`) runs both standalone (`lcx/stream_daemon.dec`) and mounted inside `session.dec` alongside Hot Mary, Tic-Tac-Toe, `PhraseCortex`, and Chess & Checkers:

- **Sparse active-candidate routing (`ShardIntTable` + 2-level paged `BucketStore`):** Scales past GPT-1's `40,478` token IDs by scoring only observed continuations per active prefix (`span = 1..8`), returning `-1` (`"?"`) rather than guessing whenever no route clears positive margin.
- **Per-source provenance, homeostatic drive, & consolidation rest:** Tracks channels (`1 = gpt1_teacher`, `2 = live_user`, `3 = kindergarten_books / corpus`, `4 = live_gameplay`, `5 = search_proxy`, `6 = game_rules`) with passive `probe_source` / `probe_route`, physical `remove_source` / `restore_source`, and `rest_consolidate`.

```sh
./net-host/build-stream.sh "$AOD_DEC_V4" /tmp/aod-stream
./net-host/build-session.sh "$AOD_DEC_V4" /tmp/aod-session
node tests/gpt1-teacher-stream.mjs /tmp/aod-stream /tmp/gpt1-stream.json
AOD_STREAM_BIN=/tmp/aod-stream PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_tiers_and_teacher.py -v
AOD_SESSION_BIN=/tmp/aod-session PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_unified_session_cap.py -v
python3 -m aodnet.teacher --session-mode --bin /tmp/aod-session --ssd /tmp/aod.t3b --vocab /tmp/vocab.json curriculum
python3 -m aodnet.teacher --session-mode --bin /tmp/aod-session --ssd /tmp/aod.t3b --vocab /tmp/vocab.json ask "in chess the knight"
```

### Unified v5 `SELF` Engine with Respooling (`Fold↑`) & Surprise Unspooling (`Expose↓`) (`kernel/unified.dec`, `kernel/unified_daemon.dec`, `aodnet/unified.py`)

`kernel/unified.dec` and `kernel/unified_daemon.dec` record the v5 multi-port respooling/unspooling engine (`A0–A17`, `B0 × B0 → B1 .. B16`, `FoldIndex` / `TriggerBucketStore` up to `MAX_FOLD_CAP = 262,144`, `/net/bus` `metrics` / `sadar_window` / `sadar_coverage` / `frg_decompose`, `kernel/sadar_chain_trace.dec`, `.t3b` v2 continuation checkpoints, and `boards/chess_fide.dec` / `chess_phases.dec` `122/124` unseen FIDE phase recognition + buried-text recall):

```sh
./net-host/build-unified.sh "$AOD_DEC_V4" /tmp/aod-unified
"$AODC" build -O2 --stdlib "$AOD_DEC_V4/stdlib" chess_phases.dec -o /tmp/chess_phases.elf && /tmp/chess_phases.elf --fuel 150000000
PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_unified_v5_respool.py -v
PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_chess_phases_buried_text.py -v
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b --fold-cap 65536 ingest-text --buried-chess --passes 1
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b --fold-cap 65536 watch-chess --builtin --passes 2 --stride 4 --train-moves
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b inspect-fen --recall-rule --counterfactuals \
  "r1bqk2r/ppp2ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 5"
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b eval-chess
```
