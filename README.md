# AΩD-Net

`aod-net` couples external `NOT-SELF` environments and physical plants to D.E.C. (`aod-dec` v4) across Plan 9 capability stream mounts (`/net/bus`) using duonic sensor currents and admissible motor control.

## Build `aodc` and the universal `SELF` kernel daemon

Use the matched `aod-dec` v4 checkout (`v4/net-duonic-io`) pinned in [COMPATIBILITY.json](COMPATIBILITY.json). From the root of this checkout, set `AOD_DEC` to its absolute source directory.

```sh
cargo build --manifest-path "$AOD_DEC/Cargo.toml" --locked --offline --release -p aod-rt -p aodc
AODC="$AOD_DEC/target/release/aodc"
./net-host/build-kernel.sh "$AOD_DEC" /tmp/aod-kernel
```

`kernel/daemon.dec` wraps `stdlib::aod::net::OperativeNet` (`S_k^+ = (X_k, M_k^C, R_k)`) over `/net/bus` using binary `DN02` frames (byte-compatible up to `65,535` relations, with checked diagnostics past `65,535` and optional versioned `DN03` 64-bit capacity negotiation in `stdlib::aod::net`). It contains **zero domain or game rules**:

1. **Factorized state (`OperativeNet`, Main §8):** `PresentCoords` (`X_k`, `P_now(S_k^+) = X_k`), `ClosureMemory` (`M_k^C`, admitted contact prefixes, issued action lineage, and bounded outer-closure windows), and `RetainedRelation` (`R_k: [RetainedRelation]` indexed by size-derived `KeyIndex` / partitioned `ShardIntTable` past `65,535` keys, with physical structural removal `remove_source_relations` and finite-capacity endogenous shedding).
2. **Proprioceptive action-return & outer folding (Manual §00):** Inbound `DuonicBoundaryFrame`s deliver `[DuonicPulse]` sensor contacts, an `admissible: [bool]` motor hinge mask, certified return traversals `y` on the previously issued `action_id` (`r_a = y - u`, strictly enforcing `issue_cut < cut`), and optional `outer_close` window closure (`eq:awareness-carriage`).
3. **Mindfulness & Operative Self (`DuonicMotorFrame`):** Evaluates rational awareness response with optional reflexive query `q_k = -J_k` (`eq:mindfulness-stability`), computes `actual`, `removed` (`R = ∅`), and `restored` motor choices, and performs per-source structural removal `R_k \ R_{k,i}` to emit the active `operative_sources` set (`I_k^op`) and `SELF` / `BETWEEN` / `NOT-SELF` / `Null` role classification on every cut.

## Run `NOT-SELF` plants against the universal kernel

Five standalone Pure-Wave `.dec` plants under `plants/` (`bounce.dec`, `ballistic.dec`, `chiral_rotor.dec`, `threshold.dec`, `maze.dec`) and `plants/bus_multi_plant.dec` (driving multiple distinct plants sequentially against a single live TCP `kernel/daemon.dec`) run identically across Exact VM, serialized IR (`aodc compile` → `aodc exec`), ORC LLJIT `-O2`, and standalone container-sandboxed AOT `-O2`:

```sh
"$AODC" run --fuel 50000000 --stdlib "$AOD_DEC/stdlib" plants/bounce.dec
"$AODC" jit -O2 --fuel 50000000 --stdlib "$AOD_DEC/stdlib" plants/maze.dec
node tests/duonic-motors.mjs "$AODC" "$AOD_DEC/stdlib"
```

The six Python modules under `aodnet/games/` (`bounce`, `ballistic`, `blackjack`, `maze_nav`, `rotation`, `rotation_id`) are pure `NOT-SELF` environments speaking length-prefixed `DN02` binary frames to `kernel/daemon.dec` via `aodnet.bus.OperativeBusSession` (zero IEEE-754 floats, zero `random`, zero external Python packages):

```sh
AOD_KERNEL_BIN=/tmp/aod-kernel python3 -m aodnet.games.bounce
AOD_KERNEL_BIN=/tmp/aod-kernel python3 -m aodnet.games.rotation_id
```

## Tic-Tac-Toe (`game/`)

`game/board.dec` (`NOT-SELF`) holds 3 × 3 board geometry, winning-line checks, and legal-square masks, while `ContactLearner` in `game/net.dec` and `RoutedNet` in `game/routed.dec` (`SELF`) use plain structs and `ShardIntTable` (zero `map[...]` syntactic sugar) to run:

- **Selectable routing modes** (`configure flat|pair|recursive <span 1..9> <cap> compat|homeostatic`):
  - Default `flat` + `compat` preserves the original 74-integer `status` response and 128-game trace (`5627c498...`) byte-for-byte.
  - Independent `pair` (`span = 2`) allocates its own length-2 bank without higher-order routes competing for its slots.
  - `recursive` (`span = 2..9`) forms higher-order routes over retained prefixes up to `cap` (`1..262,144+` via `ShardIntTable`), with separate `compat` (exact R03 cross-return replay) and `homeostatic` (win/loss homeostasis around setpoint `balance = 0`, satiety tapering on consecutive wins, intensifying deficit urgency on consecutive losses, closure overload fatigue, and endogenous voluntary `rest` retaining 100% of learned routes) policies.
- **Passive inspection & causal tracing:** `peek`, `peek_inspect`, `route_inspect` (versioned 56-int schema v2), `route_graph_page`, `route_get`, `probe_route`, `probe_contact`, `probe_contact_horizon`, `probe_bank`, `probe_eligibility`, `rest_probe`, `rest`, `eval_path`, `play_game`, and `play_game_next`.

```sh
"$AODC" run --fuel 30000000 --stdlib "$AOD_DEC/stdlib" game/self_play.dec
./net-host/build.sh "$AOD_DEC" /tmp/aod-net tic-tac-toe
./net-host/build-session.sh "$AOD_DEC" /tmp/aod-session
node tests/routed-ttt.mjs /tmp/aod-net /tmp/aod-session
```

Enter `move`, `play 4`, `peek 4`, `status`, `configure ...`, `route_inspect`, `rest_probe 1`, `rest 1`, `next`, or `quit`. See [tests/README.md](tests/README.md) for the 74-integer status format, 56-integer route inspection schema, and `--full-131072` native qualification runner.

## Hot Mary and two-door crossing (`marie/`)

The Marie game (`marie/net.dec`, `marie/gate.dec`, `marie/daemon.dec`) learns named 10 × 10 thermal fields (`marie/fixtures/fields.t2`, two balanced trits / four bits per cell), identifies boards from partial panels, recalls cells without touching, and selects doorways. Start a session using [marie/README.md](marie/README.md), and run `python3 tests/thermal_fields.py` and `node tests/thermal_fields.mjs` to verify all 500 packed thermal cells.

## Language Cortex (`LCX`) speech grounding across games (`lcx/`)

`lcx/cortex.dec` couples a 100-contact task `OperativeNet` (`admissible: [bool; 100]` spanning 100-tile Hot Mary, 2-door crossings, and 9-square Tic-Tac-Toe without resetting) with an unprivileged 6-slot lexical `OperativeNet` (`0: SILENCE, 1: me, 2: partner, 3: unknown, 4: matched, 5: slipped`).

1. **Pre-execution intention vs. post-execution motor slip:** `lcx_propose_move` commits an `IssuedAction` in $M^C$ and emits a pre-action utterance (`WHO_INTENDED` + `intended_locus`) *before* `NOT-SELF` resolves the move. `lcx_observe_transition` checks `ancestor_action_id` against $M^C$ (rejecting disconnected impostors) and records both `intended_locus` and `realized_locus`, distinguishing intended landing (`matched`) from motor slip (`slipped`).
2. **Cross-game grounding of `"me"`:** Teaching `"me"` first during Hot Mary play binds agency (`WHO_CHOSE`, source `101`) to $M^C$ efference ancestry and sensation (`WHO_FELT`, source `201`) to admitted `BETWEEN` somatic contact—never to board coordinates or external player IDs. Carrying the same live `LcxAgent` into Tic-Tac-Toe with zero speech teaching preserves `"me"` vs. `"partner"` across renamed seats, held-out squares, and motor slips, while surgical removal (`remove_source 101` / `201`) and exact restoration (`restore_source`) isolate each operative relation independently.

```sh
"$AODC" run --fuel 150000000 --stdlib "$AOD_DEC/stdlib" lcx/transfer.dec
./net-host/build-lcx.sh "$AOD_DEC" /tmp/aod-lcx
node tests/speech-grounding.mjs /tmp/aod-lcx /tmp/aod-speech-grounding
```

## Multi-Stage Compositional Tutor and Chess & Checkers (`lcx/phrase.dec`, `boards/`, `session.dec`)

`session.dec` composes unmodified `marie/` (`Hot Mary`), `game/` (`Tic-Tac-Toe`), `lcx/phrase.dec` (`PhraseCortex`), and `boards/{frame,motor}.dec` (`BoardFrame`, `MoveMemory`) into a single Pure-Wave `.dec` binary via Plan 9 `namespace` `bind` mounts, using only plain flat `struct`s, slices, and sorted `KeyIndex` binary search (zero `map[...]` sugar):

1. **Compositional multi-word `PhraseCortex` (`lcx/phrase.dec`):** Stores plain `PhraseEntry` structs indexed by `KeyIndex` with oldest-event shedding, derives agency from `ClosureMemory` ($M_k^C$) `IssuedAction` ancestry (`efference_matched`), and supports both `AdditiveBag` (`REPORT.md` / `GUIDE.md` mode: `57/99` on Stages 1–3 and `0/10 → 9/10` on rule quizzes) and `PromptScoped` question-scoped conjunctions (`99/99` on Stages 1–3, withheld `"you left"`, relocated + 1-pixel-noisy `arch`/`cross`, `"?"` on `"What is sealed in the box?"`, and `0/10 → 10/10` on unseen rule quizzes).
2. **64-square side-relative `BoardFrame` & `MoveMemory` (`boards/frame.dec`, `boards/motor.dec`):** Validates 8-rank boards, records watched (`+1t`) and unchosen contrast (`-1t`) legal moves via `measure_cross_return` in an `IntTable` (`KeyIndex` + `[int]`) across `watch` (`144` moves, `257` occupied addresses), `contrast` (`144` + `106` moves, `329` occupied addresses, `2/4` unseen mate-in-1 after Chess, `2/3` Checkers demonstrator choices), `no-watch` (`0` moves), and game-scoped `contrast-scoped` / `contrast-reverse` (preventing Pawn/Man and King slot collisions across Chess and Checkers and steering `3/3` `"knight"` / `"queen"` / `"king"` guided turns).

```sh
./net-host/build-session.sh "$AOD_DEC" /tmp/aod-session
node tests/live-tutor.mjs /tmp/aod-session --verify-all
node tests/watch-chess-checkers.mjs lesson chess
node tests/watch-chess-checkers.mjs /tmp/aod-session watch
node tests/watch-chess-checkers.mjs /tmp/aod-session contrast
node tests/watch-chess-checkers.mjs /tmp/aod-session --verify-all
```

## Sparse Routed Language Stream, Unified Games + Curriculum, Ternary SSD Store, & Optional Search Proxy (`session.dec`, `lcx/stream.dec`, `aodnet/{t3store,tiers,curriculum,search_proxy,teacher}.py`)

`lcx/stream.dec` (`TokenStreamNet`) runs both standalone (`lcx/stream_daemon.dec`) and mounted directly inside unified `session.dec` alongside Hot Mary, Tic-Tac-Toe, `PhraseCortex`, and Chess & Checkers so the net keeps playing games while learning language without floating-point neural weights entering `SELF`:

- **Sparse active-candidate routing (`ShardIntTable` + 2-level paged `BucketStore`):** Scales past GPT-1's `40,478` token IDs by scoring only observed continuations per active prefix (`span = 1..8`), returning `-1` (`"?"`) rather than guessing whenever no route clears positive margin.
- **Per-source provenance & surgical causal isolation:** Tracks every channel separately (`1 = gpt1_teacher`, `2 = live_user`, `3 = kindergarten_books / corpus`, `4 = live_gameplay`, `5 = search_proxy`, `6 = game_rules`), supporting passive `probe_source` / `probe_route` and physical `remove_source` / `restore_source`.
- **Homeostatic drive & consolidation rest:** Prediction surprises intensify write drive (`+2 → +5`), accurate hits taper drive toward satiety (`+1`), and `rest_consolidate` relieves burden/deficit while pruning zero-weight cancelled candidates.
- **Exact zero-float, cut-indexed CPU + GPU + Ternary SSD tiers (`aodnet/tiers.py`, `aodnet/t3store.py`):**
  1. **CPU / RAM:** Live compiled Pure-Wave `.dec` organ (`aod-net-stream` or unified `aod-session` via `--session-mode`) over `/net/bus`.
  2. **GPU (`GpuExactIntSlab`):** Uses exact `torch.int64` CUDA/MPS scoring when a GPU is present (zero floats), falling back to a bit-identical CPU `int64` slab.
  3. **SSD (`TernaryBranchStore` `.t3b` & `SsdRouteStore` `.sqlite`):** Zero-omitting balanced-ternary 3-way compressed radix trie (`.t3b`, direct `mmap` single-walk prefix hydration, `~10–14 B/route` — `5x–11x` smaller than SQLite!) storing both language and game organ routes with optional deterministic cut-indexed `--ssd-cap` eviction.
- **Grounded curriculum & optional `NOT-SELF` search proxy (`aodnet/curriculum.py`, `aodnet/search_proxy.py`, `aodnet/teacher.py`):** Supports built-in kindergarten reading books + game instructions (`curriculum`), plain text (`corpus`), JSONL transcripts (`jsonl`), live HuggingFace GPT-1 (`gpt1-hf`), and an strictly opt-in external search proxy (`--google-cse` via official Google CSE JSON API, `--search-proxy-url`, or `--offline-search`) triggered **only** on `"?"` refusal under `source 5`.

```sh
./net-host/build-stream.sh "$AOD_DEC" /tmp/aod-stream
./net-host/build-session.sh "$AOD_DEC" /tmp/aod-session
node tests/gpt1-teacher-stream.mjs /tmp/aod-stream /tmp/gpt1-stream.json
AOD_STREAM_BIN=/tmp/aod-stream PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_tiers_and_teacher.py -v
AOD_SESSION_BIN=/tmp/aod-session PYTHONPATH=. python3 -B -m unittest discover -s tests -p test_unified_session_cap.py -v
# Unified session CLI with .t3b Ternary Branching Store + kindergarten books & game rules:
python3 -m aodnet.teacher --session-mode --bin /tmp/aod-session --ssd /tmp/aod.t3b --vocab /tmp/vocab.json curriculum
python3 -m aodnet.teacher --session-mode --bin /tmp/aod-session --ssd /tmp/aod.t3b --vocab /tmp/vocab.json ask "in chess the knight"
```

## Unified Pure-Wave `SELF` Engine with Respooling (`Fold↑`) & Surprise Unspooling (`Expose↓`) (`kernel/unified.dec`, `kernel/unified_daemon.dec`, `aodnet/unified.py`)

`kernel/unified.dec` and `kernel/unified_daemon.dec` replace hardwired game/language organ splits with **one domain-agnostic Pure-Wave `.dec` `SELF`** speaking over `/net/bus` to pure external `NOT-SELF` sensor/actuator ports (`Hot Mary` 2-axis thermal gradients, `Tic-Tac-Toe`, pairwise-bracket `Chess` & `Checkers`, `1D` lag-return plant, kindergarten/rule books, and optional curiosity-triggered search proxy):

- **Zero domain rules or cross-organ gain tuning inside `SELF`:** `SELF` only sees `(port_id, contact_id)` contacts in its bounded `M^C` window (`32` events), selects an admissible action, and closes proprioceptive tickets via `return(action_id, readout_y, outcome ∈ {-1t, 0t, +1t})` (`A11–A12`), binding realized motor slips (`readout_y != chosen_action`) to both realized-action attribution and homeostatic burden.
- **Canonical `A7`/`A9`/`A15–A16` invariants:** Per-port `ShardIntTable` route banks preserve cancelling `+w / -w` deltas (`A9`, surviving `rest_consolidate` and `.t3b` cold restart), toggle port availability without erasing routes (`A7`, while blocking new B0 writes and fold learning on inactive ports so disabled ports learn `0` folds and cause `0` shift on restoration), and couple homeostatic burden to `stdlib::aod::sectors::awareness_mindfulness_eval` (`A15–A16`).
- **Strict Binary-Octave Contact Fusion (`B0 × B0 → B1`) & Upward Chain Fusion (`B_r × B_r → B_{r+1}`, up to `B16`) with Top-Down Surprise Unspooling (`Exoshedding → Expose↓`) & O(1) Indexed Scaling (`FoldIndex` / `TriggerBucketStore`):** Every fold offer requires at least two distinct eligible inner witnesses from the immediately preceding rung (`B0` contacts for `B1`; active non-removed `B_{r-1}` folds for `B_r`, rejecting same-scale impostors `R04-NEW-041`, rung skips, and duplicate witnesses) and a distinct later commitment cut (`cut > last_commit_cut`; same-cut repeats are idempotent). Losing votes peel from the outermost voting octave downward (`B_r → B_{r-1} → ... → B0`), preserving inner cells intact. `FoldIndex` pairs an O(1) signature index (`ShardIntTable`), a 2-level paged `TriggerBucketStore` inverted trigger index (`O(|window| + |matched|)` fold matching), O(1) direct `fold_id - FOLD_ID_BASE` lookup, and cached per-scale active counts / total `bip` counts with configurable `fold_cap` (`DEFAULT_FOLD_CAP = 4096` for Gate 1–6 / R01 compatibility, scalable up to `MAX_FOLD_CAP = 262,144` via `make_unified_net_sized`, 9-arg `configure`, or `set_fold_cap`, and defaulting to `65,536` in `kernel/unified_daemon.dec` and `aodnet.unified_cli`).
- **Native Tesseract & Fractal-Octave Metrics (`/net/bus` `metrics`):** Reports exact zero-float `tesseract_total_cells` (`b0_cells + fused_cells_active`), 16-vertex `Q_4` chart count (`q4_tesseract_units`), base-8 octal fractal coordinate span (`00_8 -> ..._8`, `octal_digit_span`, `occupied_octaves`, `max_active_octave`), `contact_fusions`, `chain_fusions`, and the full per-rung `B0..B_max` histogram.
- **Passive Cut-Indexed SADAR Boundary Window, Coverage, Joint-Port Score Decomposition & REOS Sweeps (`/net/bus` `sadar_window <width>`, `sadar_coverage <width>`, `frg_decompose <port_a> <port_b> <action>`, `compute_reos_price`):** Evaluates the half-open cut interval `(window_start, window_end]` (`window_end = cut`, aging out stale returns strictly by cut and reporting exact `256`-entry ring truncation and emitted surplus with recipient admission unobserved) strictly outside decision/export paths (so toggling tracing and passive queries leaves `.t3b` checkpoints 100% byte-identical), counts true reference `bip` reclosures strictly past fold creation (`max(0, closures - 1)`), decomposes two-port `joint - T0` score excess cleanly while keeping the directed-return question open until interrupting a traced return changes a later pairing and restoring it recovers that pairing, and computes scope-matched exact `fractions.Fraction` densities (`rho_b0 <= 1`, `rho_cell <= 1`, `rho_q4`, cut-normalized `rho_flux`, `rho_trans`, `rho_bip`, `rho_shed`, plus per-return `rho_flux_per_return`, `rho_trans_per_return`) and discrete REOS shadow prices (`lambda_a = -Delta rho / Delta R^(a)`).
- **Standalone Native Single-Lineage Chain Trace (`kernel/sadar_chain_trace.dec` & `tests/verify-sadar-backends.mjs`):** Deterministic native witness tracing one B4 fold lineage (`900029`) through parent exclusion/restoration (cuts `176 → 187 → 198`), two-port score excess (`406` at cut `242`), motor flip (`88 → 77 → 88` at cut `252`), top-down surprise exposure (emitted `surplus = 2` at cut `253`, recipient admission unobserved), and reclosure (cut `275`), alongside 8 counterfactual slot-`900029` reuse runs, a pure maintenance-step (`rest`) cadence sweep across lags `8, 9, 32, 40` (preserving all 9 sensory contacts), and a disabled-port (`port 99`) regression — verified independently across VM, serialized IR, JIT `-O2`, AOT `-O2`, Stage 2, and Stage 3 alongside the original 638-byte R01 witness (`tests/fixtures/SADAR_Chain_Witness.dec`).
- **Full Continuation `.t3b` v2 Checkpoints & Exact-`int64` GPU Parity (`aodnet/t3store.py`, `aodnet/unified.py`):** Persists resident `B0` tries in exact `alloc_order` (preserving FIFO eviction order and zero-weight resident routes), port flags, multi-octave `B1..B16` folds with `last_commit_cut`, active sensory window, pending proprioceptive ticket & `next_action_id`, retained `sadar_ring`, and complete homeostatic counters so save/reopen reproduces uninterrupted continuation identically alongside CPU `.dec` == GPU `int64` scoring parity.
- **Pure-Wave `aod-dec` Chess Phase Recognition from Watched FIDE Games, Buried Text Recall, Scaled Fold Capacity & Live Ingest CLI (`boards/chess_fide.dec`, `chess_phases.dec`, `aodnet/chess_curriculum.py`, `aodnet/unified_cli.py`, `tests/test_chess_phases_buried_text.py`):** Streams real Orthodox FIDE games (native `.dec` referee in `boards/chess_fide.dec` and Python host mirror in `aodnet/chess_curriculum.py`, zero floats, zero phase-label or ply leakage) across four orthogonal raw-integer sensor ports (`PORT_CHESS_STRUCTURE=33` non-pawn piece tier, `PORT_CHESS_DEVELOPMENT=32` back-rank development, `PORT_CHESS_BOARD=30` per-FEN placement hash blocking `B0` depth $\ge 2$, and terminal `PORT_CHESS_MATERIAL=31` raw queen count `0/1/2`) alongside multi-paragraph prose burying Opening/Middlegame/Endgame principles past `M^C = 32` (`PORT_BOOK_TEXT=50`). Achieves `122/124` (`98.4%`) on strictly held-out unseen FIDE games (ply-16 early Berlin queen-trade endgame & ply-56 deep King's Indian middlegame, `8/8` counterfactual flips including `edit_remove_queens_only`, `0/66` middlegame collapse under `material_only` ablation, `12/12` Mechanism (b) two-step recall vs. `0/12` Mechanism (a) buried > 32 tokens, `0/12 → 12/12` `PORT_MISLEADING_ADVICE` recovery via `-1t` `Expose↓`, passive SADAR/FRG tracing with `+494`/`+414` cross-port excess and `.t3b` byte-identity, and scaled `4,200`-fold active execution past the legacy `4,096` limit) natively in standalone `chess_phases.dec` (~`9.3s` AOT `-O2`, exact `JIT == AOT`) and via `.t3b` v2 CLI.
- **Interactive Hot Marie Identification Lesson, Independent Post-Hoc Scorer & D.E.C. Qualification (`aodnet/inquiry.py`, `tests/test_inquiry.py`, `QUALIFICATION_R01.json`, `marie/README.md`):** Opt-in voluntary inquiry game (`python3 -m aodnet.unified_cli ... inquiry`) over the unmodified unified daemon (`kernel/unified_daemon.dec`), separating concealed board environment, explicit request-only `ReferenceTutor`, blinded `PublicFrame`, raw-temperature `B1` fold learner (`PORT_INQUIRY_*` `80..88`, zero host-supplied split or equality bits), pure post-decision silent/spoken renderer (`3`-way `.t3b` byte-identity across silent, spoken, and passive-profiled runs), exact finite decision-tree minimum-probe oracle (preserving the `12` optimal vs. `13` 1-step-lookahead counterexample), single-ticket delayed credit contrast (`shaped` vs. `terminal` vs. `neutral`), reversible causal fold attribution (`probe_fold` / `remove_fold` → `restore_fold`), and an independent post-hoc scorer catching all 6 corruption modes (leaked target, unasked clarification, false accuracy claim, unsupported singleton, unnecessary query on decisive clue, and fallback-supplied answers).
- **Controlled Experimental Studies A–E & Orthogonal Computational Profile (`aodnet/inquiry_studies.py`, `tests/test_inquiry_studies.py`):** Opt-in paired controlled studies (`python3 -m aodnet.unified_cli --bin <bin> inquiry-studies --study all`) over the same unmodified unified daemon with explicit scientific disposition tags (`supported`, `counterexample`, `missing_premise`, `not_checked`): (A) unaided exploration with dynamic tile-flip separation (`surprise_guided` `+18` vs. `first_visit_only` `-24` vs. `neutral` `0`) and Author → fresh Pupil guide transfer on `heldout-43` (`authentic 32 > absent 15 > reversed 13`, 100% native `peek`), (B) two-daemon Tutor → fresh Pupil teach-back (`full 18/18` vs. `facts_only 0/18` & `shuffled 0/18` while all arms hold `18/18` informative probes), (C) interactive `ChessInquiryWatcher` pause/fact/fork/resume + controlled transfer (`hot_marie_prior 20/20` shared vs. `0/20` disjoint recoding counterexample, unseen FIDE phase learning curves `0 → 50 → 66/69`, paired TTT `9W/0D/3L`), (D) exact matched-occupancy age/reversal (`b0=10, active_folds=20`, `young` & `neutral_elapsed` flip `2/2` at 12 lessons while `old_reinforced` resists `0/2 → 2/2` at 40 lessons), reversible chain/fold ablations with exact restore, inheritance transfer (immediate + continued learning across full/structure-only/motor-permuted/blank), growth-fork, and capacity sweep (`route_cap ∈ {8, 16, 64, 512}` capturing `refused_inserts=8` saturation and large-cap plateau), (E) `3/4` periodic/shifted/detuned/shuffled playback (`[0,12,24,36,48]` / `[3,15,27,39,51]` / `[0,15,30,45]`, `-18` causal fold mask), clamp drive removal (`5 / 0 / 60`, autonomous oscillator counterexample), phase-slip sampler (`mixed_phase 16/16` vs. `edge_only 0/16`), explicit lag sensor (`32/32` vs. constant `0/32` tie-free), and explicit `missing_premise` gate for named `1:2`/`3:3`/`3:4` family admission.

```sh
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
"$AODC" build -O2 --stdlib "$AOD_DEC/stdlib" chess_phases.dec -o /tmp/chess_phases.elf && /tmp/chess_phases.elf --fuel 150000000
PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_unified_v5_respool.py -v
PYTHONPATH=. python3 -W error::ResourceWarning -m unittest tests/test_chess_phases_buried_text.py -v
PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest tests/test_inquiry.py -v
PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest tests/test_inquiry_studies.py -v

# Live running & ingesting CLI (persists into a single .t3b v2 brain):
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b --fold-cap 65536 ingest-text --buried-chess --passes 1
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b --fold-cap 65536 watch-chess --builtin --passes 2 --stride 4 --train-moves
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b inspect-fen --recall-rule --counterfactuals \
  "r1bqk2r/ppp2ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 5"
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/brain.t3b eval-chess
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/inquiry.t3b inquiry --scenario five_liz --out-manifest /tmp/five_liz.json
python3 -m aodnet.unified_cli --bin /tmp/aod-unified inquiry-studies --study all --out-json /tmp/inquiry_studies.json
```





