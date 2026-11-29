# Play Hot Mary

Teach the net a named 10 × 10 temperature field. You can reveal it as a passive panel, explore one tile at a time, then ask the net to describe or identify it. A second game offers two doorways and asks the same live net to choose one before feeling its tile.

## Start a session

From the project root, compile `marie/daemon.dec` into a standalone native daemon using `aod-dec` v4 (`v4/net-duonic-io`), then start the Node.js CLI. The daemon mounts `stdio:/net/bus` inside `aod-rt` and requires no Rust wrapper crate; the CLI uses Node.js built-ins.

```sh
DEC_SRC=/path/to/aod-dec
sh net-host/build-marie.sh "$DEC_SRC" ./aod-marie
node marie/play.mjs ./aod-marie "$DEC_SRC/stdlib"
```

Keep this session open to retain the net across board changes and doorway rounds. Each launch starts a fresh net with 100 shared rows and 500 named rows. The command line accepts interactive input or a script on standard input. Rows and columns both run from 1 to 10, starting at the upper left.

## A first round

```text
touch marie-10x10 1 1
recall marie-10x10
panel pilot-17
name 1,1,HOT
name 1,1,HOT 1,2,COOL 1,3,SAFE
door heldout-43 1 1 1 10
stats
quit
```

The first touch gives a HOT jolt. Named recall then prints one HOT and 99 UNKNOWN cells. The panel introduces a second board. The first naming clue fits both introduced boards, so the net answers UNKNOWN. The three clues together identify `pilot-17`. The doorway round uses shared evidence across boards and exposes its chosen tile only after the net chooses.

| Command | What happens |
|---|---|
| `panel BOARD` | Shows all 100 labels and sends each to the net as instruction. Adds one panel exposure and zero physical touches. |
| `touch BOARD ROW COL` | Reveals and teaches one tile. Each HOT contact adds one jolt, including repeated touches. |
| `recall BOARD` | Reads 100 cells from the board's named evidence. The net returns COLD, COOL, SAFE, WARM, HOT or UNKNOWN at each coordinate. |
| `name ROW,COL,LABEL [...]` | Supplies your anonymous clues to the net. Give one to 100 distinct coordinates using the five temperature words. Each named board with prior exposure is a candidate. |
| `door BOARD R1 C1 R2 C2` | Uses shared evidence to rank the two offered doorways. The game prefers a predicted non-HOT tile, then UNKNOWN, then HOT. Ties choose the first door. The chosen tile gives one contact and teaches the net. |
| `stats` | Shows passive panels, physical touches, HOT jolts, successful crossings, net observations, occupied rows and evictions. |
| `help`, `quit` | Display instructions or finish the session. |

The available boards are `marie-10x10`, `pilot-17`, `pilot-29`, `heldout-43` and `shuffled-43`. The last two are available for free play. Opening either in a live session adds its observations to that session.

The native D.E.C. host owns all retained thermal evidence. The CLI sends an exposed coordinate and label when teaching, and sends only the board cue and coordinate when recalling. For naming, it sends introduced cue IDs and your clue coordinates and labels. D.E.C. adds one for an agreement, subtracts one for a disagreement and gives zero for an unknown reading. A unique positive lead is required. The displayed score and runner-up have a floor of zero. With no introduced boards, the CLI immediately reports UNKNOWN. Recall, naming and stats leave retained evidence unchanged.

## Interactive identification lesson (`aodnet.inquiry` / `unified_cli inquiry`)

Separately from the legacy `marie/daemon.dec` shell above, `aodnet/inquiry.py` runs an opt-in voluntary identification game over the unmodified unified daemon (`kernel/unified_daemon.dec`) using the exact same `marie/fixtures/patterns.json` panels (`SHA-256 4ea8dd61...`) under anonymous aliases (`Jane`, `Liz`, `Marie`, `Ada`, `Jo` — or any swapped alias map).

### Replayable Jane/Liz worked example

With the five candidates `["Jane", "Liz", "Marie", "Ada", "Jo"]` and the four-tile menu `[(2,7), (9,5), (7,3), (7,5)]` (`[16, 84, 62, 64]`):

1. **Before touch 1 at `(2,7)` (`tile 16`):** The learner scores each menu tile strictly from raw recalled temperature pairs through `SELF`'s `B1` folds (zero host-supplied split bit), chooses `(2,7)`, and commits all five pre-touch forecasts (`Jane=HOT, Liz=SAFE, Marie=WARM, Ada=COOL, Jo=SAFE`).
2. **After touch 1 reveals `SAFE`:** `SELF`'s native `(predicted, observed)` `B1` folds evaluate each candidate's accuracy (`1620 WRONG` / `1621 CORRECT`) and verdict (`1630 RULE_OUT` / `1631 KEEP`), ruling out `Jane`, `Marie`, and `Ada` while retaining `["Liz", "Jo"]`.
3. **Before touch 2 at `(9,5)` (`tile 84`):** Both surviving candidates commit distinct forecasts (`Liz=SAFE`, `Jo=COLD`) from a byte-identical public prefix across hidden=`Liz` and hidden=`Jo`.
4. **After touch 2:** Revealing `SAFE` rules out `Jo` and warrants `NAME Liz` (`[5, 2, 1]` in 2 touches); revealing `COLD` from the exact same pre-touch state rules out `Liz` and warrants `NAME Jo`; an incompatible `HOT` reading yields `[]` (`OUTSIDE_KNOWN`).

Run the lesson (with optional `--silent` mode, passive native profile, causal fold attribution, and independent post-hoc scoring):

```sh
./net-host/build-unified.sh "$AOD_DEC" /tmp/aod-unified
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/inquiry.t3b \
  inquiry --scenario five_liz --out-manifest /tmp/five_liz_manifest.json
python3 -m aodnet.unified_cli --bin /tmp/aod-unified --ssd /tmp/inquiry_jo.t3b \
  inquiry --scenario five_jo --silent
```

Additional built-in scenarios cover the 2-candidate R01 fixtures (`two_right_h0/h1` `pilot-29` vs `heldout-43` at `(3,8)`, matched `two_down_h0/h1` at `(4,4)`), missing-reference `ASK_TUTOR` (`two_missing_ref`), misleading-tutor physical correction (`two_misleading_tutor`), ambiguous twins (`ambiguous_twins` → `UNRESOLVED`), decisive starting clue (`decisive_clue` → 0 touches / 0 questions), deliberately wrong forecast (`five_wrong_forecast`), and the R04 finite-menu lookahead counterexample (`lookahead_counterexample`: 12 optimal vs. 13 greedy touches).

