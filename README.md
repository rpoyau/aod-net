# AΩD-Net

The tic-tac-toe entry point keeps one Dec net alive across games. Each turn admits the empty squares on a nine-trit board. The same net can supply both players, or an external player can supply a legal move. Completing a game commits nine contact readings. Starting the next game clears the board and carries the readings forward.

## Build `aodc` and run 128 games in Dec

Use `aod-dec` v4 (`v4/net-duonic-io`, extending the Plan 9 namespace runtime with capability-mounted `/net` streams and `stdlib/aod/net.dec`). From the root of this checkout, set `AOD_DEC` to its absolute source directory. Building `aodc` and `libaod_rt.a` requires Cargo, Rust, and LLVM 18.

```sh
cargo build --manifest-path "$AOD_DEC/Cargo.toml" --locked --offline --release -p aod-rt -p aodc
AODC="$AOD_DEC/target/release/aodc"
"$AODC" run --fuel 30000000 --stdlib "$AOD_DEC/stdlib" game/self_play.dec
```

The stream contains the square after each move (0–8 in row-major order). A marker of −10 introduces the game result, +1 for X, −1 for O, or 0 for a draw. The last zero is the program return. The identical Pure-Wave `.dec` source runs under ORC LLJIT or compiles to a standalone container-sandboxed native ELF executable:

```sh
"$AODC" jit -O2 --fuel 30000000 --stdlib "$AOD_DEC/stdlib" game/self_play.dec
"$AODC" build -O2 --stdlib "$AOD_DEC/stdlib" game/self_play.dec -o /tmp/aod-net-self-play
/tmp/aod-net-self-play --fuel 30000000
```

## Play interactively over Plan 9 stream mounts

`game/daemon.dec` and `marie/daemon.dec` are Pure-Wave `.dec` stream daemons declaring `namespace net_bus { mount dyn "/net/bus" }` over `aod::sys` capability handles (no external Rust evaluator wrapper). Run directly in VM, JIT, or standalone AOT mode, or use `net-host/build.sh` to emit a native AOT wrapper defaulting to `--mount stdio:/net/bus`:

```sh
"$AODC" run --fuel 500000000 --stdlib "$AOD_DEC/stdlib" --mount stdio:/net/bus game/daemon.dec
# or compile a standalone native daemon:
net-host/build.sh "$AOD_DEC" /tmp/aod-net
/tmp/aod-net
# or expose the same binary over TCP without changing .dec source:
AOD_NET_MOUNT="tcp-listen:127.0.0.1:9100:/net/bus" /tmp/aod-net
```

Enter `move` for the net's choice, `play 4` to play the center, `peek 4` to preview that move, `status` to inspect the game, `next` after a terminal result and `quit` to end the session. Each successful request returns a 74-integer status row. Rejected input preserves the live state. Close and restart the process to begin with a fresh net. The fields and regression commands are in [tests/README.md](tests/README.md).

## Duonic sensor currents and closed-loop motor control

Network and stream I/O enter a D.E.C. net at the scoped boundary (`BETWEEN`) through `aod::net` (`$AOD_DEC/stdlib/aod/net.dec`):

1. **Sensor contact admission (`admit_sensor_pulse`, `measure_cross_return`):** Inbound stream frames map at integer cut $k$ (zero background wall-clock `t`, zero IEEE-754 floats) to ternary polarity $\sigma \in \{-1\mathtt{t}, 0\mathtt{t}, +1\mathtt{t}\}$, clipped duration $\rho_\omega^D = \min(\mathrm{RD}, |\omega|)$, duonic pressure $p^D = C_3 \rho_\omega^D$, SADAR boundary current $\mathfrak{S}_B = p^D A$, and verified FRG cross-return receipts (`superpose_cancel` + `verify_frg_cross_return`).
2. **Admissible motor actuation (`select_motor_contact`):** Candidate motor slots enforce Manual §4.4–4.5 blocking (`adm == false` masks out illegal slots prior to hinge-slide selection), fold admissible contacts through `awareness_current_update` (RC-009), and emit the Main §6 operative-self causal witness (`actual` choice under $S_k^+$, `removed` choice under carriage zeroing $S_k^{-e}$, and `restored` choice) on every cut.
3. **Binary `DN01` wire framing (`encode_duonic_packet`, `decode_duonic_packet`):** Packs 2-bit balanced trit lanes and signed integer telemetry across `stdio`, `tcp`, `tcp-listen`, `unix`, and `unix-listen` capability mounts inside the Linux container sandbox (`CLONE_NEWUSER|NEWNS|NEWNET` + `pivot_root` + `seccomp-bpf`).

Closed-loop Pure-Wave `.dec` controllers live under `motors/` (`bounce_paddle.dec`, `ballistic_aim.dec`, `chiral_rotor.dec`, `blackjack_threshold.dec`, `maze_navigator.dec`, plus the two-process TCP `DN01` bus pair `duonic_bus_daemon.dec` and `duonic_bus_plant.dec`). Each legacy Python module under `aodnet/games/` (`bounce`, `ballistic`, `blackjack`, `maze_nav`, `rotation`, `rotation_id`) runs its matching `.dec` controller directly:

```sh
AOD_DEC="$AOD_DEC" python3 -m aodnet.games.bounce
node tests/duonic-motors.mjs "$AODC" "$AOD_DEC/stdlib"
```

## Use the existing ZeroMQ entry point

The Python ZeroMQ bridge can forward tic-tac-toe traffic to the native `.dec` daemon. Storage eviction in `aodnet/storage_layer.py` advances on integer cut counters rather than wall-clock timestamps, and SSD persistence falls back cleanly to Python's built-in `sqlite3` when `rocksdb-py` is not installed.

```sh
export AOD_NET_HOST=/tmp/aod-net
export AOD_NET_STDLIB="$AOD_DEC/stdlib"
python3 -m pip install pyzmq==27.3.0
python3 -m aodnet.daemon --ssd_path /tmp/aod-net-session
```

## Hot Mary and two-door crossing

The Marie game uses the named 10 × 10 board with HOT, WARM, SAFE, COOL, and COLD tiles. The finite net (`marie/net.dec`, `marie/gate.dec`, `marie/daemon.dec`) learns named boards, identifies them from a partial panel, recalls them without another touch, and uses shared spatial readings in two-door motor crossing. Start a playable session using [marie/README.md](marie/README.md).

Python and Node board storage use two-bit balanced trits (`marie/fixtures/fields.t2`, two trits / four bits per cell). Run `python3 tests/thermal_fields.py` and `node tests/thermal_fields.mjs` to verify all 500 cells against `marie/fixtures/patterns.json`.
