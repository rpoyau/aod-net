#!/bin/sh
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 AOD_DEC_CHECKOUT OUTPUT_BINARY [tic-tac-toe|marie|kernel|lcx|stream|session|unified]" >&2
    exit 2
fi
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "${3:-kernel}" in
    kernel|stage2-kernel)
        exec "$repo_root/stage2_num/build_stage2.sh" "$1" "$2"
        ;;
    tic-tac-toe) entry_dec="$repo_root/game/daemon.dec" ;;
    marie) entry_dec="$repo_root/marie/daemon.dec" ;;
    lcx) entry_dec="$repo_root/lcx/daemon.dec" ;;
    stream) entry_dec="$repo_root/lcx/stream_daemon.dec" ;;
    session) entry_dec="$repo_root/session.dec" ;;
    unified) entry_dec="$repo_root/kernel/unified_daemon.dec" ;;
    *) echo "unknown application" >&2; exit 2 ;;
esac
dec=$(CDPATH= cd -- "$1" && pwd)
out="$2"

if [ -x "$dec/target/release/aodc" ] && [ -f "$dec/target/release/libaod_rt.a" ]; then
    aodc_bin="$dec/target/release/aodc"
else
    cache=${CARGO_TARGET_DIR:-"$dec/target"}
    cargo build --release --offline --locked --manifest-path "$dec/Cargo.toml" \
        --target-dir "$cache" -p aod-rt -p aodc
    aodc_bin="$cache/release/aodc"
fi

"$aodc_bin" build -O2 --stdlib "$dec/stdlib" "$entry_dec" -o "${out}.elf"
cat > "$out" <<'EOF'
#!/bin/sh
self_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
self_base=$(basename -- "$0")
exec "${self_dir}/${self_base}.elf" --fuel "${AOD_NET_FUEL:-2000000000}" --arena-cap "${AOD_NET_ARENA_CAP:-16777216}" --mount "${AOD_NET_MOUNT:-stdio:/net/bus}" -- "$@"
EOF
chmod 0755 "$out"
