#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 <AOD_CHECKOUT_OR_DEC_DIR> <OUTPUT_BINARY>" >&2
    exit 2
fi
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
arg_dir=$(CDPATH= cd -- "$1" && pwd)
out="$2"

if [ "$(basename -- "$arg_dir")" = "dec" ] && [ -f "$arg_dir/bootstrap.sh" ] && [ -f "$arg_dir/BOOTSTRAP_SEED.json" ]; then
    aod_root=$(CDPATH= cd -- "$arg_dir/.." && pwd)
else
    aod_root="$arg_dir"
fi

if [ ! -f "$aod_root/dec/bootstrap.sh" ] || [ ! -f "$aod_root/dec/BOOTSTRAP_SEED.json" ]; then
    echo "build_stage2.sh: expected canonical aod checkout containing dec/bootstrap.sh and dec/BOOTSTRAP_SEED.json, got: $1" >&2
    exit 1
fi

dec_bin="${AOD_DEC_BIN:-${AOD_STAGE2_BIN:-$aod_root/_build/bin/dec}}"
if [ ! -x "$dec_bin" ]; then
    seed_bin="${AOD_DEC_SEED_BIN:-/tmp/dec-seed-linux-x86_64}"
    if [ ! -f "$seed_bin" ]; then
        seed_repo=""
        for cand in "${AOD_SEED_REPO:-}" "$aod_root/../aod-dec" "$aod_root/../wt-aod-dec-bootstrap"; do
            if [ -n "$cand" ] && [ -f "$cand/self_host/dec_seed.dec" ]; then
                seed_repo=$(CDPATH= cd -- "$cand" && pwd)
                break
            fi
        done
        if [ -z "$seed_repo" ]; then
            echo "build_stage2.sh: missing seed binary $seed_bin and no Stage-0 seed checkout with self_host/dec_seed.dec found" >&2
            exit 1
        fi
        mkdir -p "$(dirname -- "$seed_bin")"
        CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aod-dec-seed-target}" \
            cargo run --release --manifest-path "$seed_repo/Cargo.toml" --offline --locked -- \
            bootstrap-verify --compiler "$seed_repo/self_host/dec_seed.dec" --emit-stage2 "$seed_bin" >/dev/null
    fi
    "$aod_root/dec/bootstrap.sh" "$seed_bin" "$dec_bin" >/dev/null
fi

mkdir -p "$(dirname -- "$out")"
"$dec_bin" build "$repo_root/stage2_num/dn02_kernel_daemon.dec" -o "$out"
chmod 0755 "$out"
