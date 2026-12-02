#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 AOD_DEC_CHECKOUT OUTPUT_BINARY" >&2
    exit 2
fi
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
dec=$(CDPATH= cd -- "$1" && pwd)
out="$2"

stage2_bin="${AOD_STAGE2_BIN:-$dec/target/stage2/aodc_stage2}"
if [ ! -x "$stage2_bin" ]; then
    mkdir -p "$(dirname -- "$stage2_bin")"
    if [ ! -x "$dec/target/release/stage0_bootstrap" ]; then
        cargo build --release --offline --manifest-path "$dec/Cargo.toml" -p stage0_bootstrap
    fi
    (cd "$dec" && ./target/release/stage0_bootstrap bootstrap-verify --emit-stage2 "$stage2_bin" >/dev/null)
fi

mkdir -p "$(dirname -- "$out")"
"$stage2_bin" "$repo_root/stage2_num/dn02_kernel_daemon.dec" "$out"
chmod 0755 "$out"
