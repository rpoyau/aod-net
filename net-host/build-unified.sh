#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 AOD_DEC_CHECKOUT OUTPUT_BINARY" >&2
    exit 2
fi
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "$repo_root/net-host/build.sh" "$1" "$2" unified
