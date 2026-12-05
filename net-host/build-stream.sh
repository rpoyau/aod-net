#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 AOD_DEC_CHECKOUT OUTPUT_BINARY" >&2
    exit 2
fi
exec "$(dirname -- "$0")/build.sh" "$1" "$2" stream
