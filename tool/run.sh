#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <proteomes.tar> <out.tsv> <threads>" >&2
    exit 1
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$DIR/ortholoom" ]; then
    "$DIR/build.sh"
fi
exec "$DIR/ortholoom" "$1" "$2" "$3"
