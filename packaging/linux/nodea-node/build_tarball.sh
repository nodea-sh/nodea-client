#!/usr/bin/env bash
# Packs a built nodea-node with its licenses and systemd unit:
#
#   packaging/linux/nodea-node/build_tarball.sh BINARY OUT.tar.gz
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $(basename "$0") BINARY OUT.tar.gz" >&2
  exit 2
fi
BINARY=$1
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
NAME=$(basename "$OUT" .tar.gz)

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
install -D -m 0755 "$BINARY" "$WORK/$NAME/nodea-node"
install -m 0644 "$HERE/nodea-node.service" "$REPO/LICENSE" "$REPO/NOTICE" \
  "$REPO/THIRD_PARTY_LICENSES.md" "$WORK/$NAME/"
mkdir -p "$(dirname "$OUT")"
tar -C "$WORK" -czf "$OUT" "$NAME"
echo "Built $OUT"
