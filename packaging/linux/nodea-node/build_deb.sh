#!/usr/bin/env bash
# Builds the headless node's Debian package from a built nodea-node:
#
#   packaging/linux/nodea-node/build_deb.sh BINARY VERSION BACKEND API_URL OUT
#
# BACKEND and API_URL are the backend's gRPC endpoint and HTTP API base URL,
# written to the conffile /etc/nodea/nodea-node.env. The package runs the
# node as the system user nodea (created by postinst) with its data in
# /var/lib/nodea and its managed configuration in /etc/nodea/managed.toml.
# Needs dpkg-deb and dpkg-shlibdeps (dpkg-dev).
set -euo pipefail

if [ "$#" -ne 5 ]; then
  echo "usage: $(basename "$0") BINARY VERSION BACKEND API_URL OUT" >&2
  exit 2
fi
BINARY=$1
VERSION=$2
BACKEND=$3
API_URL=$4
OUT=$5
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/pkg"

install -D -m 0755 "$BINARY" "$PKG/usr/bin/nodea-node"
install -D -m 0644 "$HERE/nodea-node.service" "$PKG/lib/systemd/system/nodea-node.service"
mkdir -p "$PKG/etc/nodea"
cat > "$PKG/etc/nodea/nodea-node.env" <<ENV
# The backend nodea-node.service connects to.
NODEA_BACKEND=$BACKEND
NODEA_API_URL=$API_URL
ENV
chmod 0644 "$PKG/etc/nodea/nodea-node.env"
for f in LICENSE NOTICE THIRD_PARTY_LICENSES.md; do
  install -D -m 0644 "$REPO/$f" "$PKG/usr/share/doc/nodea-node/$f"
done

# The shared libraries the binary links, as package dependencies.
mkdir -p "$WORK/shlibs/debian"
printf 'Source: nodea-node\n\nPackage: nodea-node\nArchitecture: any\n' > "$WORK/shlibs/debian/control"
SHLIBS=$(cd "$WORK/shlibs" && dpkg-shlibdeps -O -e "$PKG/usr/bin/nodea-node" 2>/dev/null \
  | sed -n 's/^shlibs:Depends=//p')
if [ -z "$SHLIBS" ]; then
  echo "error: dpkg-shlibdeps found no dependencies for $BINARY" >&2
  exit 1
fi

mkdir -p "$PKG/DEBIAN"
install -m 0755 "$HERE/postinst" "$HERE/prerm" "$HERE/postrm" "$PKG/DEBIAN/"
echo /etc/nodea/nodea-node.env > "$PKG/DEBIAN/conffiles"
cat > "$PKG/DEBIAN/control" <<CONTROL
Package: nodea-node
Version: $VERSION
Architecture: amd64
Maintainer: Nodea <hello@nodea.ai>
Section: net
Priority: optional
Homepage: https://github.com/nodea-sh/nodea-client
Depends: adduser, $SHLIBS
Installed-Size: $(du -sk "$PKG" | cut -f1)
Description: Nodea node, headless
 Shares this machine's compute with its organization as a managed device,
 run by systemd as the nodea user.
CONTROL

mkdir -p "$(dirname "$OUT")"
dpkg-deb --root-owner-group --build "$PKG" "$OUT"
echo "Built $OUT"
