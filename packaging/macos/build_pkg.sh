#!/usr/bin/env bash
# Builds a flat installer package from a built Nodea.app:
#
#   packaging/macos/build_pkg.sh APP VERSION OUT [INSTALLER_IDENTITY]
#
# The payload is /Applications/Nodea.app and the machine-wide LaunchAgent
# /Library/LaunchAgents/com.getnodea.app.plist (starts the app at login with
# --autostart); the postinstall script loads the agent for the console user.
# With INSTALLER_IDENTITY ("Developer ID Installer: ...", in a keychain on
# the search list) the package is signed; without it, it is unsigned.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $(basename "$0") APP VERSION OUT [INSTALLER_IDENTITY]" >&2
  exit 2
fi
APP=$1
VERSION=$2
OUT=$3
IDENTITY=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)

if [ ! -d "$APP/Contents/MacOS" ]; then
  echo "error: $APP is not an app bundle" >&2
  exit 1
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
ROOT="$WORK/root"
mkdir -p "$ROOT/Applications" "$ROOT/Library/LaunchAgents"
# ditto keeps the bundle's signature, extended attributes and symlinks.
ditto "$APP" "$ROOT/Applications/Nodea.app"
install -m 644 "$HERE/com.getnodea.app.plist" "$ROOT/Library/LaunchAgents/com.getnodea.app.plist"

# Install where the payload says, never "relocated" onto another copy of the
# app found elsewhere on the disk.
pkgbuild --analyze --root "$ROOT" "$WORK/component.plist" >/dev/null
/usr/libexec/PlistBuddy -c "Delete :0:BundleIsRelocatable" "$WORK/component.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Add :0:BundleIsRelocatable bool false" "$WORK/component.plist"

pkgbuild \
  --root "$ROOT" \
  --component-plist "$WORK/component.plist" \
  --scripts "$HERE/scripts" \
  --identifier com.getnodea.app.pkg \
  --version "$VERSION" \
  --install-location / \
  --ownership recommended \
  "$WORK/Nodea-component.pkg"

mkdir -p "$(dirname "$OUT")"
if [ -n "$IDENTITY" ]; then
  productbuild --package "$WORK/Nodea-component.pkg" --sign "$IDENTITY" --timestamp "$OUT"
else
  productbuild --package "$WORK/Nodea-component.pkg" "$OUT"
fi
echo "Built $OUT"
