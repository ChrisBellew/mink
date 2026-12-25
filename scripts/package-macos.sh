#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-}"

if [[ -z "$VERSION" ]]; then
  VERSION="$(sed -n 's/^version = "\([^"]*\)".*/\1/p' "$ROOT/Cargo.toml" | head -n 1)"
fi
VERSION="${VERSION#v}"
if [[ -z "$VERSION" ]]; then
  echo "error: could not determine version" >&2
  exit 1
fi

ARCH="$(uname -m)"
BIN="${BIN_PATH:-$ROOT/target/release/mink}"
OUT_DIR="${OUT_DIR:-$ROOT/target/dist}"
APP_NAME="Mink"
BUNDLE_ID="com.chrisbellew.mink"
APP_DIR="$OUT_DIR/${APP_NAME}.app"
DMG_NAME="Mink-${VERSION}-${ARCH}.dmg"
DMG_PATH="$OUT_DIR/$DMG_NAME"
STAGING="$(mktemp -d)"

cleanup() {
  rm -rf "$STAGING"
}
trap cleanup EXIT

if [[ ! -x "$BIN" ]]; then
  echo "error: binary not found or not executable at $BIN" >&2
  echo "build it first with: cargo build --release -p mink-app" >&2
  exit 1
fi

rm -rf "$APP_DIR" "$DMG_PATH"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$BIN" "$APP_DIR/Contents/MacOS/mink"
chmod +x "$APP_DIR/Contents/MacOS/mink"

# Generate AppIcon.icns from assets/logo.svg if possible.
SVG="$ROOT/assets/logo.svg"
ICONSET="$STAGING/AppIcon.iconset"
BASE_PNG="$STAGING/logo-1024.png"
mkdir -p "$ICONSET"

if command -v rsvg-convert >/dev/null 2>&1; then
  rsvg-convert -w 1024 -h 1024 "$SVG" -o "$BASE_PNG"
elif command -v qlmanage >/dev/null 2>&1; then
  qlmanage -t -s 1024 -o "$STAGING" "$SVG" >/dev/null 2>&1 || true
  if [[ -f "$STAGING/logo.svg.png" ]]; then
    mv "$STAGING/logo.svg.png" "$BASE_PNG"
  fi
fi

if [[ -f "$BASE_PNG" ]]; then
  for spec in \
    "16:icon_16x16.png" \
    "32:icon_16x16@2x.png" \
    "32:icon_32x32.png" \
    "64:icon_32x32@2x.png" \
    "128:icon_128x128.png" \
    "256:icon_128x128@2x.png" \
    "256:icon_256x256.png" \
    "512:icon_256x256@2x.png" \
    "512:icon_512x512.png" \
    "1024:icon_512x512@2x.png"; do
    size="${spec%%:*}"
    name="${spec##*:}"
    sips -z "$size" "$size" "$BASE_PNG" --out "$ICONSET/$name" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$APP_DIR/Contents/Resources/AppIcon.icns"
  ICON_PLIST_ENTRY=$'  <key>CFBundleIconFile</key>\n  <string>AppIcon</string>'
else
  echo "warning: could not rasterize $SVG; building app without AppIcon.icns" >&2
  ICON_PLIST_ENTRY=""
fi

cat > "$APP_DIR/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleExecutable</key>
  <string>mink</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
${ICON_PLIST_ENTRY}
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>NSSupportsAutomaticGraphicsSwitching</key>
  <true/>
</dict>
</plist>
EOF

# Ad-hoc sign so Gatekeeper sees a structurally valid bundle (no Developer ID needed).
codesign --force --deep --sign - "$APP_DIR"
codesign --verify --deep --strict "$APP_DIR"

# Create drag-to-Applications DMG.
DMG_ROOT="$STAGING/dmg"
mkdir -p "$DMG_ROOT"
cp -R "$APP_DIR" "$DMG_ROOT/${APP_NAME}.app"
ln -s /Applications "$DMG_ROOT/Applications"

hdiutil create \
  -volname "$APP_NAME" \
  -srcfolder "$DMG_ROOT" \
  -ov \
  -format UDZO \
  "$DMG_PATH" >/dev/null

echo "Created:"
echo "  App: $APP_DIR"
echo "  DMG: $DMG_PATH"
