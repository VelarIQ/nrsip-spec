#!/usr/bin/env bash
# Build macOS .app bundle and .dmg for the NRSIP Client.
# Run from global-rollout/clients: ./build_macos.sh
# Requires: macOS, Python 3 with tkinter, PyInstaller.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROLLOUT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROLLOUT_ROOT"

APP_NAME="NRS-Client"
VERSION="1.0.0"

# --- Find Python with tkinter ---
BUILD_PYTHON=""
for candidate in \
  python3 \
  "$ROLLOUT_ROOT/.venv/bin/python3" \
  /opt/homebrew/opt/python-tk@3.14/bin/python3.14 \
  /opt/homebrew/opt/python@3.14/bin/python3.14 \
  /opt/homebrew/bin/python3 \
  /usr/local/bin/python3; do
  [ -z "$candidate" ] && continue
  if command -v "$candidate" &>/dev/null || [ -x "$candidate" ]; then
    if "$candidate" -c "import tkinter" 2>/dev/null; then
      BUILD_PYTHON="$candidate"
      break
    fi
  fi
done
if [ -z "$BUILD_PYTHON" ]; then
  echo "ERROR: No Python with tkinter found."
  echo "Install: brew install python-tk@3.14 (match your Python version)"
  exit 1
fi
echo "Using Python: $BUILD_PYTHON"

# --- Activate venv if available ---
if [ -d "$ROLLOUT_ROOT/.venv" ]; then
  if "$ROLLOUT_ROOT/.venv/bin/python3" -c "import tkinter" 2>/dev/null; then
    source "$ROLLOUT_ROOT/.venv/bin/activate"
    BUILD_PYTHON="python3"
  fi
fi

# --- Install build deps ---
"$BUILD_PYTHON" -m pip install -q pyinstaller liboqs-python cryptography httpx 2>/dev/null || true

# --- Clean ---
rm -rf "$ROLLOUT_ROOT/build/$APP_NAME" "$ROLLOUT_ROOT/dist/$APP_NAME" \
       "$ROLLOUT_ROOT/dist/$APP_NAME.app" "$ROLLOUT_ROOT/$APP_NAME.dmg" 2>/dev/null || true

echo "Building $APP_NAME.app..."

# --- PyInstaller ---
"$BUILD_PYTHON" -m PyInstaller --noconfirm --clean \
  --name "$APP_NAME" \
  --onefile \
  --windowed \
  --hidden-import=bootstrap \
  --hidden-import=oqs \
  --hidden-import=cryptography \
  --hidden-import=httpx \
  --add-data "clients/bootstrap.py:." \
  --add-data "nrsip:nrsip" \
  "clients/nrsip_app.py"

# --- Create .app bundle ---
APP_DIR="$ROLLOUT_ROOT/$APP_NAME.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS"
mkdir -p "$APP_DIR/Contents/Resources"
cat > "$APP_DIR/Contents/Info.plist" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>$APP_NAME</string>
  <key>CFBundleIdentifier</key><string>com.velariq.nrsip-client</string>
  <key>CFBundleName</key><string>NRS Client</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsArbitraryLoads</key><true/>
  </dict>
</dict>
</plist>
PLIST
cp "dist/$APP_NAME" "$APP_DIR/Contents/MacOS/$APP_NAME"
chmod +x "$APP_DIR/Contents/MacOS/$APP_NAME"

# --- Create DMG ---
DMG_PATH="$ROLLOUT_ROOT/$APP_NAME.dmg"
rm -f "$DMG_PATH"
hdiutil create -volname "NRS Client $VERSION" \
  -srcfolder "$APP_DIR" -ov -format UDZO "$DMG_PATH"

echo ""
echo "=== Build complete ==="
echo "  .app:  $APP_DIR"
echo "  .dmg:  $DMG_PATH"
echo ""
echo "Distribute $APP_NAME.dmg to macOS users."
echo "Double-click DMG, drag to Applications, then open NRS Client."
