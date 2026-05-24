#!/usr/bin/env bash
# Build Windows .exe from a Linux/macOS host using Wine + PyInstaller.
# For best results, run build_windows.ps1 natively on Windows.
# This script produces a native-OS binary (not a .exe unless on Windows).
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROLLOUT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROLLOUT_ROOT"

APP_NAME="NRS-Client"

pip install -q pyinstaller liboqs-python cryptography httpx
pyinstaller --noconfirm --clean \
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

echo "Built: $ROLLOUT_ROOT/dist/$APP_NAME (or $APP_NAME.exe on Windows)"
echo "For Windows .exe, run clients/build_windows.ps1 on a Windows machine."
