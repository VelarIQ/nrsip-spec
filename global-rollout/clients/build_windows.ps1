# Build Windows .exe for the NRSIP Client.
# Run from global-rollout\clients: .\build_windows.ps1
# Requires: Windows, Python 3.10+, pip.
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RolloutRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
Set-Location $RolloutRoot

$AppName = "NRS-Client"
$Version = "1.0.0"
$Launcher = Join-Path $ScriptDir "nrsip_app.py"

Write-Host "=== Building $AppName.exe v$Version ===" -ForegroundColor Blue
Write-Host "  Root:     $RolloutRoot"
Write-Host "  Launcher: $Launcher"

# Install deps
Write-Host "Installing dependencies..." -ForegroundColor Cyan
pip install -q pyinstaller liboqs-python cryptography httpx

# Clean
Remove-Item -Recurse -Force "build\$AppName", "dist\$AppName*" -ErrorAction SilentlyContinue

# Build
Write-Host "Building with PyInstaller..." -ForegroundColor Cyan
pyinstaller --noconfirm --clean `
    --name $AppName `
    --onefile `
    --windowed `
    --hidden-import=bootstrap `
    --hidden-import=oqs `
    --hidden-import=cryptography `
    --hidden-import=httpx `
    --add-data "clients\bootstrap.py;." `
    --add-data "nrsip;nrsip" `
    $Launcher

$ExePath = Join-Path $RolloutRoot "dist" "$AppName.exe"
Write-Host ""
Write-Host "=== Build complete ===" -ForegroundColor Green
Write-Host "  EXE: $ExePath"
Write-Host ""
Write-Host "Distribute $AppName.exe to Windows users."
Write-Host "Double-click to run — no installation required."
