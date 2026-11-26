# Build + self-check the zero-dependency PnP backend (no OpenCV / CMake needed).
# Usage: powershell -File cpp\build_pure.ps1
# Keep this file ASCII-only: Windows PowerShell 5.1 mis-parses UTF-8 without BOM.

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$gxx = "D:\Dev-Cpp\MinGW64\bin\g++.exe"
if (-not (Test-Path $gxx)) {
    $gxx = "g++"
    Write-Host "Dev-Cpp g++ not found, falling back to g++ on PATH (needs GCC 4.9+)"
}

New-Item -ItemType Directory -Force -Path "$here\build" | Out-Null

& $gxx -O2 -std=c++11 "$here\hand3d_pnp_pure.cpp" -o "$here\build\hand3d_pnp_pure.exe"
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "built: build\hand3d_pnp_pure.exe"

# Golden check: rvec / tvec / rmse must match the "python" block in data/golden.json
& "$here\build\hand3d_pnp_pure.exe" --points "$here\data\img_points.csv" --model "$here\data\hand_model.csv"
