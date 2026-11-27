# Reproducible micro-benchmark for the pure C++ backend.
# Fixed -O2 on purpose: unoptimized builds are ~4x slower and people compare numbers
# across machines, so the compile flags must be printed along with the result.
# Usage: powershell -File cpp\bench.ps1

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$gxx = "D:\Dev-Cpp\MinGW64\bin\g++.exe"
if (-not (Test-Path $gxx)) { $gxx = "g++" }

New-Item -ItemType Directory -Force -Path "$here\build" | Out-Null

Write-Host "=== toolchain ==="
& $gxx --version | Select-Object -First 1
Write-Host "build: g++ -O2 -std=c++11 hand3d_pnp_pure.cpp -o build\hand3d_pnp_pure.exe"
Write-Host "machine: $env:COMPUTERNAME / $([Environment]::ProcessorCount) logical cores"

Push-Location $here
& $gxx -O2 -std=c++11 hand3d_pnp_pure.cpp -o build\hand3d_pnp_pure.exe
if ($LASTEXITCODE -ne 0) { throw "build failed" }

Write-Host "=== one shot (golden check) ==="
& .\build\hand3d_pnp_pure.exe --points data\img_points.csv --model data\hand_model.csv

Write-Host "=== bench 200 (total includes outlier rejection + re-solve) ==="
& .\build\hand3d_pnp_pure.exe --points data\img_points.csv --model data\hand_model.csv --bench 200

Pop-Location
