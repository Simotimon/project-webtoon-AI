# Starts the Ollama server pinned to one GPU (default: the RTX 5060 Ti),
# so Gemma runs there and the RTX 5080 stays free for the image model.
#
# Usage (PowerShell, from the project folder):
#   .\scripts\start-ollama-5060ti.ps1
#   .\scripts\start-ollama-5060ti.ps1 -GpuName "5080"   # pin to another card
#
# Keep this window open while you work. The GPU choice applies only to this
# Ollama server process - it never affects Python / the image model.

param(
    [string]$GpuName = "5060 Ti"
)

$ErrorActionPreference = "Stop"

# nvidia-smi is in PATH on most drivers, but older installs keep it elsewhere.
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
if (-not $smi) {
    $candidates = @(
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )
    $candidates += Get-ChildItem "$env:SystemRoot\System32\DriverStore\FileRepository\nv*" `
        -Filter nvidia-smi.exe -Recurse -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    $smi = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
if (-not $smi) {
    Write-Host "nvidia-smi not found. GPUs Windows sees:" -ForegroundColor Red
    Get-CimInstance Win32_VideoController | ForEach-Object { Write-Host "  $($_.Name)  (driver $($_.DriverVersion))" }
    Write-Host "Install / update the NVIDIA driver from https://www.nvidia.com/drivers, then try again."
    exit 1
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Error "ollama not found. Install it from https://ollama.com"
    exit 1
}

# index, name, uuid of every GPU
$gpus = & $smi --query-gpu=index,name,uuid --format=csv,noheader
$match = $gpus | Where-Object { $_ -like "*$GpuName*" } | Select-Object -First 1
if (-not $match) {
    Write-Host "No GPU matching '$GpuName'. GPUs found:" -ForegroundColor Red
    $gpus | ForEach-Object { Write-Host "  $_" }
    exit 1
}

$parts = $match -split ","
$name = $parts[1].Trim()
$uuid = $parts[2].Trim()   # UUID, not index: CUDA and nvidia-smi can number GPUs differently

# Stop the tray app / any running server, otherwise it keeps using all GPUs.
$running = Get-Process -Name "ollama*" -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "Stopping running Ollama ($($running.Count) process(es))..."
    $running | Stop-Process -Force
    Start-Sleep -Seconds 2
}

# Set only for this window's process tree - NOT system-wide,
# because Python would read it too and hide the 5080 from the image model.
$env:CUDA_VISIBLE_DEVICES = $uuid

Write-Host ""
Write-Host "Ollama -> $name ($uuid)" -ForegroundColor Green
Write-Host "Leave this window open. Ctrl+C to stop."
Write-Host ""
ollama serve
