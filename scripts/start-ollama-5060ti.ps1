# Starts the Ollama server pinned to one GPU (default: the RTX 5060 Ti),
# so Gemma runs there and the RTX 5080 stays free for FLUX.2.
#
# Usage (PowerShell, from the project folder):
#   .\scripts\start-ollama-5060ti.ps1
#   .\scripts\start-ollama-5060ti.ps1 -GpuName "5080"   # pin to another card
#
# Keep this window open while you work. The GPU choice applies only to this
# Ollama server process - it never affects Python / FLUX.2.

param(
    [string]$GpuName = "5060 Ti"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Error "nvidia-smi not found. Install / update the NVIDIA driver."
    exit 1
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Error "ollama not found. Install it from https://ollama.com"
    exit 1
}

# index, name, uuid of every GPU
$gpus = nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader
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
# because Python would read it too and hide the 5080 from FLUX.2.
$env:CUDA_VISIBLE_DEVICES = $uuid

Write-Host ""
Write-Host "Ollama -> $name ($uuid)" -ForegroundColor Green
Write-Host "Leave this window open. Ctrl+C to stop."
Write-Host ""
ollama serve
