# Webtoon AI uninstaller - run through Uninstall.bat.
# Removes the shortcuts, the app's Python environment and GPU config.
# Keeps your novels, outputs/ and characters/, and leaves Python and Ollama installed.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Webtoon AI 제거" -ForegroundColor Magenta
Write-Host "  지울 것: 바로가기, 앱 가상환경(.venv), GPU 설정 파일"
Write-Host "  남는 것: outputs, characters 폴더(작업물), Python, Ollama"
$ans = Read-Host "계속할까요? (y/n)"
if ($ans -notmatch '^[yY]') { Write-Host "취소했어요."; exit 0 }

foreach ($lnk in @(
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "Webtoon AI.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Programs")) "Webtoon AI.lnk"))) {
    if (Test-Path $lnk) { Remove-Item $lnk -Force; Write-Host "  삭제: $lnk" }
}
foreach ($p in @(".venv", "webtoon-config.json", "src\webtoon_ai.egg-info")) {
    $full = Join-Path $Root $p
    if (Test-Path $full) { Remove-Item $full -Recurse -Force; Write-Host "  삭제: $full" }
}
[Environment]::SetEnvironmentVariable("WEBTOON_SEPARATE_GPUS", $null, "User")

$m = Read-Host "Gemma 3 12B 모델(약 8GB)도 지울까요? (y/n)"
if ($m -match '^[yY]') {
    $ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $ollama) { $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" }
    if (Test-Path $ollama) { & $ollama rm gemma3:12b }
}
Write-Host ""
Write-Host "제거 완료. 이 폴더는 작업물 확인 후 직접 지우면 돼요." -ForegroundColor Green
