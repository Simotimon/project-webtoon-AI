# FLUX 3 Image Klein is gated on Hugging Face: accept its license once, log in,
# then download it (~20 GB). Run through "FLUX3 Login.bat".
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = Join-Path $Root ".venv\Scripts\python.exe"
$hf = Join-Path $Root ".venv\Scripts\hf.exe"
$page = "https://huggingface.co/black-forest-labs/flux-3-image-klein"

if (-not (Test-Path $py)) {
    Write-Host "먼저 Install.bat을 실행하세요." -ForegroundColor Yellow
    Read-Host "Enter를 누르면 닫혀요"
    exit 1
}

Write-Host ""
Write-Host "FLUX 3 Klein 준비 (처음 한 번만)" -ForegroundColor Cyan
Write-Host ""
Write-Host "[1/3] 브라우저에 모델 페이지가 열려요."
Write-Host "      Hugging Face에 로그인(없으면 무료 가입)하고, 라이선스에 동의(Agree)하세요."
Write-Host "      연 매출 500만 달러 미만이면 그린 그림을 팔아도 되는 라이선스예요 (FLUX Kommunity License)."
Start-Process $page
Read-Host "      동의했으면 Enter"

Write-Host ""
Write-Host "[2/3] 이 PC에서 Hugging Face 로그인" -ForegroundColor Cyan
Write-Host "      브라우저로 로그인하거나, https://huggingface.co/settings/tokens 에서 만든 Read 토큰을 붙여넣으세요."
if (Test-Path $hf) { & $hf auth login } else { & $py -m huggingface_hub.cli.hf auth login }
if ($LASTEXITCODE -ne 0) {
    Write-Host "로그인이 안 됐어요. 다시 실행해 보세요." -ForegroundColor Yellow
    Read-Host "Enter를 누르면 닫혀요"
    exit 1
}

Write-Host ""
Write-Host "[3/3] FLUX 3 Klein 다운로드 (약 20GB)" -ForegroundColor Cyan
& $py -u -m webtoon_ai.render --download --flux3-only
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "다운로드가 안 됐어요. 모델 페이지에서 동의했는지, 같은 계정으로 로그인했는지 확인하세요." -ForegroundColor Yellow
    Write-Host "  $page"
} else {
    Write-Host ""
    Write-Host "준비 끝! 앱의 그림체에서 'FLUX 3 Klein 실사'를 고르고 그림 그리기를 누르세요." -ForegroundColor Green
}
Read-Host "Enter를 누르면 닫혀요"
