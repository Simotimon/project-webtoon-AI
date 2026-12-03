# Webtoon AI installer - run through Install.bat (double-click).
# Installs Python 3.13 and Ollama if missing, sets up the app and the image
# engine (PyTorch CUDA + diffusers), downloads Gemma 3 12B and the SDXL image models
# (RealVisXL 5.0, Animagine XL 4.0, IP-Adapter), deletes the old FLUX.2 [klein] model,
# detects the GPUs, makes shortcuts. Safe to re-run: finished steps are quick.

# Native tools (pip, winget, ollama) write progress to stderr; check exit codes instead.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Model = "gemma3:12b"

function Step($n, $msg) { Write-Host ""; Write-Host "[$n/9] $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "  OK  $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  !!  $msg" -ForegroundColor Yellow }
function Fail($msg) {
    Write-Host ""
    Write-Host "  설치 실패: $msg" -ForegroundColor Red
    exit 1
}
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}
function Has-Winget { [bool](Get-Command winget -ErrorAction SilentlyContinue) }
function Winget-Install($id, $extra) {
    $wargs = @("install", "--id", $id, "-e", "--silent",
               "--accept-package-agreements", "--accept-source-agreements") + $extra
    & winget @wargs | Out-Host
    return $LASTEXITCODE
}

Write-Host "==============================================" -ForegroundColor Magenta
Write-Host "   Webtoon AI 설치" -ForegroundColor Magenta
Write-Host "==============================================" -ForegroundColor Magenta
Write-Host "  설치 위치: $Root"

# ------------------------------------------------------------------ 1. unblock
Step 1 "다운로드한 파일 차단 해제"
Get-ChildItem -Path $Root -Recurse -File -ErrorAction SilentlyContinue |
    Unblock-File -ErrorAction SilentlyContinue
Ok "완료"

# ------------------------------------------------------------------ 2. python
Step 2 "Python 확인"
function Find-Python {
    $tries = @(
        @("py", "-3.13"), @("py", "-3.12"), @("py", "-3.11"), @("py", "-3"),
        @("python"),
        @("$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"),
        @("$env:ProgramFiles\Python313\python.exe")
    )
    foreach ($t in $tries) {
        $exe = $t[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue) -and -not (Test-Path $exe)) { continue }
        $rest = @($t | Select-Object -Skip 1)
        try {
            $v = & $exe @rest -c "import sys, tkinter; print('%d.%d' % sys.version_info[:2])" 2>$null
        } catch { continue }
        if ($LASTEXITCODE -eq 0 -and "$v".Trim() -match '^3\.(\d+)$' -and [int]$Matches[1] -ge 10) {
            return [pscustomobject]@{ Exe = $exe; Args = $rest }
        }
    }
    return $null
}
$py = Find-Python
if (-not $py) {
    if (-not (Has-Winget)) {
        Fail "Python 3.13을 https://www.python.org/downloads/ 에서 설치한 뒤 Install.bat을 다시 실행하세요. (설치할 때 'Add python.exe to PATH' 체크)"
    }
    Write-Host "  Python 3.13 설치 중..."
    $code = Winget-Install "Python.Python.3.13" @("--scope", "user")
    if ($code -ne 0) { $code = Winget-Install "Python.Python.3.13" @() }
    Refresh-Path
    $py = Find-Python
    if (-not $py) { Fail "Python 설치를 확인할 수 없어요. 창을 닫고 Install.bat을 한 번 더 실행해 보세요." }
}
$pyExe = $py.Exe; $pyArgs = @($py.Args)
Ok ("Python " + (& $pyExe @pyArgs -c "import sys; print(sys.version.split()[0])"))

# ------------------------------------------------------------------ 3. ollama
Step 3 "Ollama 확인"
function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    if (Test-Path $p) { return $p }
    return $null
}
$ollama = Find-Ollama
if (-not $ollama) {
    if (-not (Has-Winget)) {
        Fail "Ollama를 https://ollama.com/download 에서 설치한 뒤 Install.bat을 다시 실행하세요."
    }
    Write-Host "  Ollama 설치 중..."
    $null = Winget-Install "Ollama.Ollama" @()
    Refresh-Path
    $ollama = Find-Ollama
    if (-not $ollama) { Fail "Ollama 설치를 확인할 수 없어요. https://ollama.com/download 에서 직접 설치해 주세요." }
}
Ok $ollama

# ------------------------------------------------------------------ 4. venv + app
Step 4 "앱 설치 (가상환경)"
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    & $pyExe @pyArgs -m venv (Join-Path $Root ".venv")
    if ($LASTEXITCODE -ne 0) { Fail "가상환경을 만들 수 없어요." }
}
& $venvPy -m pip install --upgrade pip --quiet --disable-pip-version-check
& $venvPy -m pip install -e $Root --quiet --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { Fail "앱 설치(pip)에 실패했어요. 인터넷 연결을 확인하세요." }
Ok "완료"

# ------------------------------------------------------------------ 5. image engine
Step 5 "그림 엔진 설치 (PyTorch CUDA + diffusers, 처음엔 약 3GB)"
$hasTorch = & $venvPy -c "import torch; print(torch.version.cuda or '')" 2>$null
if ($LASTEXITCODE -ne 0 -or -not "$hasTorch".Trim()) {
    # RTX 50xx needs a CUDA 12.8+ build of PyTorch (the one on PyPI for Windows is CPU-only)
    & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cu128 --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Fail "PyTorch(CUDA) 설치 실패. 인터넷 연결을 확인하고 다시 실행하세요." }
}
& $venvPy -c "import torchvision" 2>$null
if ($LASTEXITCODE -ne 0) {
    # Anima needs torchvision; the CUDA wheel index keeps it matched to the CUDA build of torch
    & $venvPy -m pip install torchvision --index-url https://download.pytorch.org/whl/cu128 --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Warn "torchvision 설치 실패 - Anima 그림체만 못 써요. 나중에 Install.bat을 다시 실행하세요." }
}
& $venvPy -m pip install -e ".[image]" --quiet --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { Fail "그림 엔진(diffusers) 설치 실패. 인터넷 연결을 확인하고 다시 실행하세요." }
$cuda = & $venvPy -c "import torch; print(torch.cuda.is_available())" 2>$null
if ("$cuda".Trim() -eq "True") { Ok "PyTorch CUDA 사용 가능" } else { Warn "PyTorch가 GPU를 못 찾았어요. NVIDIA 드라이버를 업데이트하세요." }

# ------------------------------------------------------------------ 6. gpu
Step 6 "그래픽카드 확인"
& $venvPy -m webtoon_ai.gpu --write-config
if ($LASTEXITCODE -ne 0) {
    Warn "NVIDIA 그래픽카드를 못 찾았어요. 드라이버를 설치/업데이트한 뒤 Install.bat을 다시 실행하세요."
}
$cfg = Get-Content (Join-Path $Root "webtoon-config.json") -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
$llmUuid = $null
if ($cfg -and $cfg.separate_gpus) { $llmUuid = $cfg.llm_gpu.uuid }

# ------------------------------------------------------------------ 7. llm model
Step 7 "Gemma 3 12B 모델 다운로드 (약 8GB, 처음 한 번만)"
function Ollama-Up {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}
$startedHere = $null
if (-not (Ollama-Up)) {
    $startedHere = Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 60 -and -not (Ollama-Up); $i++) { Start-Sleep -Milliseconds 500 }
}
if (-not (Ollama-Up)) { Fail "Ollama 서버가 시작되지 않아요. PC를 재부팅한 뒤 다시 실행해 보세요." }
& $ollama pull $Model
if ($LASTEXITCODE -ne 0) { Fail "모델 다운로드 실패. 인터넷 연결을 확인하고 다시 실행하세요." }
if ($startedHere) { Stop-Process -Id $startedHere.Id -Force -ErrorAction SilentlyContinue }
Ok $Model

# ------------------------------------------------------------------ 8. image model
Step 8 "그림 모델 다운로드: 실사 + 애니 + 얼굴 (약 17GB, 처음 한 번만) / 옛 FLUX.2 klein 삭제"
& $venvPy -u -m webtoon_ai.render --download
if ($LASTEXITCODE -ne 0) {
    Warn "그림 모델 다운로드 실패. 나중에 '그림 그리기'를 처음 누를 때 다시 받아요."
} else { Ok "RealVisXL 5.0, Animagine XL 4.0, IP-Adapter" }

# ------------------------------------------------------------------ 9. shortcuts
Step 9 "바로가기 만들기"
$pyw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$icon = Join-Path $Root "assets\webtoon-ai.ico"
$shell = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "Webtoon AI.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Programs")) "Webtoon AI.lnk")
)
foreach ($lnkPath in $targets) {
    $lnk = $shell.CreateShortcut($lnkPath)
    $lnk.TargetPath = $pyw
    $lnk.Arguments = "-m webtoon_ai.app"
    $lnk.WorkingDirectory = $Root
    $lnk.Description = "Webtoon AI - novel to webtoon"
    if (Test-Path $icon) { $lnk.IconLocation = $icon }
    $lnk.Save()
}
Ok "바탕화면 + 시작 메뉴에 'Webtoon AI'"

Write-Host ""
Write-Host "==============================================" -ForegroundColor Green
Write-Host "   설치 완료!" -ForegroundColor Green
Write-Host "   바탕화면의 'Webtoon AI'를 실행하세요." -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
if ($llmUuid) {
    Write-Host "   그래픽카드 2개 모드: LLM은 $($cfg.llm_gpu.name), 그림은 $($cfg.image_gpu.name)"
}
Write-Host "   * 이 폴더를 옮기면 Install.bat을 다시 실행하세요."
