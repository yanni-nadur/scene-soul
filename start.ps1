# Character Chat Suite launcher (UTF-8)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$AppDir = Join-Path $Root "app"
$SdDir = Join-Path $Root "sd-webui"
$AppUrl = "http://127.0.0.1:9999"
$SdUrl = "http://127.0.0.1:7860"
$Python = Join-Path $AppDir ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    py -3 -m venv (Join-Path $AppDir ".venv") 2>$null
    if (-not (Test-Path $Python)) { python -m venv (Join-Path $AppDir ".venv") }
}
& $Python -m pip install -r (Join-Path $AppDir "requirements.txt") -q

function Test-Url($url) {
    try { Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true }
    catch { return $false }
}

if (-not (Test-Url "http://127.0.0.1:11434/api/tags")) {
    Write-Warning "Ollama not reachable at http://127.0.0.1:11434"
}

if (-not (Test-Url "$SdUrl/sdapi/v1/samplers")) {
    $a1111Bat = Join-Path $SdDir "start-a1111.bat"
    Write-Host "Starting Stable Diffusion API (no browser tab - only Character Chat opens)..."
    Start-Process -FilePath $a1111Bat -WorkingDirectory $SdDir
    & $Python (Join-Path $Root "scripts\wait_for_sd.py") $SdUrl 300
    if ($LASTEXITCODE -ne 0) {
        throw "A1111 did not start. Check the Automatic1111 window or run sd-webui\start-a1111.bat"
    }
} else {
    Write-Host "A1111 already running at $SdUrl"
}

if (Test-Url "$AppUrl/api/health") {
    Start-Process $AppUrl
    Write-Host "Already running: $AppUrl"
    exit 0
}

Start-Process $AppUrl
Push-Location $AppDir
& $Python -m uvicorn backend.main:app --host 127.0.0.1 --port 9999
Pop-Location
