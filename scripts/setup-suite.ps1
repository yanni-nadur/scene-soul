# One-time setup for character-chat-suite (UTF-8)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$SrcChat = "d:\Personal\Programas\character-chat"
$SrcSD = "d:\Personal\Programas\stable-diffusion-webui"

Write-Host "Suite root: $Root"

if (-not (Test-Path "$Root\app\backend\main.py")) {
    Write-Host "Copying app from $SrcChat ..."
    robocopy $SrcChat "$Root\app" /E /XD .venv __pycache__ .git | Out-Null
}

if (-not (Test-Path "$Root\sd-webui\webui.bat")) {
    Write-Host "Copying sd-webui from $SrcSD (excluding models) ..."
    robocopy $SrcSD "$Root\sd-webui" /E /XD models outputs tmp gradio cached_downloads | Out-Null
}

$A1111Launchers = "$Root\scripts\a1111"
if (Test-Path $A1111Launchers) {
    Write-Host "Installing suite A1111 launchers ..."
    Copy-Item "$A1111Launchers\*" "$Root\sd-webui\" -Force
}

$modelsLink = "$Root\sd-webui\models"
$modelsSrc = "$SrcSD\models"
if (-not (Test-Path $modelsLink)) {
    Write-Host "Creating models junction -> $modelsSrc"
    cmd /c "mklink /J `"$modelsLink`" `"$modelsSrc`""
}

Write-Host "Done. Run start.bat from the suite folder."
