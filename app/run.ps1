Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    py -3 -m venv .venv
    if ($LASTEXITCODE -ne 0) { python -m venv .venv }
}
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt -q
Write-Host ""
Write-Host "Starting http://127.0.0.1:9999"
Write-Host "Press Ctrl+C to stop."
Write-Host ""
Start-Process "http://127.0.0.1:9999"
& .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 9999

