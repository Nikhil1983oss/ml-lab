$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Starting ML Lab Studio (FastAPI + Scikit-learn) at http://127.0.0.1:8000 ..." -ForegroundColor White
& .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
