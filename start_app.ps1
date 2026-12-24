# Neuro-Fuzzy Aero-Inspector — One-Command Launcher
# Starts FastAPI (:8000), Express Gateway (:3001), and Vite React UI (:5173)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Run 'uv sync' or create .venv first."
    exit 1
}

Write-Host "Starting FastAPI Inference Engine (port 8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root'; & '$Python' ml/run_api.py"

Write-Host "Starting Express API Gateway (port 3001)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\backend'; npm start"

Write-Host "Starting Vite React Frontend (port 5173)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\frontend'; npm run dev"

Write-Host ""
Write-Host "All services launched in separate windows:" -ForegroundColor Green
Write-Host "  Frontend : http://localhost:5173"
Write-Host "  Backend  : http://localhost:3001/health"
Write-Host "  FastAPI  : http://localhost:8000/docs"
