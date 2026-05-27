# ─────────────────────────────────────────────
# start.ps1 – EmpIQ Analytics launcher (Windows)
# ─────────────────────────────────────────────

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host ""
Write-Host "Starting EmpIQ Analytics Platform..."
Write-Host ""

# Check Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python not found. Please install Python 3.10+" -ForegroundColor Red
    exit 1
}

# Create virtualenv if needed
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

# Activate venv
& ".\.venv\Scripts\Activate.ps1"

# Upgrade pip (optional but recommended)
python -m pip install --upgrade pip | Out-Null

# Install dependencies
Write-Host "Installing dependencies..."
pip install -r requirements.txt | Out-Null

# Ensure .env exists
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from template. Edit if needed."
}

# Load .env variables
Get-Content ".env" | ForEach-Object {
    if ($_ -match "^\s*([^#].+?)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2])
    }
}

# Check data file
if (-not $env:DATA_FILE_PATH -or -not (Test-Path $env:DATA_FILE_PATH)) {
    Write-Host "Data file not found at $env:DATA_FILE_PATH" -ForegroundColor Red
    Write-Host "Place Employee_Data.csv in ./data/"
    exit 1
}

# Defaults (IMPORTANT: don't use $HOST)
$PORT = if ($env:PORT) { $env:PORT } else { 8000 }
$APP_HOST = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }

Write-Host ""
Write-Host "Backend starting on http://localhost:$PORT"
Write-Host "Open http://localhost:$PORT in your browser"
Write-Host "API docs: http://localhost:$PORT/docs"
Write-Host ""

# Optional: auto-open browser
Start-Process "http://localhost:$PORT"

# Go to backend and run server
cd backend

uvicorn app:app `
  --host $APP_HOST `
  --port $PORT `
  --reload `
  --reload-dir . `
  --log-level info