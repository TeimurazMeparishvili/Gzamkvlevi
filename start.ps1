# One command to run Gzamkvlevi on Windows:   powershell -ExecutionPolicy Bypass -File start.ps1
# First run: creates the venv, installs packages, pulls the models, downloads the laws and builds the index (~30 min on a CPU).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"

function Test-Ollama { try { Invoke-RestMethod http://localhost:11434/api/version -TimeoutSec 3 | Out-Null; $true } catch { $false } }

# 1. Python environment
if (-not (Test-Path $py)) {
    Write-Host "Creating the Python environment..."
    python -m venv .venv
    & $py -m pip install -q -r requirements.txt
}

# 2. Ollama with the two models
if (-not (Test-Ollama)) {
    $app = Get-Command "ollama app.exe" -ErrorAction SilentlyContinue
    if ($app) { Start-Process $app.Source } else { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden }
    for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep 1 }
    if (-not (Test-Ollama)) { throw "Ollama is not running. Install it from https://ollama.com and run this script again." }
}
$have = (Invoke-RestMethod http://localhost:11434/api/tags).models.name
foreach ($m in "qwen3:8b", "bge-m3:latest") {
    if ($have -notcontains $m) { Write-Host "Downloading model $m..."; ollama pull $m }
}

# 3. Documents and search index (only if missing)
if (-not (Test-Path "data\raw\rental")) { Write-Host "Downloading the laws..."; & $py -m scripts.fetch_docs }
if (-not (Test-Path "data\chroma")) { Write-Host "Building the search index (about 25 minutes)..."; & $py -m scripts.build_index }

# 4. Website
Write-Host "Starting Gzamkvlevi on http://localhost:8000 (Ctrl+C to stop)"
Start-Job { Start-Sleep 4; Start-Process "http://localhost:8000" } | Out-Null
& $py -m uvicorn web.main:app --host 127.0.0.1 --port 8000
