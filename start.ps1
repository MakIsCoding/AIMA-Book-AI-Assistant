# One-click start for Windows. Creates the Python environment on first run, then hands over to
# `python -m bookrag`, which builds whatever is missing and opens the app in your browser.
# Every cache and temp file stays inside this folder (nothing is written to the C: drive).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$root = $PSScriptRoot
foreach ($d in ".hf", ".cache", ".pip-cache", ".npm-cache", ".tmp") { New-Item -ItemType Directory -Force -Path (Join-Path $root $d) | Out-Null }
$env:HF_HOME = Join-Path $root ".hf"
$env:HF_HUB_CACHE = Join-Path $root ".hf\hub"
$env:TORCH_HOME = Join-Path $root ".hf\torch"
$env:XDG_CACHE_HOME = Join-Path $root ".cache"
$env:CUDA_CACHE_PATH = Join-Path $root ".cache\nv"
$env:PIP_CACHE_DIR = Join-Path $root ".pip-cache"
$env:npm_config_cache = Join-Path $root ".npm-cache"
$env:TEMP = Join-Path $root ".tmp"
$env:TMP = $env:TEMP

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[bookrag] First run: creating the Python environment (a few minutes)..." -ForegroundColor Cyan
    $base = (Get-Command py -ErrorAction SilentlyContinue)
    if ($base) { & py -3.11 -m venv .venv } else { & python -m venv .venv }
    & $py -m pip install --upgrade pip --quiet
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        Write-Host "[bookrag] NVIDIA GPU found: installing CUDA PyTorch" -ForegroundColor Cyan
        & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu130 --quiet
    }
    & $py -m pip install -r requirements-ingest.txt --quiet
}

& $py -m bookrag @args
