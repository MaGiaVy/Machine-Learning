$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$LocalHfCache = Join-Path $RepoRoot ".hf_cache"
if ((Test-Path $LocalHfCache) -and -not $env:HF_HOME) {
    $env:HF_HOME = $LocalHfCache
}
if (-not $env:HF_HUB_DISABLE_XET) {
    $env:HF_HUB_DISABLE_XET = "1"
}

$FrontendDir = Join-Path $PSScriptRoot "frontend"
$DistIndex = Join-Path $FrontendDir "dist\index.html"

if (-not (Test-Path $DistIndex)) {
    if ((Test-Path (Join-Path $FrontendDir "node_modules")) -and (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Host "[VoC-Insight] Chua thay frontend/dist -> dang chay npm run build..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            npm run build
        } finally {
            Pop-Location
        }
    } else {
        Write-Warning "Frontend chua build (thieu webapp/frontend/dist/index.html). Chay: cd webapp/frontend; npm install; npm run build"
    }
}

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  VoC-Insight v4.4 Research Demo" -ForegroundColor Cyan
Write-Host "  Web UI : http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  API Doc: http://127.0.0.1:8000/docs" -ForegroundColor Green
if ($env:HF_HOME) { Write-Host "  HF_HOME: $env:HF_HOME" -ForegroundColor DarkGray }
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""

python -m uvicorn webapp.backend.app.main:app --host 127.0.0.1 --port 8000
