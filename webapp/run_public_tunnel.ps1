$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$LocalBin = Join-Path $RepoRoot ".tools\cloudflared.exe"

if (Test-Path $LocalBin) {
    $Bin = $LocalBin
} elseif (Get-Command cloudflared -ErrorAction SilentlyContinue) {
    $Bin = "cloudflared"
} else {
    Write-Error "Chua thay cloudflared.exe tai $LocalBin. Tai tu https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    exit 1
}

Write-Host ""
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  Mo Cloudflare Quick Tunnel -> http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  Copy dong link https://xxxx.trycloudflare.com ben duoi de gui!" -ForegroundColor Yellow
Write-Host "  (Nho chay .\webapp\run_demo.ps1 o cua so PowerShell thu 1 truoc)" -ForegroundColor DarkGray
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ""

& $Bin tunnel --url http://127.0.0.1:8000
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[Fallback] Cloudflare bi gioi han 429 -> chuyen sang localhost.run (SSH HTTPS)..." -ForegroundColor Yellow
    Write-Host "Copy link https://xxxx.lhr.life hien ra ben duoi:" -ForegroundColor Green
    ssh -o StrictHostKeyChecking=accept-new -R 80:127.0.0.1:8000 nokey@localhost.run
}
