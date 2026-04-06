# Run in PowerShell:  cd c:\FYP  ;  .\login-github.ps1
# Easiest: GitHub CLI opens the browser once, then git push works.

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=== 1) SSH key (if not added on GitHub yet) ===" -ForegroundColor Cyan
$pub = "$env:USERPROFILE\.ssh\id_ed25519.pub"
if (Test-Path $pub) {
    Write-Host "Copy this line → GitHub.com → Settings → SSH and GPG keys → New SSH key" -ForegroundColor Yellow
    Write-Host ""
    Get-Content $pub
    Write-Host ""
    try {
        Get-Content $pub -Raw | Set-Clipboard
        Write-Host "(Copied public key to clipboard.)" -ForegroundColor Green
    } catch { }
} else {
    Write-Host "No key at $pub — run: ssh-keygen -t ed25519 -f `$env:USERPROFILE\.ssh\id_ed25519 -N `\"`"" -ForegroundColor Red
}

Write-Host ""
Write-Host "=== 2) Start ssh-agent + add key (this session) ===" -ForegroundColor Cyan
$svc = Get-Service ssh-agent -ErrorAction SilentlyContinue
if ($svc) {
    if ($svc.Status -ne "Running") {
        Set-Service -Name ssh-agent -StartupType Manual -ErrorAction SilentlyContinue
        Start-Service ssh-agent -ErrorAction SilentlyContinue
    }
    ssh-add "$env:USERPROFILE\.ssh\id_ed25519" 2>$null
    ssh-add -l
}

Write-Host ""
Write-Host "=== 3) Git: remember HTTPS login in Windows (browser / token) ===" -ForegroundColor Cyan
git config --global credential.helper manager
git config --global credential.https://github.com.helper manager
Write-Host "credential.helper = manager (Git Credential Manager)" -ForegroundColor Green

Write-Host ""
Write-Host "=== 4) Install GitHub CLI (optional, best UX) ===" -ForegroundColor Cyan
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    Write-Host "Installing GitHub CLI via winget..."
    winget install --id GitHub.cli -e --source winget --accept-package-agreements --accept-source-agreements
}
if (Get-Command gh -ErrorAction SilentlyContinue) {
    Write-Host "Run next (interactive, opens browser):" -ForegroundColor Yellow
    Write-Host "  gh auth login -h github.com -p https -w" -ForegroundColor White
    Write-Host ""
    $run = Read-Host "Run gh auth login now? (y/n)"
    if ($run -eq "y" -or $run -eq "Y") {
        gh auth login -h github.com -p https -w
    }
} else {
    Write-Host "winget not available — install GitHub CLI from: https://cli.github.com/" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== 5) Use HTTPS for easiest push (after gh auth login) ===" -ForegroundColor Cyan
Write-Host "  git -C c:\FYP remote set-url origin https://github.com/i-ayaan/Compressive-strength.git" -ForegroundColor White

Write-Host ""
Write-Host "=== 6) Test ===" -ForegroundColor Cyan
Write-Host "  SSH:  ssh -T git@github.com" -ForegroundColor White
Write-Host "  Push: git -C c:\FYP push -u origin main" -ForegroundColor White
Write-Host ""
