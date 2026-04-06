# New window: GitHub login in browser, then you can push.
# Do not close this window until login finishes.

$Host.UI.RawUI.WindowTitle = "GitHub login — Compressive-strength"

Write-Host ""
Write-Host "  GIT HUB LOGIN" -ForegroundColor Cyan
Write-Host "  -------------" -ForegroundColor Cyan
Write-Host ""

if (Get-Command gh -ErrorAction SilentlyContinue) {
    Write-Host "Using GitHub CLI (browser will open)..." -ForegroundColor Yellow
    Write-Host "Log in as: i-ayaan (account that owns the repo)" -ForegroundColor Gray
    Write-Host ""
    gh auth login -h github.com -p https -w
    Write-Host ""
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Login OK. Pushing..." -ForegroundColor Green
        Set-Location c:\FYP
        git push -u origin main
    }
} else {
    Write-Host "GitHub CLI (gh) not found." -ForegroundColor Yellow
    Write-Host "Install:  winget install GitHub.cli" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Trying git push — Windows should show login / browser..." -ForegroundColor Yellow
    Set-Location c:\FYP
    git push -u origin main
}

Write-Host ""
Write-Host "Press Enter to close this window." -ForegroundColor DarkGray
Read-Host
