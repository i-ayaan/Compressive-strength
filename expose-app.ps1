# Public URL for your local Streamlit (ngrok). Run AFTER:  python -m streamlit run app.py
# Usage:  .\expose-app.ps1

$api = "http://127.0.0.1:4040/api/tunnels"
try {
    $j = Invoke-RestMethod -Uri $api -TimeoutSec 2
    $url = ($j.tunnels | Where-Object { $_.proto -eq "https" } | Select-Object -First 1).public_url
    if ($url) { Write-Host "Tunnel: $url" -ForegroundColor Green; exit 0 }
} catch { }

Write-Host "Starting ngrok..." -ForegroundColor Cyan
Start-Process -FilePath "ngrok" -ArgumentList "http","8501" -WindowStyle Minimized
Start-Sleep -Seconds 4
$j = Invoke-RestMethod -Uri $api
$url = ($j.tunnels | Where-Object { $_.proto -eq "https" } | Select-Object -First 1).public_url
Write-Host "Open: $url" -ForegroundColor Green
Write-Host "Inspector: http://127.0.0.1:4040" -ForegroundColor DarkGray
