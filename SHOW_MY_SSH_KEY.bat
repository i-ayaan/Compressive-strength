@echo off
title Copy this into GitHub - SSH keys
if not exist "%USERPROFILE%\.ssh\id_ed25519.pub" (
  echo No key. Run in PowerShell:
  echo   ssh-keygen -t ed25519 -f "$env:USERPROFILE\.ssh\id_ed25519" -N "\"\""
  pause
  exit /b 1
)
type "%USERPROFILE%\.ssh\id_ed25519.pub"
echo.
echo.
echo ^>^> Open: https://github.com/settings/ssh/new
echo ^>^> Paste the line above, save, then:
echo     git remote set-url origin git@github.com:i-ayaan/Compressive-strength.git
echo     git push -u origin main
pause
