@echo off
title Easy push to GitHub
cd /d "c:\FYP"
color 0A
cls
echo.
echo  === WHY "remote add" FAILS ===
echo  You already have "origin". Skip "git remote add".
echo  To use SSH instead of HTTPS, run ONCE:
echo    git remote set-url origin git@github.com:i-ayaan/Compressive-strength.git
echo  SSH only works AFTER you add your SSH public key on GitHub.com
echo    Settings ^> SSH and GPG keys ^> New SSH key
echo.
echo  === EASIEST: stay on HTTPS (current) ===
echo  Next: git will ask you to sign in in the browser OR username + token.
echo.
pause

git branch -M main
git add -A
git status
git commit -m "Add helper scripts and updates" 2>nul
echo.
echo Pushing...
git push -u origin main
echo.
if errorlevel 1 (
  echo.
  echo FAILED? Run CLEAR_OLD_GITHUB_LOGIN.bat then try again.
  echo Or: GitHub - Settings - SSH keys - paste key from SHOW_MY_SSH_KEY.bat
)
pause
