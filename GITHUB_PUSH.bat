@echo off
title GitHub push — Compressive-strength
cd /d "c:\FYP"
color 0B
cls
echo.
echo  ============================================================
echo   PUSH TO GITHUB  (i-ayaan / Compressive-strength)
echo  ============================================================
echo.
echo   If push fails with "denied to Saad18819":
echo   1. Press Windows, type:  Credential Manager
echo   2. Windows Credentials  -  find anything with "github"
echo   3. Remove those entries  -  then run this BAT again
echo.
echo   OR use a token (repo must be yours):
echo   GitHub - Settings - Developer settings - Personal access tokens
echo   Generate token with "repo" scope, then run:
echo   git push
echo   Username: i-ayaan   Password: ^<paste token^>
echo.
echo  ============================================================
pause
echo.
echo Running: git push -u origin main
echo.
git push -u origin main
echo.
echo  ------------------------------------------------------------
if errorlevel 1 (
  echo Push failed. Read the error above.
) else (
  echo Push OK.
)
echo  ------------------------------------------------------------
echo.
pause
