@echo off
title Clear saved GitHub login (wrong account)
color 0E
cls
echo.
echo This removes common Windows-stored GitHub logins so the NEXT
echo git push asks you to sign in again (use i-ayaan).
echo.
pause
echo Trying credential-manager erase...
cd /d "c:\FYP"
(
echo host=github.com
echo protocol=https
echo.
) | git credential reject
echo Done reject.
echo.
echo Also open:  Credential Manager  -  Windows Credentials
echo Remove any "github.com" or "git:" entries manually.
echo.
pause
