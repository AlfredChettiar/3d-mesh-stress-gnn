@echo off
rem One-time setup (runs setup_windows.ps1 with live output; log in logs\setup_windows.log)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
pause
