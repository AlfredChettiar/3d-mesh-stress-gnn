@echo off
rem Full training campaign (about 5 hours with default budgets). Keep the laptop plugged in and awake.
rem Optional: run_all.bat 20 45   = minutes per run for D1-D5, and for D6.
cd /d "%~dp0"
if "%1"=="" (set M=20) else (set M=%1)
if "%2"=="" (set M6=45) else (set M6=%2)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" -Minutes %M% -MinutesD6 %M6%
pause
