@echo off
rem Training campaign. Usage: run_all.bat [minutes] [minutes_d6_or_all] [packs] [models]
rem   run_all.bat                     -> D1..D6, both models, 20 / 45 min
rem   run_all.bat 60 45 d1            -> D1 head-to-head, 60 min per model
rem   run_all.bat 0 240 all transolver -> one joint model on all packs, 4 h
rem Keep the laptop plugged in and awake.
cd /d "%~dp0"
if "%1"=="" (set M=20) else (set M=%1)
if "%2"=="" (set M6=45) else (set M6=%2)
if "%3"=="" (set P=d1,d2,d3,d4,d5,d6) else (set P=%3)
if "%4"=="" (set MO=transolver,mgn) else (set MO=%4)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" -Minutes %M% -MinutesD6 %M6% -Packs "%P%" -Models "%MO%"
pause
