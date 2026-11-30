@echo off
rem Train locally, then validate on unseen (blind-test) meshes and write HyperView files.
rem Usage: train_and_validate.bat [pack] [model] [minutes] [blind packs]
rem   train_and_validate.bat                         -> d1 transolver 45 min, validate on D1+D4 blind meshes
rem   train_and_validate.bat d1 mgn 60
cd /d "%~dp0"
if "%1"=="" (set P=d1) else (set P=%1)
if "%2"=="" (set MO=transolver) else (set MO=%2)
if "%3"=="" (set MI=45) else (set MI=%3)
if "%4"=="" (set B=d1,d4) else (set B=%4)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0train_and_validate.ps1" -Pack %P% -Model %MO% -Minutes %MI% -Blind "%B%"
pause
