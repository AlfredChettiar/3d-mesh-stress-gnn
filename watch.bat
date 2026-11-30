@echo off
rem Live training monitor (read-only). Close the plot window to stop it.
cd /d "%~dp0"
.venv\Scripts\python.exe -m scripts.watch_training
