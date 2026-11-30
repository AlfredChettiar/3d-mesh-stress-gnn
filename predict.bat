@echo off
rem Apply a trained model to a mesh and write HyperView files. Example:
rem   predict.bat --case train\plate-with-hole-nafems-d4-train-v1\cases\case3_Train412
cd /d "%~dp0"
.venv\Scripts\python.exe predict.py %*
pause
