@echo off
rem Usage: train.bat <pack d1..d6> <transolver|mgn> [extra args, e.g. --smoke or --seed 1]
rem Shows progress and writes logs\train_<pack>_<model><args>.log for Claude to read.
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\train_%1_%2%3%4.log
powershell -NoProfile -Command "& '.venv\Scripts\python.exe' -m src.nn.train --pack %1 --model %2 %3 %4 %5 %6 2>&1 | Tee-Object -FilePath '%LOG%'"
echo Log saved to %LOG%
