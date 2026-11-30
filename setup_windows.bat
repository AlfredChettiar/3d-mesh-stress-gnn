@echo off
rem One-time setup on Windows: creates .venv, installs CPU PyTorch + requirements, runs the test suite.
rem Output is also written to logs\setup_windows.log (Claude reads it from there).
cd /d "%~dp0"
if not exist logs mkdir logs
call :main > logs\setup_windows.log 2>&1
type logs\setup_windows.log
echo.
echo Setup finished. Next, run:  train.bat d1 transolver --smoke
pause
exit /b

:main
set PY=python
where py >nul 2>nul && set PY=py -3
echo [python] & %PY% --version
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -c "import torch, os; print('TORCH_OK', torch.__version__, 'threads', torch.get_num_threads(), 'cpus', os.cpu_count())"
.venv\Scripts\python.exe -m tests.run
exit /b
