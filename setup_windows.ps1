# One-time Windows setup: .venv + CPU PyTorch + requirements + tests. Live output, also logged.
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
Start-Transcript -Path logs\setup_windows.log -Force | Out-Null
if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py"; $pa = @("-3") } else { $py = "python"; $pa = @() }
Write-Host "== Python"; & $py @pa --version
if (-not (Test-Path .venv\Scripts\python.exe)) { & $py @pa -m venv .venv }
$vp = ".venv\Scripts\python.exe"
Write-Host "== pip + requirements"
& $vp -m pip install --upgrade pip --no-compile
& $vp -m pip install -r requirements-dev.txt --no-compile
Write-Host "== PyTorch (CPU)"
& $vp -c "import torch; print('torch import OK', torch.__version__)" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $vp -m pip install torch --index-url https://download.pytorch.org/whl/cpu --no-compile --force-reinstall --no-deps
    & $vp -m pip install torch --index-url https://download.pytorch.org/whl/cpu --no-compile
}
& $vp -c "import torch, os; print('TORCH_OK', torch.__version__, 'threads', torch.get_num_threads(), 'cpus', os.cpu_count())"
Write-Host "== Tests"
& $vp -m tests.run
Stop-Transcript | Out-Null
Write-Host "`nSetup finished. Next run:  train.bat d1 transolver --smoke"
