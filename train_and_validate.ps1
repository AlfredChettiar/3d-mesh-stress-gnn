# Train one model locally, then validate it on blind-test meshes (never used for training or model selection).
# Results: runs\<pack>\<model>\<run_id>\ (training) and validation\<pack>_<model>_<run_id>\ (HyperView files + summary).
param([string]$Pack = "d1", [string]$Model = "transolver", [int]$Minutes = 45, [string]$Blind = "d1,d4")
Set-Location -Path $PSScriptRoot
$vp = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path logs | Out-Null
function Note($m) { $line = "$(Get-Date -Format 'HH:mm:ss') $m"; Write-Host $line; Add-Content -Path logs\campaign.log -Value $line -Encoding utf8 }
Note "train+validate start: $Pack $Model, $Minutes min, blind packs $Blind"
& $vp -m tests.run
if ($LASTEXITCODE -ne 0) { Note "TESTS FAILED - stopping (see logs\tests.log)"; exit 1 }
& $vp -m src.nn.train --pack $Pack --model $Model --epochs 5000 --max-minutes $Minutes
if ($LASTEXITCODE -ne 0) { Note "TRAINING FAILED (exit $LASTEXITCODE)"; exit 1 }
$run = Get-ChildItem "runs\$Pack\$Model" -Directory | Where-Object { Test-Path (Join-Path $_.FullName "metrics.json") } |
       Sort-Object LastWriteTime | Select-Object -Last 1
$out = "validation\$($Pack)_$($Model)_$($run.Name)"
Note "training done: $($run.Name); validating on blind packs $Blind -> $out"
& $vp predict.py --blind $Blind --model (Join-Path $run.FullName "model.pt") --out $out
Note "train+validate finished (exit $LASTEXITCODE) - open $out\summary.md"
