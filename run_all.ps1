# Full comparison campaign: tests, then Transolver and MeshGraphNet on D1-D6 with equal time budgets.
# Every run logs to runs\<pack>\<model>\seed0\train.log; overall progress in logs\campaign.log.
param([int]$Minutes = 20, [int]$MinutesD6 = 45)
Set-Location -Path $PSScriptRoot
$vp = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path logs | Out-Null
function Note($m) { $line = "$(Get-Date -Format 'HH:mm:ss') $m"; Write-Host $line; Add-Content -Path logs\campaign.log -Value $line -Encoding utf8 }
Note "campaign start (budget $Minutes min per run, D6 $MinutesD6 min)"
& $vp -m tests.run
if ($LASTEXITCODE -ne 0) { Note "TESTS FAILED - stopping (see logs\tests.log)"; exit 1 }
Note "tests passed"
foreach ($pack in "d1", "d2", "d3", "d4", "d5", "d6") {
    $budget = if ($pack -eq "d6") { $MinutesD6 } else { $Minutes }
    foreach ($model in "transolver", "mgn") {
        Note "start $pack $model"
        & $vp -m src.nn.train --pack $pack --model $model --epochs 5000 --max-minutes $budget
        Note "end $pack $model (exit $LASTEXITCODE)"
    }
}
& $vp -m scripts.compare_nn
Note "campaign finished - summary in runs\summary.md"
