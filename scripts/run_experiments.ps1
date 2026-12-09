# W11-12: main experiment = 3 seeds x 10 generations, then held-out evaluation and the report.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts/run_experiments.ps1 [-Config configs/default.yaml]
param(
    [string]$Config = "configs/default.yaml",
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Generations = 10
)
# Failures are detected through $LASTEXITCODE (a "Stop" preference breaks on Python stderr logging in PS 5.1)
$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }

& $py -m evoguard check -c $Config
& $py -m evoguard baselines -c $Config --split dev
foreach ($s in $Seeds) {
    # resumable: re-running continues from the last finished generation
    & $py -m evoguard evolve -c $Config --seed $s --generations $Generations
    if ($LASTEXITCODE -ne 0) { throw "evolve failed for seed $s" }
}
$runName = (& $py -c "from evoguard.config import load_config; print(load_config('$Config')['run_name'])").Trim()
& $py -m evoguard evaluate -c $Config --run "runs/$runName" --split test --top 3
& $py -m evoguard report -c $Config --runs "runs/$runName"
Write-Host "Done. Report: runs/$runName/report/report.md"
