# W13: ablations. Each ablation config inherits configs/default.yaml and changes one thing.
# The LLM cache is shared, so seed guards and repeated model calls are not paid for twice.
param(
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Generations = 10,
    [string[]]$Ablations = @("no_knowledge", "no_selection", "selection_all", "weak_archive", "no_reflexion")
)
$ErrorActionPreference = "Stop"
$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }

foreach ($a in $Ablations) {
    $cfg = "configs/ablations/$a.yaml"
    foreach ($s in $Seeds) {
        & $py -m evoguard evolve -c $cfg --seed $s --generations $Generations
        if ($LASTEXITCODE -ne 0) { throw "evolve failed: $a seed $s" }
    }
    & $py -m evoguard evaluate -c $cfg --run "runs/abl_$a" --split test --top 1
    & $py -m evoguard report -c $cfg --runs "runs/abl_$a"
}
