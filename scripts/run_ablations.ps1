# W13: ablations. Each config in configs/ablations/ changes exactly one thing relative to its parent config.
# The LLM cache is shared, so seed guards and repeated model calls are not paid for twice.
#
#   API setup (configs/default.yaml):
#     powershell -ExecutionPolicy Bypass -File scripts/run_ablations.ps1
#   Fully local (configs/local_check.yaml, no API keys), 3 seeds x 5 generations:
#     powershell -ExecutionPolicy Bypass -File scripts/run_ablations.ps1 -Base configs/local_check.yaml -Prefix local_abl_ -Generations 5 -Full runs/local_check
param(
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Generations = 10,
    [string[]]$Ablations = @("no_knowledge", "no_selection", "weak_archive", "no_reflexion", "lambda1", "lambda4", "selection_all"),
    [string]$Base = "",        # parent config to run every ablation on (default: the ablation's own `inherit:`)
    [string]$Prefix = "abl_",  # results go to runs/<Prefix><ablation>/seedN
    [string]$Full = ""         # run group of the full method to compare against (e.g. runs/local_check)
)
# No "Stop" preference: Python logs to stderr, which Windows PowerShell 5.1 turns into terminating errors
# when output is redirected. Failures are detected through $LASTEXITCODE instead.
$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }

foreach ($a in $Ablations) {
    $run = "$Prefix$a"
    $common = @("-c", "configs/ablations/$a.yaml", "--set", "run_name=$run")
    if ($Base) { $common += @("--base", $Base) }
    Write-Host "=== ablation $a -> runs/$run ($(Get-Date -Format HH:mm))"
    & $py -m evoguard evolve @common --seeds $Seeds --generations $Generations
    if ($LASTEXITCODE -ne 0) { throw "evolve failed: $a" }
    & $py -m evoguard evaluate @common --run "runs/$run" --split test --top 1
    if ($LASTEXITCODE -ne 0) { throw "evaluate failed: $a" }
    & $py -m evoguard report @common --runs "runs/$run"
}

# Full method vs every ablation, seed for seed: figures + study.md in runs/<Full>_study
if ($Full) {
    & $py -m evoguard study --full $Full --prefix "runs/$Prefix"
}
