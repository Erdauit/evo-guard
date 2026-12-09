#!/usr/bin/env bash
# Confirmation run for the deployment-weighted selection rule (configs/dev_mix.yaml): the full method with dev
# reweighted to the train split's mixture, same seeds and budget as runs/local_check, then test and report.
#   bash scripts/run_local_mix.sh            (about 2-3 hours on one 8 GB GPU; resumable)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
SEEDS=${SEEDS:-"0 1 2"}
GENS=${GENS:-5}
common=(-c configs/dev_mix.yaml --base configs/local_check.yaml --set run_name=local_mix)

echo "=== full method, deployment-weighted dev -> runs/local_mix ($(date +%H:%M))"
$PY -m evoguard evolve "${common[@]}" --seeds $SEEDS --generations "$GENS" || exit 1
$PY -m evoguard evaluate "${common[@]}" --run runs/local_mix --split test --top 3 || exit 1
$PY -m evoguard report "${common[@]}" --runs runs/local_mix
# the study (ablations + this confirmation, if the ablation runs exist) and the paper assets
$PY -m evoguard study --full runs/local_check --prefix runs/local_abl_ --group dev_mix=runs/local_mix
$PY -m evoguard paper --runs runs/local_check --study runs/local_check_study --out paper
echo "=== done ($(date +%H:%M))"
