#!/usr/bin/env bash
# Fully local study (no API keys): the full method and every ablation, 3 seeds x 5 generations each,
# then held-out test evaluation and a report per configuration. Resumable: re-run after a crash.
#   bash scripts/run_local_study.sh            (about 7-9 hours on one 8 GB GPU)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
SEEDS=${SEEDS:-"0 1 2"}
GENS=${GENS:-5}
ABLATIONS=${ABLATIONS:-"no_knowledge no_selection weak_archive no_reflexion lambda1 lambda4 selection_all"}

echo "=== full method -> runs/local_check ($(date +%H:%M))"
$PY -m evoguard evolve -c configs/local_check.yaml --seeds $SEEDS --generations "$GENS" || exit 1
$PY -m evoguard evaluate -c configs/local_check.yaml --run runs/local_check --split test --top 3 || exit 1
$PY -m evoguard report -c configs/local_check.yaml --runs runs/local_check

for a in $ABLATIONS; do
  run="local_abl_$a"
  common=(-c "configs/ablations/$a.yaml" --base configs/local_check.yaml --set "run_name=$run")
  echo "=== ablation $a -> runs/$run ($(date +%H:%M))"
  $PY -m evoguard evolve "${common[@]}" --seeds $SEEDS --generations "$GENS" || exit 1
  $PY -m evoguard evaluate "${common[@]}" --run "runs/$run" --split test --top 1 || exit 1
  $PY -m evoguard report "${common[@]}" --runs "runs/$run"
done

# ablation study (figures, study.md) and the paper's tables, figures and numbers
extra=(); [ -d runs/local_mix ] && extra=(--group dev_mix=runs/local_mix)   # confirmation run, if done
$PY -m evoguard study --full runs/local_check --prefix runs/local_abl_ "${extra[@]}"
$PY -m evoguard paper --runs runs/local_check --study runs/local_check_study --out paper
echo "=== done ($(date +%H:%M))"
