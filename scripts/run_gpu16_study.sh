#!/usr/bin/env bash
# The local study (scripts/run_local_study.sh) with the 14B meta-agent on a 16 GB GPU: full method and 7 ablations,
# 3 seeds x 5 generations each, held-out test, then the study across them and, if present, the confirmation runs
# (runs/gpu16_14b) and the Inkling runs (runs/gpu16_inkling). Resumable: repeat the same command after a crash.
#   PY=path/to/python bash scripts/run_gpu16_study.sh
# The same study with Inkling 2 Mini (much slower; needs scripts/inkling_server.sh):
#   BASE=configs/gpu16_inkling_full.yaml TAG=gpu16_inkling ABLATIONS="weak_archive no_knowledge" bash scripts/run_gpu16_study.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
SEEDS=${SEEDS:-"0 1 2"}
GENS=${GENS:-5}
ABLATIONS=${ABLATIONS:-"no_knowledge no_selection weak_archive no_reflexion lambda1 lambda4 selection_all"}
BASE=${BASE:-configs/gpu16_full.yaml}
TAG=${TAG:-gpu16}          # runs go to runs/${TAG}_full and runs/${TAG}_abl_<ablation>
CONFIRM=${CONFIRM:-runs/gpu16_14b}

echo "=== full method -> runs/${TAG}_full ($(date +%H:%M))"
"$PY" -m evoguard evolve -c $BASE --seeds $SEEDS --generations "$GENS" || exit 1
"$PY" -m evoguard evaluate -c $BASE --run runs/${TAG}_full --split test --top 3 || exit 1
"$PY" -m evoguard report -c $BASE --runs runs/${TAG}_full

for a in $ABLATIONS; do
  run="${TAG}_abl_$a"
  common=(-c "configs/ablations/$a.yaml" --base $BASE --set "run_name=$run")
  echo "=== ablation $a -> runs/$run ($(date +%H:%M))"
  "$PY" -m evoguard evolve "${common[@]}" --seeds $SEEDS --generations "$GENS" || exit 1
  "$PY" -m evoguard evaluate "${common[@]}" --run "runs/$run" --split test --top 1 || exit 1
  "$PY" -m evoguard report "${common[@]}" --runs "runs/$run"
done

extra=()
[ -d "$CONFIRM" ] && extra+=(--group "dev_mix=$CONFIRM")
[ -d runs/gpu16_inkling ] && extra+=(--group inkling=runs/gpu16_inkling)
"$PY" -m evoguard study --full runs/${TAG}_full --prefix runs/${TAG}_abl_ "${extra[@]}"
echo "=== done ($(date +%H:%M))"
