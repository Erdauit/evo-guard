#!/usr/bin/env bash
# Inkling 2 Mini as the meta-agent on a 16 GB GPU: search, held-out test, transfer test on EAEU Guardrail Bench.
# Needs scripts/inkling_server.sh running on port 8091. Resumable: repeat the same command after a crash.
#   PY=path/to/python bash scripts/run_gpu16_inkling.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
SEEDS=${SEEDS:-"0 1 2"}
GENS=${GENS:-3}
main=configs/gpu16_inkling.yaml
eaeu=configs/gpu16_eaeu.yaml     # only the data and the guards' tools matter here, not the meta-agent

echo "=== search -> runs/gpu16_inkling ($(date +%H:%M))"
"$PY" -m evoguard evolve -c $main --seeds $SEEDS --generations "$GENS"
echo "=== held-out test ($(date +%H:%M))"
"$PY" -m evoguard evaluate -c $main --run runs/gpu16_inkling --split test --top 3
"$PY" -m evoguard report -c $main --runs runs/gpu16_inkling
echo "=== EAEU Guardrail Bench ($(date +%H:%M))"
"$PY" -m evoguard evaluate -c $eaeu --run runs/gpu16_inkling --split test --tag eaeu --top 1
echo "=== done ($(date +%H:%M))"
