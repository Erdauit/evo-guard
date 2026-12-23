#!/usr/bin/env bash
# 16 GB GPU: 14B meta-agent under the setup of README 4.4, held-out test, then the transfer test on EAEU Guardrail
# Bench (Kazakh and Russian). Resumable: repeat the same command after a crash.
#   PY=path/to/python bash scripts/run_gpu16.sh
# The Ollama server must run with OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 (see configs/gpu16.yaml).
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
SEEDS=${SEEDS:-"0 1 2"}
GENS=${GENS:-5}
main=configs/gpu16.yaml
eaeu=configs/gpu16_eaeu.yaml

echo "=== search -> runs/gpu16_14b ($(date +%H:%M))"
"$PY" -m evoguard evolve -c $main --seeds $SEEDS --generations "$GENS"
echo "=== held-out test ($(date +%H:%M))"
"$PY" -m evoguard evaluate -c $main --run runs/gpu16_14b --split test --top 3
"$PY" -m evoguard report -c $main --runs runs/gpu16_14b
echo "=== EAEU Guardrail Bench ($(date +%H:%M))"
[ -f data/processed_eaeu/test.jsonl ] || "$PY" -m evoguard prepare-data -c $eaeu
"$PY" -m evoguard evaluate -c $eaeu --run runs/gpu16_14b --split test --tag eaeu --top 1
echo "=== done ($(date +%H:%M))"
