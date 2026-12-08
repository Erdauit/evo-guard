#!/usr/bin/env bash
# W11-12 main experiment (Linux/macOS/Colab): 3 seeds x 10 generations, test evaluation, report.
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
GENERATIONS="${GENERATIONS:-10}"
PY="${PY:-python}"

$PY -m evoguard check -c "$CONFIG"
$PY -m evoguard baselines -c "$CONFIG" --split dev
for s in 0 1 2; do
  $PY -m evoguard evolve -c "$CONFIG" --seed "$s" --generations "$GENERATIONS"
done
RUN=$($PY -c "from evoguard.config import load_config; print(load_config('$CONFIG')['run_name'])")
$PY -m evoguard evaluate -c "$CONFIG" --run "runs/$RUN" --split test --top 3
$PY -m evoguard report -c "$CONFIG" --runs "runs/$RUN"
echo "Done. Report: runs/$RUN/report/report.md"
