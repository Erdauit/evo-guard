#!/usr/bin/env bash
# Inkling 2 Mini on the llama-server that ships with Ollama: attention and dense layers on the GPU, the
# mixture-of-experts weights of the first N_CPU_MOE layers on the CPU (all of them by default), DFlash draft on the GPU.
#   bash scripts/inkling_server.sh [N_CPU_MOE|all] [PORT]      (configs/inkling_meta.yaml expects port 8091)
# Weights: `ollama pull inkling-2-mini`. Stop it with Ctrl+C before using the GPU for anything else.
LIB="$LOCALAPPDATA/Programs/Ollama/lib/ollama"
BLOBS="$USERPROFILE/.ollama/models/blobs"
MANIFEST="$USERPROFILE/.ollama/models/manifests/registry.ollama.ai/library/inkling-2-mini/latest"
[ -f "$MANIFEST" ] || { echo "run: ollama pull inkling-2-mini"; exit 1; }
blob() {  # path of the layer with the given media type in the Ollama manifest
  local d; d=$(tr ',' '
' < "$MANIFEST" | grep -A1 "\"application/vnd.ollama.image.$1\"" | grep -o 'sha256:[0-9a-f]*' | head -1)
  echo "$BLOBS/${d/:/-}"
}
MODEL=$(blob model)
DRAFT=$(blob draft)
MOE=${1:-all}
PORT=${2:-8091}
CTX=${CTX:-32768}   # Reflexion and debug turns of later generations exceed 16k tokens
if [ "$MOE" = all ]; then moe=(--cpu-moe); else moe=(--n-cpu-moe "$MOE"); fi
export PATH="$LIB/cuda_v13:$LIB:$PATH"
cd "$LIB/cuda_v13"   # ggml looks for backend DLLs (ggml-cuda.dll) next to the exe and in the working directory
exec "$LIB/llama-server.exe" --model "$MODEL" --host 127.0.0.1 --port "$PORT" --no-webui \
  -c "$CTX" -ctk q8_0 -ctv q8_0 -np 1 -ngl 99 "${moe[@]}" -fa on -b 512 -ub 512 \
  --spec-draft-model "$DRAFT" --spec-draft-n-max 4 -ngld 99 --jinja
