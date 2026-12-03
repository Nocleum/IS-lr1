#!/usr/bin/env bash
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-27500}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
PORT="${PORT:-8000}"
PREFIX_ARGS=()
if [[ "${VLLM_PREFIX_CACHING:-1}" == "0" ]]; then
  PREFIX_ARGS+=(--no-enable-prefix-caching)
fi
mkdir -p server/logs
echo "Starting vLLM model=$MODEL max_model_len=$MAX_MODEL_LEN prefix_caching=${VLLM_PREFIX_CACHING:-1}"
vllm serve "$MODEL" \
  --dtype half \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --port "$PORT" \
  "${PREFIX_ARGS[@]}" 2>&1 | tee "server/logs/vllm.log"
