#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."


export CUDA_VISIBLE_DEVICES="${QWEN_GPU:-0}"
export TOKENIZERS_PARALLELISM=false
vllm serve "$(pwd)/models/Qwen2.5-7B-Instruct" \
  --served-model-name Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port "${QWEN_PORT:-8000}" \
  --dtype auto --max-model-len "${QWEN_MAX_LEN:-8192}" \
  --gpu-memory-utilization "${QWEN_GPU_UTIL:-0.55}" \
  --max-num-seqs "${QWEN_NUM_SEQS:-4}"
