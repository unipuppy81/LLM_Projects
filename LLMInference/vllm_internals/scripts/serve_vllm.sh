#!/usr/bin/env bash
# 기존 vLLM 0.10.2 소스 빌드 환경에서 실행한다.
set -euo pipefail
export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
exec vllm serve "${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 2048 \
  --gpu-memory-utilization 0.7 --max-num-seqs 1 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --no-enable-prefix-caching --enforce-eager --generation-config vllm
