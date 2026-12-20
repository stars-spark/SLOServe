#!/usr/bin/env bash
set -euo pipefail

# Launch 1P1D (Prefill on GPU 0, Decode on GPU 1) using vLLM + official Mooncake KV Connector (TCP).
# Reuses official Mooncake TransferEngine instead of reimplementing KV transport.
# Usage:
#   MODEL_PATH=/home/lzd/lijiale/models/Qwen2.5-7B-Instruct \
#   MOONCAKE_CONFIG=/home/lzd/lijiale/work/SLOServe/configs/mooncake_tcp.json \
#   scripts/serve_mooncake_1p1d.sh

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to local model directory}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
LOG_DIR="${LOG_DIR:-/home/lzd/lijiale/logs/sloserve_mooncake}"
PREFILL_PORT="${PREFILL_PORT:-8000}"
DECODE_PORT="${DECODE_PORT:-8001}"
KV_BUFFER_BYTES="${KV_BUFFER_BYTES:-4000000000}"

mkdir -p "$LOG_DIR"

echo "Launching Prefill replica (GPU 0, port ${PREFILL_PORT})..."
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$PREFILL_PORT" \
  --dtype half --gpu-memory-utilization 0.80 --max-model-len 4096 --max-num-seqs 32 \
  --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_producer\",\"kv_buffer_size\":${KV_BUFFER_BYTES}}" \
  > "${LOG_DIR}/vllm-prefill-gpu0.log" 2>&1 < /dev/null &
disown || true

echo "Launching Decode replica (GPU 1, port ${DECODE_PORT})..."
CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$DECODE_PORT" \
  --dtype half --gpu-memory-utilization 0.80 --max-model-len 4096 --max-num-seqs 32 \
  --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_consumer\",\"kv_buffer_size\":${KV_BUFFER_BYTES}}" \
  > "${LOG_DIR}/vllm-decode-gpu1.log" 2>&1 < /dev/null &
disown || true

echo "1P1D launched. Verify with:"
echo "  curl -sf http://127.0.0.1:${PREFILL_PORT}/health && curl -sf http://127.0.0.1:${DECODE_PORT}/health"
