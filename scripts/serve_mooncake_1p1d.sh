#!/usr/bin/env bash
set -euo pipefail

# Launch 1P1D (Prefill on GPU 0, Decode on GPU 1) with vLLM 0.6.6 + MooncakeConnector (TCP).
# This is a template for a true Mooncake PD run. It requires mooncake_vllm_adaptor to be
# installed in the Python environment and a Mooncake transfer-engine config JSON whose
# prefill_url/decode_url point at the two vLLM ports below. That package is not present in
# the current lab environment, so this script has not been run end-to-end there.
#
# Config JSON fields consumed by vllm.distributed.kv_transfer.kv_pipe.mooncake_pipe:
#   {"prefill_url": "127.0.0.1:8000", "decode_url": "127.0.0.1:8001",
#    "metadata_backend": "etcd", "metadata_server": "<host:port>",
#    "protocol": "tcp", "device_name": ""}
#
# Usage:
#   MODEL_PATH=/home/lzd/lijiale/models/Qwen2.5-7B-Instruct \
#   MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json \
#   scripts/serve_mooncake_1p1d.sh

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to local model directory}"
MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:?set MOONCAKE_CONFIG_PATH to a Mooncake config JSON}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
LOG_DIR="${LOG_DIR:-/home/lzd/lijiale/logs/sloserve_mooncake}"
PREFILL_PORT="${PREFILL_PORT:-8000}"
DECODE_PORT="${DECODE_PORT:-8001}"
KV_BUFFER_BYTES="${KV_BUFFER_BYTES:-4000000000}"

mkdir -p "$LOG_DIR"
export MOONCAKE_CONFIG_PATH

echo "Launching Prefill replica (GPU 0, port ${PREFILL_PORT})..."
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$PREFILL_PORT" \
  --dtype half --gpu-memory-utilization 0.80 --max-model-len 4096 --max-num-seqs 32 \
  --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_producer\",\"kv_rank\":0,\"kv_buffer_size\":${KV_BUFFER_BYTES}}" \
  > "${LOG_DIR}/vllm-prefill-gpu0.log" 2>&1 < /dev/null &
disown || true

echo "Launching Decode replica (GPU 1, port ${DECODE_PORT})..."
CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 --port "$DECODE_PORT" \
  --dtype half --gpu-memory-utilization 0.80 --max-model-len 4096 --max-num-seqs 32 \
  --enforce-eager \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_consumer\",\"kv_rank\":1,\"kv_buffer_size\":${KV_BUFFER_BYTES}}" \
  > "${LOG_DIR}/vllm-decode-gpu1.log" 2>&1 < /dev/null &
disown || true

echo "1P1D launched. Verify with:"
echo "  curl -sf http://127.0.0.1:${PREFILL_PORT}/health && curl -sf http://127.0.0.1:${DECODE_PORT}/health"
