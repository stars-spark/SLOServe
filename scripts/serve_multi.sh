#!/usr/bin/env bash
set -euo pipefail

# Launch two independent vLLM replicas on dual V100S (32 GB) GPUs for SLOServe multi-replica routing.
# Usage:
#   MODEL_PATH=/home/lzd/lijiale/models/Qwen2.5-7B-Instruct \
#   LOG_DIR=/home/lzd/lijiale/logs/sloserve \
#   scripts/serve_multi.sh

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to local Qwen2.5-7B-Instruct or HF repo id}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
LOG_DIR="${LOG_DIR:-/tmp/sloserve-multi}"
PORT0="${PORT0:-8000}"
PORT1="${PORT1:-8001}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"

mkdir -p "$LOG_DIR"

launch_replica() {
  local gpu_id="$1"
  local port="$2"
  local log_file="$LOG_DIR/vllm-replica-gpu${gpu_id}-p${port}.log"
  echo "Starting vLLM replica on GPU ${gpu_id}, port ${port} -> ${log_file}"
  CUDA_VISIBLE_DEVICES="$gpu_id" setsid nohup vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host 127.0.0.1 \
    --port "$port" \
    --dtype half \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --enable-prefix-caching \
    --enforce-eager \
    > "$log_file" 2>&1 < /dev/null &
  disown || true
}

launch_replica "$GPU0" "$PORT0"
launch_replica "$GPU1" "$PORT1"

echo "Launched both replicas. Verify readiness with:"
echo "  curl -sf http://127.0.0.1:${PORT0}/health && curl -sf http://127.0.0.1:${PORT1}/health"
