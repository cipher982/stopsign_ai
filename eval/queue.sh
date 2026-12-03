#!/usr/bin/env bash
# Run detector jobs ("model config" per line) sequentially on one GPU; skip ones already cached.
# Usage: queue.sh <gpu> <jobfile>
set -u
GPU=$1; JOBS=$2
cd /scratch/agents/stopsign-eval/weights
export TMPDIR=/scratch/agents/stopsign-eval/tmp YOLO_CONFIG_DIR=/scratch/agents/stopsign-eval/tmp/yolo
while read -r model cfg; do
  [ -z "$model" ] && continue
  [ -f "../dets/${model}__${cfg}.parquet" ] && { echo "skip $model $cfg"; continue; }
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 \
    ../.venv/bin/python ../code/run_detect.py "$model" "$cfg" --device "$GPU" 2>&1 | grep -E "dets over|Error|Traceback|error" || echo "FAILED $model $cfg"
done < "$JOBS"
echo "QUEUE $GPU DONE"
