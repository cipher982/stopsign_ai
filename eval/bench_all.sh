#!/usr/bin/env bash
# CPU benchmark sweep. Today's production arm first, then every candidate on 4 pinned threads.
cd /scratch/agents/stopsign-eval/weights
export TMPDIR=/scratch/agents/stopsign-eval/tmp YOLO_CONFIG_DIR=/scratch/agents/stopsign-eval/tmp/yolo OMP_NUM_THREADS=4
PY="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 ../.venv/bin/python ../code/bench_cpu.py"
$PY yolo11l full@640 --default-ort
$PY yolo11l full@640 --threads 8 --cores 0-7
for m in yolo11n yolo11s yolo11m yolo11l yolo26n yolo26s yolo26m yolo26l yolov8n yolov8s yolov9t yolov9s yolov10n yolov10s; do
  for c in full@640 roi@320x640 roi@384x800 roi@448x928; do
    $PY $m $c --threads 4 --cores 0-3 2>&1 | grep '^{' || echo "FAILED $m $c"
  done
done
for m in rfdetr-nano rfdetr-small rfdetr-medium; do
  $PY $m roi@native --threads 4 --cores 0-3 2>&1 | grep '^{' || echo "FAILED $m roi@native"
done
echo BENCH DONE
