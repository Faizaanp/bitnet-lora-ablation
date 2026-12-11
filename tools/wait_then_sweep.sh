#!/bin/bash
# Wait for B1 run 1 to finish (metrics.json), then run the remaining 8 configs.
# Chained so the GPU never idles between runs.
set -u
RUN1=/content/runs/bitnet_r4_all_lr1e4/metrics.json
while [ ! -f "$RUN1" ]; do
  sleep 120
done
echo "[chain] run 1 complete at $(date -u +%H:%M:%S), starting remaining configs"
cd /content/bitnet_v2 || exit 1
exec python -u notebooks/b1_local_runner.py
