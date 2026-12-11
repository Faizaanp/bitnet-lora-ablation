#!/bin/bash
# Mirror training artifacts to Google Drive once it is mounted.
#
# Why mirror instead of training directly on Drive:
#   * E14: Drive's FUSE layer corrupted multi-GB safetensors writes.
#   * Drive writes are slow; checkpoints during training would stall steps.
# So: train/eval on the runtime's local disk, copy small artifacts + finished
# adapters to Drive periodically. Weights are copied only when a run is done
# (metrics.json present) and only once (marker file).
set -u
DEST=/content/drive/MyDrive/bitnet_v2/colab_runs
SRC=/content/runs
LOG=/content/runs/drive_mirror.log

echo "[mirror] waiting for Drive at /content/drive/MyDrive ..." >> "$LOG"
until [ -d /content/drive/MyDrive ]; do
  sleep 60
done
echo "[mirror] Drive detected at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"

while true; do
  mkdir -p "$DEST"
  # 1) small artifacts, every cycle
  for d in "$SRC"/*/; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    mkdir -p "$DEST/$name"
    for f in metrics.json eval_history.json loss_history.json run_config.json; do
      [ -f "$d$f" ] && cp -f "$d$f" "$DEST/$name/$f"
    done
  done
  cp -f "$SRC"/b1_batch.log "$DEST"/b1_batch.log 2>/dev/null

  # 2) finished adapters, once per run (marker gate)
  for d in "$SRC"/*/; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    [ -f "$d/metrics.json" ] || continue
    marker="$DEST/$name/.weights_copied"
    [ -f "$marker" ] && continue
    echo "[mirror] copying weights for $name" >> "$LOG"
    mkdir -p "$DEST/$name/final" "$DEST/$name/checkpoint_epoch1"
    cp -f "$d"final/adapter_* "$DEST/$name/final/" 2>/dev/null
    cp -f "$d"final/adapter_config.json "$DEST/$name/final/" 2>/dev/null
    cp -f "$d"checkpoint_epoch1/adapter_* "$DEST/$name/checkpoint_epoch1/" 2>/dev/null
    touch "$marker"
  done
  sleep 600
done
