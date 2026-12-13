#!/bin/bash
# Bundle checkpoints so a stop is always RESUMABLE.
#
# Why this exists (E37): a stop-time bundler that kept only
# adapter_model.safetensors produced checkpoints that HuggingFace Trainer
# refuses to resume from -- it raises ValueError when trainer_state.json is
# missing, so `--resume` dies instead of continuing. The optimizer/scheduler
# state is also required to continue training rather than silently restarting
# the schedule.
#
# This script therefore packs COMPLETE checkpoint directories, and verifies
# every one it packs. A checkpoint lacking trainer_state.json or optimizer.pt
# is reported on stderr as NOT RESUMABLE and its adapter files are still packed
# (weights are worth keeping) -- but the operator is told to delete it from the
# restore path so --resume never targets it.
#
# Usage:  bash tools/bundle_checkpoints.sh [out_tgz]
# Output: /tmp/checkpoints.tgz with
#           <run>/checkpoint-N/...      complete, resumable
#           <run>/*.json, b1_batch.log  provenance

set -u
RUNS_ROOT=${RUNS_ROOT:-/content/runs}
cd "$RUNS_ROOT" 2>/dev/null || { echo "no $RUNS_ROOT"; exit 1; }

OUT=${1:-/tmp/checkpoints.tgz}
LIST=$(mktemp)
: > "$LIST"

resumable=0
adapters_only=0
epoch_saves=0

for d in */; do
  name=${d%/}
  case "$name" in bitnet_*|qwen_*) ;; *) continue ;; esac

  # provenance files at run root
  for f in metrics.json eval_history.json loss_history.json run_config.json; do
    [ -f "$name/$f" ] && echo "$name/$f" >> "$LIST"
  done

  for ck in "$name"/checkpoint-[0-9]*; do
    [ -d "$ck" ] || continue
    if [ -f "$ck/trainer_state.json" ] && [ -f "$ck/optimizer.pt" ]; then
      find "$ck" -maxdepth 1 -type f >> "$LIST"
      resumable=$((resumable+1))
    else
      missing=""
      [ -f "$ck/trainer_state.json" ] || missing="$missing trainer_state.json"
      [ -f "$ck/optimizer.pt" ]        || missing="$missing optimizer.pt"
      echo "[NOT RESUMABLE] $ck missing:$missing" >&2
      for f in adapter_model.safetensors adapter_config.json; do
        [ -f "$ck/$f" ] && echo "$ck/$f" >> "$LIST"
      done
      adapters_only=$((adapters_only+1))
    fi
  done

  # E67: the epoch-level saves are what evaluation loads ("best epoch"), and
  # they are adapter-only, so the checkpoint-N glob above never matches them.
  for ck in "$name"/checkpoint_epoch* "$name"/final; do
    [ -d "$ck" ] || continue
    find "$ck" -maxdepth 1 -type f >> "$LIST"
    epoch_saves=$((epoch_saves+1))
  done
done

[ -f b1_batch.log ] && echo "b1_batch.log" >> "$LIST"
[ -f b1_status.json ] && echo "b1_status.json" >> "$LIST"

if [ ! -s "$LIST" ]; then
  echo "NOTHING TO BUNDLE"
  rm -f "$LIST"
  exit 1
fi

tar czf "$OUT" -T "$LIST"
echo "--- bundled: $resumable resumable checkpoint(s), $adapters_only weights-only, $epoch_saves epoch save(s)"
ls -la "$OUT"
echo "--- per-run state:"
tar tzf "$OUT" | awk -F/ 'NF>1{print $1"/"$2}' | sort -u
rm -f "$LIST" "$LIST.tmp"
