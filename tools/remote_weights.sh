#!/bin/bash
# Bundle the newest checkpoint-N per run into per-run tarballs for scp.
#
# Only the newest is needed: b1_local_runner --resume picks the highest numeric
# checkpoint. Runs with no checkpoint yet are skipped silently.
#
# NOTE: this file must be present on the runtime. The supervisor pushes it in
# provision(); if it is missing, weight mirroring fails with rc=127 and a
# reclaim then loses the in-flight run (observed 2026-12-12).
set -u
cd /content/runs 2>/dev/null || exit 1
rm -f /tmp/w_*.tgz
for d in */; do
  name=${d%/}
  case "$name" in
    bitnet_*|qwen_*) ;;
    *) continue ;;
  esac
  latest=$(ls -d "$name"/checkpoint-[0-9]* 2>/dev/null | sort -V | tail -1)
  [ -n "$latest" ] || continue
  base=$(basename "$latest")
  if tar czf "/tmp/w_${name}.tgz" -C "$name" "$base" 2>/dev/null; then
    echo "$name $base"
  fi
done
