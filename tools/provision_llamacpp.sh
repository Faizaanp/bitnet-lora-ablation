#!/bin/bash
# Provision the ternary-engine artifacts Phase-2 needs (C3-C5, A1, A3).
#
# Why now: Phase-2's engine matrix and adapter-gap rows require a TQ2_0 GGUF
# and the llama.cpp binary. Without them, the plan reports those paths as
# "unavailable" and the paper loses its main efficiency contribution.
#
# Runs at low CPU priority so it does not starve the GPU-bound training loop.
# Idempotent: skips any step whose artifact already exists.
set -u
LOG=/content/provision_llamacpp.log
exec > >(tee -a "$LOG") 2>&1
echo "=== provision start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

QVAC=/content/qvac-fabric-llm.cpp
BF16=/content/bitnet_bf16
GGUF=/content/models/bitnet.tq2_0.gguf

nice -n 19 true   # document intent; individual commands below are niced

echo "--- binary ---"
if [ ! -x "$QVAC/build/bin/llama-cli" ]; then
  [ -d "$QVAC" ] || nice -n 19 git clone --recursive --depth 1 \
      https://github.com/tetherto/qvac-fabric-llm.cpp "$QVAC" | tail -2
  nice -n 19 cmake -B "$QVAC/build" -S "$QVAC" > /tmp/cmake.log 2>&1
  nice -n 19 cmake --build "$QVAC/build" --target llama-cli -j 2 > /tmp/build.log 2>&1
fi
[ -x "$QVAC/build/bin/llama-cli" ] && echo "binary OK" || { echo "BUILD FAILED"; tail -5 /tmp/build.log; }

echo "--- bf16 master weights ---"
if [ ! -f "$BF16/config.json" ]; then
  nice -n 19 python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("microsoft/bitnet-b1.58-2B-4T-bf16", local_dir="/content/bitnet_bf16"))
PY
fi
du -sh "$BF16" 2>/dev/null

echo "--- tq2_0 conversion ---"
mkdir -p /content/models
if [ ! -f "$GGUF" ]; then
  nice -n 19 python "$QVAC/convert_hf_to_gguf.py" "$BF16" \
      --outtype tq2_0 --outfile "$GGUF" 2>&1 | tail -3
fi
ls -la "$GGUF" 2>/dev/null || echo "CONVERSION FAILED"

echo "--- smoke test (1024 ctx, flash-attn on; dev-lossless per spec 6) ---"
if [ -f "$GGUF" ] && [ -x "$QVAC/build/bin/llama-cli" ]; then
  nice -n 19 "$QVAC/build/bin/llama-cli" -m "$GGUF" \
      -p "The capital of France is" -n 16 -c 1024 --flash-attn on -t 2 2>&1 | tail -4
fi

echo "=== provision done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
