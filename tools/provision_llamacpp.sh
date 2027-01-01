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
QVAC_COMMIT="${QVAC_COMMIT:-6b83d2277393ac288dedeaabbef0d143a05cffbf}"

nice -n 19 true   # document intent; individual commands below are niced

echo "--- binary ---"
if [ ! -d "$QVAC/.git" ]; then
  nice -n 19 git clone --recursive --depth 1 \
    https://github.com/tetherto/qvac-fabric-llm.cpp "$QVAC" | tail -2
fi
# Pin the evaluated revision (override with QVAC_COMMIT=... if needed).
if [ -d "$QVAC/.git" ] && [ -n "$QVAC_COMMIT" ]; then
  nice -n 19 git -C "$QVAC" fetch --depth 1 origin "$QVAC_COMMIT" >/dev/null 2>&1 || true
  nice -n 19 git -C "$QVAC" checkout -q "$QVAC_COMMIT" 2>/dev/null || true
  nice -n 19 git -C "$QVAC" submodule update --init --recursive --depth 1 >/dev/null 2>&1 || true
  echo "qvac revision: $(git -C "$QVAC" rev-parse HEAD 2>/dev/null)"
fi
# E108: BitNet FFN uses squared ReLU (hidden_act: relu2); qvac passed
# LLM_FFN_SILU, degrading base/A3 generation. Patch before building.
if [ -f "$QVAC/src/models/bitnet.cpp" ]; then
  nice -n 19 python - <<'PY'
p = "/content/qvac-fabric-llm.cpp/src/models/bitnet.cpp"
old = "LLM_FFN_SILU, LLM_FFN_PAR, il);"
new = "LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);"
s = open(p, encoding="utf-8").read()
if new in s:
    print("bitnet FFN already RELU_SQR")
elif old in s:
    open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
    print("bitnet FFN patched to RELU_SQR")
else:
    print("bitnet FFN patch pattern not found")
PY
fi
NEED_BUILD=0
[ -x "$QVAC/build/bin/llama-cli" ] || NEED_BUILD=1
if [ -x "$QVAC/build/bin/llama-cli" ] && [ "$QVAC/src/models/bitnet.cpp" -nt "$QVAC/build/bin/llama-cli" ]; then
  NEED_BUILD=1
fi
if [ "$NEED_BUILD" = 1 ]; then
  nice -n 19 cmake -B "$QVAC/build" -S "$QVAC" > /tmp/cmake.log 2>&1
  nice -n 19 cmake --build "$QVAC/build" --target llama-cli -j 2 > /tmp/build.log 2>&1
fi
[ -x "$QVAC/build/bin/llama-cli" ] && echo "binary OK" || { echo "BUILD FAILED"; tail -5 /tmp/build.log; }

# A3 LoRA->GGUF compatibility: BitNet.modify_tensors must not ternary-quantize
# LoraTorchTensor (idempotent patch; see tools/patch_qvac_lora_bitnet.py).
if [ -f "$QVAC/conversion/bitnet.py" ]; then
  nice -n 19 python - <<'PY'
p = "/content/qvac-fabric-llm.cpp/conversion/bitnet.py"
old = "]) and not ternary_weight:\n            # transform weight into 1/0/-1 (in fp32)\n            data_torch = self.weight_quant(data_torch)"
new = "]) and not ternary_weight and type(data_torch).__name__ != 'LoraTorchTensor':\n            # transform weight into 1/0/-1 (in fp32)\n            data_torch = self.weight_quant(data_torch)"
s = open(p, encoding="utf-8").read()
if new in s:
    print("converter already patched")
elif old in s:
    open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
    print("converter patched for A3 LoRA")
else:
    print("converter patch pattern not found")
PY
fi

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
