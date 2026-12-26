#!/usr/bin/env python3
"""Patch qvac llama.cpp BitNet FFN activation from SiLU to squared ReLU (E108).

BitNet b1.58 (`microsoft/bitnet-b1.58-2B-4T-bf16`) has `hidden_act: relu2`:
HF BitNetMLP computes `act_fn(gate_proj(x)) * up_proj(x)` where
`act_fn = ReLU(x)^2`. qvac's `src/models/bitnet.cpp` passes
`LLM_FFN_SILU, LLM_FFN_PAR` to build_ffn, so its FFN was wrong and degraded
base/A3 generation. This idempotent patch changes that call to
`LLM_FFN_RELU_SQR, LLM_FFN_PAR` (build_ffn applies relu^2 to gate then
multiplies by up). Rebuild `llama-cli` after applying.

Usage: python tools/patch_qvac_bitnet_ffn.py --root /content/qvac-fabric-llm.cpp
"""
import argparse
from pathlib import Path

OLD = "LLM_FFN_SILU, LLM_FFN_PAR, il);"
NEW = "LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);"


def apply_patch(root="/content/qvac-fabric-llm.cpp"):
    p = Path(root) / "src" / "models" / "bitnet.cpp"
    if not p.is_file():
        return "missing"
    s = p.read_text(encoding="utf-8")
    if NEW in s:
        return "already_patched"
    if OLD not in s:
        return "pattern_not_found"
    p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
    return "patched"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/qvac-fabric-llm.cpp")
    a = ap.parse_args()
    print(apply_patch(a.root))
