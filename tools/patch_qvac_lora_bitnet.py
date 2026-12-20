#!/usr/bin/env python3
"""Apply the BitNet LoRA->GGUF converter compatibility patch (A3).

The qvac/llama.cpp convert_lora_to_gguf.py path instantiates the BitNet base
architecture converter, whose modify_tensors() ternary-quantizes every
ATTN/FFN weight. For LoRA tensors (LoraTorchTensor, not yet split into A/B) it
calls weight_quant -> AttributeError: 'LoraTorchTensor' object has no
attribute 'float'. LoRA A/B tensors are continuous factors and must pass
through unquantized, so skip weight_quant for LoraTorchTensor.

Idempotent; modifies only conversion/bitnet.py in the qvac checkout.
"""
import argparse
from pathlib import Path

OLD = ("]) and not ternary_weight:\n"
       "            # transform weight into 1/0/-1 (in fp32)\n"
       "            data_torch = self.weight_quant(data_torch)")
NEW = ("]) and not ternary_weight and type(data_torch).__name__ != 'LoraTorchTensor':\n"
       "            # transform weight into 1/0/-1 (in fp32)\n"
       "            data_torch = self.weight_quant(data_torch)")


def apply_patch(root="/content/qvac-fabric-llm.cpp"):
    p = Path(root) / "conversion" / "bitnet.py"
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
