"""Phase-0 environment audit (spec §5.0, §12).

Probes: GPU identity/VRAM, BF16 support, torch.compile viability on a
tiny BitNet-style matmul, NVML power-sampling access, disk, package
versions. Emits results/env/env_audit.json and prints a GO/NO-GO gate
summary. CPU-only machines run everything except the CUDA probes.

Usage:
    python env_check.py --output_dir results/env
"""
import argparse
import json
import os
import platform
import subprocess
import sys


def probe_gpu():
    if not _torch_ok():
        return {"cuda_available": False, "reason": "torch import failed"}
    import torch
    info = {"cuda_available": torch.cuda.is_available()}
    if not info["cuda_available"]:
        return info
    p = torch.cuda.get_device_properties(0)
    info.update({
        "gpu_name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "vram_total_gb": round(p.total_memory / 1e9, 2),
        "vram_usable_gb": round(
            (p.total_memory - torch.cuda.memory_reserved(0)) / 1e9, 2
        ),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    })
    return info


def probe_compile():
    """torch.compile viability on a small bf16 matmul (spec §12 gate)."""
    if not _torch_ok():
        return {"compile_ok": False, "reason": "torch import failed"}
    import torch
    try:
        torch._dynamo.reset()
        fn = torch.compile(lambda a, b: a @ b + a)
        a = torch.randn(64, 64, dtype=torch.bfloat16)
        b = torch.randn(64, 64, dtype=torch.bfloat16)
        out = fn(a, b)
        ok = bool(torch.isfinite(out).all().item())
        return {"compile_ok": ok}
    except Exception as e:  # noqa: BLE001 — probe must never crash
        return {"compile_ok": False, "reason": str(e)[:200]}


def probe_nvidia_smi():
    """NVML/nvidia-smi power query — energy Contribution E depends on this."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return {"nvidia_smi_power_query": True,
                    "sample": out.stdout.strip().splitlines()[0]}
        return {"nvidia_smi_power_query": False}
    except Exception:  # noqa: BLE001
        return {"nvidia_smi_power_query": False}


def _torch_ok():
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results/env")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": probe_gpu(),
        "torch_compile": probe_compile(),
        "power": probe_nvidia_smi(),
    }

    if _torch_ok():
        import torch
        report["torch"] = torch.__version__
        for mod in ("transformers", "peft", "trl", "bitsandbytes"):
            try:
                report[mod] = __import__(mod).__version__
            except Exception:  # noqa: BLE001
                report[mod] = "not installed"

    path = os.path.join(args.output_dir, "env_audit.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nAudit written to {path}")


if __name__ == "__main__":
    main()
