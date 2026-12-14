#!/usr/bin/env python3
"""Phase-2 orchestrator: engine matrix (C), energy (E), adapter-kernel gap (A).

Spec §6/§7/§8. Runs on the runtime after B1/B2 finish, using the completed
checkpoints. Design constraints learned the hard way:

  * Refuses to start while any training is active — GPU contention both slows
    training and corrupts throughput measurements (findings-v2 E6).
  * Skips each artifact that already exists, so a reclaim mid-phase resumes
    rather than re-benchmarking (E24).
  * Only plans paths that can actually run: `llama.cpp` needs a TQ2_0 GGUF and
    the binary; if absent the path is recorded as unavailable rather than
    silently omitted from the table (spec §12 fallback).
  * Every number written carries its engine, checkpoint and n.

Usage (on the runtime):
    python -u notebooks/phase2_runner.py --stage all
    python -u notebooks/phase2_runner.py --stage plan      # what would run
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

# E56: `colab exec -f <file>` executes the source without defining __file__,
# so a path built from it raises NameError on the exact channel the supervisor
# uses. Probe for the file instead of trusting where we think we are.
_HERE = (os.path.dirname(os.path.abspath(__file__))
         if "__file__" in globals() else os.getcwd())
for _cand in (os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "src"),
              "/content/bitnet_v2/src"):
    if os.path.isfile(os.path.join(_cand, "checkpoint_select.py")):
        sys.path.insert(0, os.path.abspath(_cand))
        break
from checkpoint_select import select_eval_checkpoint  # noqa: E402

REPO = "/content/bitnet_v2"
DATA = "/content/data"
DB = "/content/spider/database"
RUNS = "/content/runs"
RES = "/content/results"

# Stage-level failures, so the phase cannot report success after a crash (E42).
FAILED = []
LLAMA_BIN = "/content/qvac-fabric-llm.cpp/build/bin/llama-cli"
# The GGUF may live on local disk (tools/provision_llamacpp.sh) or on Drive from
# earlier sessions. Check both rather than assuming one (E36).
GGUF_CANDIDATES = [
    "/content/models/bitnet.tq2_0.gguf",
    "/content/drive/MyDrive/bitnet_v2/models/bitnet.tq2_0.gguf",
]
# Base BF16 weights, used to derive the ternary scale gamma for the
# adapter-gap headline (E49). provision_llamacpp.sh downloads these to
# /content/bitnet_bf16, but a runtime that only trained has them in the HF
# cache instead (E50) - check both.
BASE_MODEL_CANDIDATES = [
    "/content/bitnet_bf16",
    "/content/drive/MyDrive/bitnet_v2/models/bitnet_bf16",
]
BASE_MODEL_GLOBS = [
    "/root/.cache/huggingface/hub/"
    "models--microsoft--bitnet-b1.58-2B-4T-bf16/snapshots/*",
]


def find_base_model():
    """Directory holding the BF16 base weights, or None."""
    for d in BASE_MODEL_CANDIDATES:
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.safetensors")):
            return d
    for pattern in BASE_MODEL_GLOBS:
        for d in sorted(glob.glob(pattern)):
            if glob.glob(os.path.join(d, "*.safetensors")):
                return d
    return None


def find_gguf():
    for p in GGUF_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def log(msg):
    print(msg, flush=True)


def training_active():
    """Any training/eval process running? (bracket pattern: no self-match.)"""
    for pat in ("[b]1_local_runner", "[b]2_pipeline", "[t]rain_bitnet",
                "[t]rain_qwen"):
        if subprocess.run(f"pgrep -f '{pat}'", shell=True,
                          capture_output=True).returncode == 0:
            return True
    return False


def best_checkpoint(run_label):
    """Evaluable checkpoint for a finished run (E55: shared selector)."""
    path, _epoch, _ex = select_eval_checkpoint(os.path.join(RUNS, run_label))
    return path or os.path.join(RUNS, run_label, "final")


def selected_bitnet_label():
    """B2's selected configuration, if stage B has run (E79).

    Phase-2 used to hardcode r4_attn/r4_all, so the engine matrix and the
    adapter-gap measurement would describe a different adapter than the paper's
    finalist.
    """
    path = os.path.join(RES, "selection.json")
    if not os.path.isfile(path):
        return None
    try:
        best = json.load(open(path)).get("best") or {}
    except Exception:  # noqa: BLE001
        return None
    run = best.get("run")
    return run if isinstance(run, str) and run.startswith("bitnet_") else None


def plan():
    """Which paths are runnable now, and why."""
    bitnet_ckpt = None
    chosen = selected_bitnet_label()
    if chosen:
        bitnet_ckpt = best_checkpoint(chosen)
        if not os.path.isdir(bitnet_ckpt):
            bitnet_ckpt = None
    if bitnet_ckpt is None:
        bitnet_ckpt = best_checkpoint("bitnet_r4_attn_lr1e4")
    if not os.path.isdir(bitnet_ckpt):
        bitnet_ckpt = best_checkpoint("bitnet_r4_all_lr1e4")
    qwen_ckpt = best_checkpoint("qwen_4bit_seed42")

    p = {
        "bitnet_checkpoint": bitnet_ckpt if os.path.isdir(bitnet_ckpt) else None,
        "qwen_checkpoint": qwen_ckpt if os.path.isdir(qwen_ckpt) else None,
        "llamacpp_binary": LLAMA_BIN if os.path.isfile(LLAMA_BIN) else None,
        "gguf": find_gguf(),
        "paths": [],
    }
    if p["bitnet_checkpoint"]:
        p["paths"] += ["hf_eager_bitnet", "hf_compile_bitnet"]
    if p["qwen_checkpoint"]:
        p["paths"] += ["hf_eager_qwen"]
    if p["bitnet_checkpoint"] and p["llamacpp_binary"] and p["gguf"]:
        p["paths"].append("llamacpp_bitnet")
    p["adapter_gap"] = bool(p["bitnet_checkpoint"])
    # E41: stage_engines reads this key, but plan() only appended the string to
    # "paths" -- the KeyError fired after every HF benchmark had already run.
    p["llamacpp_bitnet"] = bool(
        p["bitnet_checkpoint"] and p["llamacpp_binary"] and p["gguf"])
    p["blocked_by_training"] = training_active()
    return p


def run(cmd, timeout=None):
    log(f"\n$ {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print("  " + line.rstrip(), flush=True)
    rc = proc.wait()
    log(f"  rc={rc} in {(time.time()-t0)/60:.1f} min")
    return rc


def stage_engines(p):
    """C: benchmark each runnable path (idempotent per artifact)."""
    os.makedirs(RES, exist_ok=True)
    jobs = []
    if p["bitnet_checkpoint"]:
        jobs.append(("hf_eager", "bitnet", p["bitnet_checkpoint"]))
        jobs.append(("hf_compile", "bitnet", p["bitnet_checkpoint"]))
    if p["qwen_checkpoint"]:
        jobs.append(("hf_eager", "qwen_4bit", p["qwen_checkpoint"]))
    for path, mt, ckpt in jobs:
        out = os.path.join(RES, f"benchmark_{path}_{mt}.json")
        if os.path.isfile(out):
            log(f"[skip] {out} exists")
            continue
        cmd = [sys.executable, "-u", "src/benchmark_engines.py",
               "--model_type", mt, "--checkpoint_dir", ckpt,
               "--data_dir", DATA, "--spider_db_dir", DB,
               "--output_dir", RES, "--n", "200", "--warmup", "3",
               "--path", path,
               # E39: without this, BitNet and Qwen eager both wrote
               # benchmark_hf_eager.json and the second silently overwrote the
               # first, while the skip-check above never matched.
               "--output_file", os.path.basename(out)]
        rc = run(cmd)
        if rc != 0:
            FAILED.append(f"{path}/{mt}: rc={rc}")

    if p["llamacpp_bitnet"]:
        out = os.path.join(RES, "benchmark_llamacpp_bitnet.json")
        if not os.path.isfile(out):
            rc = run([sys.executable, "-u", "src/benchmark_engines.py",
                      "--model_type", "bitnet", "--checkpoint_dir",
                      p["bitnet_checkpoint"], "--data_dir", DATA,
                      "--output_dir", RES, "--n", "200", "--warmup", "3",
                      "--path", "llamacpp", "--engine_binary", p["llamacpp_binary"],
                      "--gguf", p["gguf"],
                      "--output_file", os.path.basename(out)])
            if rc != 0:
                FAILED.append(f"llamacpp/bitnet: rc={rc}")
    else:
        log("[unavailable] llamacpp path: no TQ2_0 GGUF/binary on this runtime "
            "(spec §12 fallback — record explicitly, do not omit)")


def stage_adapter_gap(p):
    """A: analytic merge-collapse statistics for the fine-tuned adapter."""
    if not p["bitnet_checkpoint"]:
        log("[skip] adapter gap: no checkpoint")
        return
    out = os.path.join(RES, "adapter_gap.json")
    if os.path.isfile(out):
        try:
            existing = json.load(open(out)).get("adapter_dir")
        except Exception:  # noqa: BLE001
            existing = None
        same = (existing and os.path.abspath(existing)
                == os.path.abspath(p["bitnet_checkpoint"]))
        if same:
            log(f"[skip] {out} exists for this adapter")
            return
        # E79: an existing artifact measured a DIFFERENT adapter (e.g. the r4
        # one from a smoke run). Keep it, and write this measurement beside it.
        label = os.path.basename(os.path.dirname(p["bitnet_checkpoint"]))
        out = os.path.join(RES, f"adapter_gap_{label}.json")
        if os.path.isfile(out):
            log(f"[skip] {out} exists")
            return
        log(f"[info] {out} describes a different adapter; writing {out} "
            f"beside it for {label}")
    cmd = [sys.executable, "-u", "src/adapter_gap.py",
           "--adapter_dir", p["bitnet_checkpoint"], "--out", out]
    # E49: without gamma the payload omits rounding_fraction, which is the
    # headline of contribution A. Derive it from the base weights the adapter
    # modifies. Absent model -> still record delta norms, and say why.
    model_dir = find_base_model()
    if model_dir:
        cmd += ["--gamma_from_model", model_dir]
    else:
        log("[warn] no base model dir; adapter_gap will omit rounding_fraction")
    rc = run(cmd)
    if rc != 0:
        FAILED.append(f"adapter_gap: rc={rc}")


def main():
    # Allow `colab exec` (which invokes the file with the kernel's own argv)
    # to drive stages:  --env ARGS="--stage plan"
    if os.environ.get("ARGS"):
        import shlex
        sys.argv = [sys.argv[0]] + shlex.split(os.environ["ARGS"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["plan", "engines", "gap", "all"])
    ap.add_argument("--force", action="store_true",
                    help="run even if training is active (numbers will be tainted)")
    args = ap.parse_args()

    p = plan()
    log("PLAN:\n" + json.dumps(p, indent=2))
    if args.stage == "plan":
        return 0
    if p["blocked_by_training"] and not args.force:
        log("\n[refused] training is active — benchmarking now would both slow "
            "training and produce misleading throughput. Re-run when idle.")
        return 2

    if args.stage in ("engines", "all"):
        stage_engines(p)
    if args.stage in ("gap", "all"):
        stage_adapter_gap(p)
    if FAILED:
        log("\n[failed] " + "; ".join(FAILED))
        return 1
    log("\nPhase-2 stage complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
