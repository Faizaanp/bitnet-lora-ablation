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


def _escape_subset_summary(path):
    """Load an evaluate_spider subset summary if it parses."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and "execution_accuracy" in d:
            return d
    except Exception:  # noqa: BLE001
        pass
    return None


def _try_a3(p, ckpt, subset, manifest):
    """Attempt A3 runtime LoRA on llama.cpp TQ2_0 (converter patch + eval)."""
    meta_path = os.path.join(RES, "escape_a3_runtime_lora.json")
    if os.path.isfile(meta_path):
        return meta_path
    if not (p.get("llamacpp_bitnet") and p.get("gguf")
            and p.get("llamacpp_binary")):
        return None
    base_dir = find_base_model()
    conv = "/content/qvac-fabric-llm.cpp/convert_lora_to_gguf.py"
    if not base_dir or not os.path.isfile(conv):
        return None
    patch_tool = os.path.join(REPO, "tools", "patch_qvac_lora_bitnet.py")
    rc = run([sys.executable, patch_tool, "--root",
              "/content/qvac-fabric-llm.cpp"])
    if rc != 0:
        FAILED.append(f"escape A3 converter patch rc={rc}")
        return None
    lora_gguf = "/content/models/lora_best.gguf"
    if not os.path.isfile(lora_gguf):
        rc = run([sys.executable, conv, ckpt, "--base", base_dir,
                  "--outfile", lora_gguf, "--outtype", "bf16"])
        if rc != 0:
            payload = {"available": False,
                       "reason": f"convert_lora_to_gguf rc={rc}"}
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            return meta_path
    eval_dir = os.path.join(RES, "escape_a3")
    summ_path = os.path.join(eval_dir, "eval_summary_subset300.json")
    if not os.path.isfile(summ_path):
        rc = run([sys.executable, "-u", "src/escape_paths.py", "a3-eval",
                  "--binary", p["llamacpp_binary"], "--gguf", p["gguf"],
                  "--lora", lora_gguf, "--subset", subset,
                  "--db-dir", DB, "--out-dir", eval_dir])
        if rc != 0:
            FAILED.append(f"escape A3 eval rc={rc}")
            return None
    bench_path = os.path.join(RES, "benchmark_llamacpp_bitnet_lora.json")
    if not os.path.isfile(bench_path):
        rc = run([sys.executable, "-u", "src/benchmark_engines.py",
                  "--model_type", "bitnet", "--data_dir", DATA,
                  "--output_dir", RES, "--path", "llamacpp",
                  "--engine_binary", p["llamacpp_binary"],
                  "--gguf", p["gguf"], "--lora", lora_gguf,
                  "--n", "200", "--warmup", "3",
                  "--output_file", os.path.basename(bench_path)])
        if rc != 0:
            FAILED.append(f"escape A3 benchmark rc={rc}")
    with open(summ_path, encoding="utf-8") as f:
        summ = json.load(f)
    payload = {
        "available": True,
        "path": "A3_runtime_lora_llamacpp",
        "lora_gguf": lora_gguf,
        "lora_bytes": os.path.getsize(lora_gguf),
        "subset_summary": summ,
        "subset_ex": {
            "n": summ.get("total_examples"),
            "execution_accuracy": summ.get("execution_accuracy"),
            "exact_match": summ.get("exact_match"),
        },
        "e2e_ms_per_example": summ.get("e2e_ms_per_example"),
        "note": ("TQ2_0 base + runtime LoRA GGUF; required one-line "
                 "converter patch skipping weight_quant on LoraTorchTensor; "
                 "CPU path, no NVML energy"),
    }
    if os.path.isfile(bench_path):
        payload["benchmark_summary"] = (json.load(open(bench_path)) or {}).get("summary")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return meta_path


def stage_escape(p):
    """A1-A4 deployment escape paths on one seed-locked 300-example subset.

    A1 naive ternary merge is proved exact-collapse (merged weights == base
    ternary) and scored with the zero-shot base predictions on the same rows.
    A2 merges the adapter into BF16 weights and evaluates that directory.
    A4 fake-quantizes adapter A/B to int8/int4 before evaluating.
    A3 (runtime LoRA on llama.cpp TQ2_0) is included only if a verified
    artifact exists; otherwise it is recorded as unavailable with its reason.
    """
    log("\n" + "=" * 70)
    log("  STAGE ESCAPE — A1-A4 deployment escape paths (n=300 subset)")
    log("=" * 70)
    out = os.path.join(RES, "escape_paths.json")
    if os.path.isfile(out):
        log(f"[skip] {out} exists")
        return
    ckpt = p.get("bitnet_checkpoint")
    if not ckpt:
        FAILED.append("escape: no bitnet checkpoint")
        return

    import escape_paths as esc

    subset = os.path.join(DATA, "dev_subset_300.jsonl")
    manifest_path = os.path.join(DATA, "dev_subset_300_manifest.json")
    if not os.path.isfile(subset):
        rc = run([sys.executable, "-u", "src/escape_paths.py", "subset",
                  "--dev-jsonl", os.path.join(DATA, "spider_dev.jsonl"),
                  "--out", subset, "--manifest", manifest_path])
        if rc != 0:
            FAILED.append(f"escape subset build rc={rc}")
            return
    manifest = {}
    if os.path.isfile(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
    payload = {"finalist_checkpoint": ckpt, "subset": manifest, "paths": {}}

    # --- A1: naive ternary merge (exact collapse) --------------------------
    a1_path = os.path.join(RES, "escape_a1.json")
    if not os.path.isfile(a1_path):
        base_dir = find_base_model()
        if base_dir:
            rc = run([sys.executable, "-u", "src/escape_paths.py", "a1",
                      "--adapter-dir", ckpt, "--model-dir", base_dir,
                      "--out", a1_path])
            if rc != 0:
                FAILED.append(f"escape A1 rc={rc}")
        else:
            FAILED.append("escape A1: no base model dir (provision BF16)")
    if os.path.isfile(a1_path):
        a1 = json.load(open(a1_path, encoding="utf-8"))
        # Backfill derived flip stats if the artifact predates E97 fields.
        tot_e = a1.get("total_entries") or 0
        if "changed_fraction" not in a1 and tot_e:
            a1["changed_fraction"] = a1.get("changed_entries", 0) / tot_e
        if "layers_with_any_change" not in a1:
            a1["layers_with_any_change"] = (
                int(a1.get("n_layers") or 0)
                - int(a1.get("layers_equal_base") or 0))
        if a1.get("exact_collapse"):
            zs = os.path.join(RES, "b2", "zero_shot_bitnet",
                              "eval_results_dev.json")
            if os.path.isfile(zs) and manifest.get("indices"):
                a1["subset_ex"] = esc.subset_ex_from_results_file(
                    zs, manifest["indices"])
            else:
                a1["subset_ex"] = None
                FAILED.append("escape A1: zero-shot per-example results missing")
        else:
            # Not bit-exact for the finalist adapter -> evaluate merged model.
            # E105: v2 paths avoid reusing the earlier materialization that saved
            # merged_s*gamma directly; online WeightQuant rescaled it by the
            # nonzero-symbol fraction, collapsing generation. Old v1 artifacts
            # are kept untouched for provenance.
            a1_dir = "/content/merged_a1_best_v2"
            a1_meta = os.path.join(RES, "escape_a1_merge_v2.json")
            a1_eval = os.path.join(RES, "escape_a1_eval_v2")
            a1_sum_path = os.path.join(a1_eval,
                                       "eval_summary_subset300.json")
            if not os.path.isfile(a1_meta):
                base_dir = find_base_model()
                if base_dir:
                    rc = run([sys.executable, "-u", "src/escape_paths.py",
                              "a1-merge", "--adapter-dir", ckpt,
                              "--model-dir", base_dir,
                              "--out-dir", a1_dir, "--out", a1_meta])
                    if rc != 0:
                        FAILED.append(f"escape A1 merge rc={rc}")
                else:
                    FAILED.append("escape A1 merge: no base model dir")
            if os.path.isfile(a1_meta) and not os.path.isfile(a1_sum_path):
                rc = run([sys.executable, "-u", "src/evaluate_spider.py",
                          "--checkpoint_dir", a1_dir,
                          "--base_model_dir", a1_dir,
                          "--model_type", "bitnet", "--zero_shot",
                          "--data_dir", DATA, "--spider_db_dir", DB,
                          "--output_dir", a1_eval, "--eval_jsonl", subset,
                          "--eval_split_label", "subset300", "--seed", "42",
                          "--run_label", "escape_a1"])
                if rc != 0:
                    FAILED.append(f"escape A1 eval rc={rc}")
            if os.path.isfile(a1_meta):
                a1["merge"] = json.load(open(a1_meta, encoding="utf-8"))
            if os.path.isfile(a1_sum_path):
                summ = json.load(open(a1_sum_path, encoding="utf-8"))
                a1["subset_summary"] = summ
                a1["subset_ex"] = {
                    "n": summ.get("total_examples"),
                    "execution_accuracy": summ.get("execution_accuracy"),
                    "exact_match": summ.get("exact_match"),
                }
        payload["paths"]["A1_naive_ternary_merge"] = a1

    # --- A2: dequantize-merge-recast (merged BF16) -------------------------
    # E105: v2 dirs + config without quantization_config (true dense BF16);
    # v1 merged dir had quantization_config and ran online ternary instead.
    a2_meta = os.path.join(RES, "escape_a2_merge_v2.json")
    a2_dir = "/content/merged_bf16_best_v2"
    a2_eval = os.path.join(RES, "escape_a2_eval_v2")
    a2_sum_path = os.path.join(a2_eval, "eval_summary_subset300.json")
    if not os.path.isfile(a2_sum_path):
        if not os.path.isfile(a2_meta):
            import config as cfg
            rc = run([sys.executable, "-u", "src/escape_paths.py",
                      "a2-merge", "--adapter-dir", ckpt,
                      "--base-model-id", cfg.BITNET_MODEL_ID,
                      "--out-dir", a2_dir, "--out", a2_meta])
            if rc != 0:
                FAILED.append(f"escape A2 merge rc={rc}")
        if os.path.isfile(a2_meta):
            rc = run([sys.executable, "-u", "src/evaluate_spider.py",
                      "--checkpoint_dir", a2_dir, "--base_model_dir", a2_dir,
                      "--model_type", "bitnet", "--zero_shot",
                      "--data_dir", DATA, "--spider_db_dir", DB,
                      "--output_dir", a2_eval, "--eval_jsonl", subset,
                      "--eval_split_label", "subset300", "--seed", "42",
                      "--run_label", "escape_a2"])
            if rc != 0:
                FAILED.append(f"escape A2 eval rc={rc}")
    if os.path.isfile(a2_meta) and os.path.isfile(a2_sum_path):
        payload["paths"]["A2_dequant_merge_bf16"] = {
            **json.load(open(a2_meta, encoding="utf-8")),
            "subset_summary": json.load(open(a2_sum_path, encoding="utf-8")),
        }

    # --- A4: adapter fake quantization (int8 / int4) -----------------------
    for bits in (8, 4):
        key = f"A4_adapter_quant_int{bits}"
        recon = os.path.join(RES, f"escape_a4_int{bits}_recon.json")
        evdir = os.path.join(RES, f"escape_a4_int{bits}")
        summ = os.path.join(evdir, "eval_summary_subset300.json")
        if not os.path.isfile(recon):
            rc = run([sys.executable, "-u", "src/escape_paths.py",
                      "a4-recon", "--adapter-dir", ckpt,
                      "--bits", str(bits), "--out", recon])
            if rc != 0:
                FAILED.append(f"escape A4 int{bits} recon rc={rc}")
        if not os.path.isfile(summ):
            rc = run([sys.executable, "-u", "src/evaluate_spider.py",
                      "--checkpoint_dir", ckpt, "--model_type", "bitnet",
                      "--data_dir", DATA, "--spider_db_dir", DB,
                      "--output_dir", evdir, "--eval_jsonl", subset,
                      "--eval_split_label", "subset300",
                      "--adapter_quant_bits", str(bits), "--seed", "42",
                      "--run_label", key])
            if rc != 0:
                FAILED.append(f"escape A4 int{bits} eval rc={rc}")
        if os.path.isfile(recon) and os.path.isfile(summ):
            payload["paths"][key] = {
                **json.load(open(recon, encoding="utf-8")),
                "subset_summary": json.load(open(summ, encoding="utf-8")),
            }

    # --- A3: runtime LoRA on llama.cpp TQ2_0 (if verified artifact) --------
    a3 = os.path.join(RES, "escape_a3_runtime_lora.json")
    if not os.path.isfile(a3):
        try:
            _try_a3(p, ckpt, subset, manifest)
        except Exception as exc:  # noqa: BLE001
            FAILED.append(f"escape A3 error: {type(exc).__name__}: {exc}")
            log(f"[warn] escape A3 failed: {type(exc).__name__}: {exc}")
    if os.path.isfile(a3):
        payload["paths"]["A3_runtime_lora_llamacpp"] = json.load(
            open(a3, encoding="utf-8"))
    else:
        payload["paths"]["A3_runtime_lora_llamacpp"] = {
            "available": False,
            "reason": ("adapter->GGUF conversion / llama.cpp --lora not "
                       "verified on this build (spec §12 fallback A2+A4)"),
        }

    # --- finalist reference on the same subset (from full-dev eval) --------
    label = selected_bitnet_label()
    if label and manifest.get("indices"):
        ref = os.path.join(RES, "b2", label, "eval_results_dev.json")
        if os.path.isfile(ref):
            payload["finalist_reference"] = {
                "run": label,
                "subset_ex": esc.subset_ex_from_results_file(
                    ref, manifest["indices"]),
            }

    os.makedirs(RES, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log(json.dumps(payload, indent=2))
    log(f"STAGE ESCAPE: wrote {out}")


def main():
    # Allow `colab exec` (which invokes the file with the kernel's own argv)
    # to drive stages:  --env ARGS="--stage plan"
    if os.environ.get("ARGS"):
        import shlex
        sys.argv = [sys.argv[0]] + shlex.split(os.environ["ARGS"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["plan", "engines", "gap", "escape", "all"])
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
    if args.stage in ("escape", "all"):
        stage_escape(p)
    if FAILED:
        log("\n[failed] " + "; ".join(FAILED))
        return 1
    log("\nPhase-2 stage complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
