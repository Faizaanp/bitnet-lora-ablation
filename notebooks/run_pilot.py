#!/usr/bin/env python3
"""Colab Phase-0 pilot — runnable script version of notebooks/runbooks/pilot.md.

Usage on Colab (after one-time setup):
    drive.mount('/content/drive')
    WORK = "/content/drive/MyDrive/bitnet_v2"
    REPO = "/content/bitnet_v2"
    !git clone <REPO_URL> {REPO}
    !pip -q install -r {REPO}/requirements.txt
    !python {REPO}/notebooks/run_pilot.py --work {WORK} --repo {REPO} --spider_dir {WORK}/spider

Gates 1-4 are fully automated with PASS/FAIL checks.
Gates 5-6 (bitnet.cpp + llama.cpp builds, adapter->GGUF) are printed as
manual commands: they need clang/cmake and are machine-specific.
"""
import argparse
import json
import os
import subprocess
import sys


def run(cmd, cwd=None, timeout=600):
    """Run a shell command; return (rc, stdout, stderr)."""
    print(f"\n>>> {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.stdout:
        print(r.stdout.strip())
    if r.stderr:
        print("STDERR:", r.stderr.strip()[:500])
    return r.returncode, r.stdout, r.stderr


def gate(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"\n[{status}] Gate {name}" + (f" — {detail}" if detail else ""))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/content/drive/MyDrive/bitnet_v2",
                    help="persistent Drive workspace (default: /content/drive/MyDrive/bitnet_v2)")
    ap.add_argument("--repo", default="/content/bitnet_v2",
                    help="path to cloned/extracted repo (default: /content/bitnet_v2)")
    ap.add_argument("--spider_dir", default=None,
                    help="path to Spider data (default: {work}/spider)")
    args = ap.parse_args()
    if args.spider_dir is None:
        args.spider_dir = f"{args.work}/spider"

    WORK, REPO = args.work, args.repo
    print("=" * 70)
    print("BitNet v2 - Phase-0 Pilot")
    print("=" * 70)
    print(f"  WORK       = {WORK}")
    print(f"  REPO       = {REPO}")
    print(f"  SPIDER_DIR = {args.spider_dir}")
    print("=" * 70)
    print("Tip: override any of the above with --work / --repo / --spider_dir")
    print()
    os.makedirs(f"{WORK}/results", exist_ok=True)
    os.chdir(REPO)
    all_ok = True

    # ---------------------------------------------------------------- Gate 1
    rc, out, _ = run(["python", "src/env_check.py",
                       "--output_dir", f"{WORK}/results/env"], timeout=300)
    audit = json.load(open(f"{WORK}/results/env/env_audit.json"))
    g1 = (audit["gpu"].get("gpu_name") == "NVIDIA L4" and
          audit["gpu"].get("bf16_supported") is True and
          audit["torch_compile"].get("compile_ok") is True and
          audit["power"].get("nvidia_smi_power_query") is True)
    all_ok &= gate(1, g1,
                   f"gpu={audit['gpu'].get('gpu_name')} "
                   f"bf16={audit['gpu'].get('bf16_supported')} "
                   f"compile={audit['torch_compile'].get('compile_ok')} "
                   f"power={audit['power'].get('nvidia_smi_power_query')}")
    if not g1:
        print("Gate 1 failed — fix environment before proceeding.")

    # ---------------------------------------------------------------- Gate 2
    rc, _, _ = run(["python", "src/prepare_spider.py",
                    "--spider_dir", args.spider_dir, "--output_dir", f"{WORK}/data"],
                   timeout=300)
    audit = json.load(open(f"{WORK}/data/data_audit.json"))
    g2 = (audit.get("dev") == 1034 and audit.get("sample") == 100 and
          audit.get("dev_size_matches_constant") is True)
    all_ok &= gate(2, g2, json.dumps(audit))
    # determinism check
    run(["python", "src/prepare_spider.py", "--spider_dir", args.spider_dir,
         "--output_dir", "/tmp/data2"], timeout=300)
    import hashlib
    h1 = hashlib.md5(open(f"{WORK}/data/sample_manifest.json", "rb").read()).hexdigest()
    h2 = hashlib.md5(open("/tmp/data2/sample_manifest.json", "rb").read()).hexdigest()
    g2b = h1 == h2
    all_ok &= gate("2b", g2b, f"manifest hash {h1} {'==' if g2b else '!='} {h2}")

    # ---------------------------------------------------------------- Gate 3
    eval_script = os.path.join(REPO, "src", "evaluate_spider.py")
    print(f"\n  [debug] evaluate_spider.py path: {eval_script}")
    print(f"  [debug] file exists: {os.path.isfile(eval_script)}")
    if os.path.isfile(eval_script):
        with open(eval_script) as _f:
            _content = _f.read()
        print(f"  [debug] has --zero_shot flag: {'--zero_shot' in _content}")
        print(f"  [debug] has --run_label flag: {'--run_label' in _content}")
        print(f"  [debug] file size: {os.path.getsize(eval_script)} bytes")
    if not os.path.isfile(eval_script) or "--zero_shot" not in open(eval_script).read():
        print("\n  [ERROR] evaluate_spider.py is missing v2 flags!")
        print("  The file at", eval_script, "does not contain --zero_shot.")
        print("  Please re-extract the zip: rm -rf /content/bitnet_v2 && unzip -q conferencepaper.zip -d /content/bitnet_v2")
        all_ok = False
        gate(3, False, "stale evaluate_spider.py — re-extract zip")
    else:
        rc, _, _ = run(["python", eval_script,
                        "--checkpoint_dir", f"{WORK}/runs/none", "--model_type", "bitnet",
                        "--data_dir", f"{WORK}/data",
                        "--spider_db_dir", f"{args.spider_dir}/database",
                        "--output_dir", f"{WORK}/results/pilot",
                        "--eval_split", "val", "--max_examples", "5",
                        "--zero_shot", "--run_label", "pilot_zero_shot"], timeout=600)
        s = json.load(open(f"{WORK}/results/pilot/eval_summary_val.json"))
        g3 = s.get("ex_correct", 0) >= 0 and s.get("total_examples") == 5
        res = json.load(open(f"{WORK}/results/pilot/eval_results_val.json"))
        degenerate = all(r.get("pred_sql", "") in ("", "!!!") for r in res)
        g3 = g3 and not degenerate
        all_ok &= gate(3, g3, f"EX={s.get('execution_accuracy')}% "
                              f"degenerate={degenerate}")

    # ---------------------------------------------------------------- Gate 4
    rc, _, _ = run(["python", eval_script,
                    "--checkpoint_dir", f"{WORK}/runs/none", "--model_type", "bitnet",
                    "--data_dir", f"{WORK}/data",
                    "--spider_db_dir", f"{args.spider_dir}/database",
                    "--output_dir", f"{WORK}/results/pilot_compile",
                    "--eval_split", "val", "--max_examples", "5",
                    "--zero_shot", "--engine", "compile",
                    "--run_label", "pilot_compile"], timeout=600)
    s2 = json.load(open(f"{WORK}/results/pilot_compile/eval_summary_val.json"))
    g4 = s2.get("engine") == "compile"
    all_ok &= gate(4, g4, f"engine={s2.get('engine')}")

    # ---------------------------------------------------------------- Gates 5-6 (manual)
    print("\n" + "=" * 70)
    print("GATES 5-6 ARE MANUAL (machine-specific builds). Run these cells:")
    print("=" * 70)
    print("""
# Gate 5a — bitnet.cpp (official CPU kernels)
%cd /content
!git clone --recursive https://github.com/microsoft/BitNet.git
%cd BitNet
!python setup_env.py --quant-type i2_s -hf microsoft/bitnet-b1.58-2B-4T-gguf
!python run_inference.py models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \\
    --prompt "The capital of France is" --gen 20
# PASS: builds clean; generates >=5 tok/s on Colab CPU (record actual tok/s)

# Gate 5b — llama.cpp TQ formats (QVAC fork)
%cd /content
!git clone --recursive https://github.com/tetherto/qvac-fabric-llm.cpp
%cd qvac-fabric-llm.cpp
!cmake -B build && cmake --build build --target llama-cli -j 2
!python convert_hf_to_gguf.py /root/.cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T-bf16 \\
    --outtype tq2_0 --outfile /tmp/bitnet.tq2_0.gguf
!./build/bin/llama-cli -m /tmp/bitnet.tq2_0.gguf -p "The capital of France is" -n 20 --flash-attn off
# PASS: conversion succeeds; coherent text (record tok/s)

# Gate 6 — LoRA adapter -> GGUF conversion feasibility (A3)
!python convert_lora_to_gguf.py --base /tmp/bitnet.tq2_0.gguf \\
    --lora {WORK}/runs/pilot_dummy_adapter --out /tmp/dummy_lora.gguf
# PASS: converter runs (any failure -> A3 downgraded to A2+A4; record in cu-log)
""".format(WORK=WORK))

    # ---------------------------------------------------------------- Summary
    print("\n" + "=" * 70)
    print("PHASE-0 EXIT CHECKLIST")
    print("=" * 70)
    print(f"  Gates 1-4 automated: {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    print("  Gates 5-6: manual — record evidence in {WORK}/results/cu-log.md")
    print("  Do NOT start B1 until all six gates are recorded.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
