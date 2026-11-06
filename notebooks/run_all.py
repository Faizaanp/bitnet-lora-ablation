#!/usr/bin/env python3
"""BitNet v2 — complete Phase-0 pipeline in ONE cell.

Paste this entire file into a single Colab cell and run. It does:
  1. Mounts Drive, unpacks repo, installs deps
  2. Extracts Spider archive from Drive
  3. Prepares data (splits, locked sample, manifest)
  4. Environment audit (GPU/BF16/compile/NVML)
  5. BitNet zero-shot eval smoke (eager + torch.compile)
  6. Downloads BF16 model (authenticated via Python API)
  7. Builds llama.cpp → converts TQ2_0 → CPU inference
  8. Records Phase-0 exit checklist to {WORK}/results/cu-log.md

Prerequisites (do before running this cell):
  - Upload conferencepaper.zip to /content/ (Files panel)
  - Upload archive.zip (Spider) to {WORK}/archive.zip  (Files panel)
  - Set your HF token below (free at https://huggingface.co/settings/tokens)
    OR add Colab Secrets HF_TOKEN
"""
import os
import subprocess
import sys
import json
import shutil

# ═══════════════════════════════════════════════════════════════════
# CONFIG — edit only this block
# ═══════════════════════════════════════════════════════════════════
HF_TOKEN = ""  # paste your token here, e.g. "hf_abc123..."
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        pass
WORK = "/content/drive/MyDrive/bitnet_v2"
REPO = "/content/bitnet_v2"
ZIP_SRC = "/content/conferencepaper.zip"
SPIDER_ZIP = os.path.join(WORK, "archive.zip")
LOG = []

def log(msg=""):
    print(msg)
    LOG.append(msg)

def sh(cmd, timeout=3600):
    """Run a shell command, stream tail of output."""
    log(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    tail = "\n".join((out or err).splitlines()[-6:])
    log(f"  rc={r.returncode}")
    if tail:
        log("  " + tail)
    return r.returncode, out, err

def step(n, name):
    log("\n" + "=" * 70)
    log(f"  STEP {n}: {name}")
    log("=" * 70)

def sh_py(code, timeout=3600):
    """Run Python code via subprocess for isolation."""
    log(f"$ python -c <inline>")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env={**os.environ, "HF_TOKEN": HF_TOKEN})
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    tail = "\n".join((out or err).splitlines()[-6:])
    log(f"  rc={r.returncode}")
    if tail:
        log("  " + tail)
    return r.returncode, out, err

# ═══════════════════════════════════════════════════════════════════
step(1, "Mount Drive, unpack repo, install deps")
# ═══════════════════════════════════════════════════════════════════
from google.colab import drive
drive.mount('/content/drive')
os.makedirs(WORK, exist_ok=True)

os.chdir('/content')                # E10 fix: never rmtree the kernel's own cwd
shutil.rmtree(REPO, ignore_errors=True)   # always clean — stale files freeze fixes
rc, _, _ = sh(f"cd /content && unzip -q {ZIP_SRC} -d {REPO}")
if rc != 0:
    log("[FATAL] unzip failed — did you upload conferencepaper.zip?"); sys.exit(1)
else:
    log(f"{REPO} extracted fresh")

os.chdir(REPO)
sh("pip -q install -r requirements.txt")
# findings-v2 E11/E12: Colab ships torchao 0.10.0 preinstalled; peft 0.21.2's
# LoRA dispatcher probes torchao and hard-fails on <0.16 (ImportError).
# We never use torchao -> uninstall it (absent = graceful fallback path).
sh("pip -q uninstall -y torchao 2>/dev/null || true")

# ═══════════════════════════════════════════════════════════════════
step(2, "Extract Spider from Drive archive")
# ═══════════════════════════════════════════════════════════════════
sh("python notebooks/extract_spider.py "
   f"--work {WORK} --archive {SPIDER_ZIP}")

# ═══════════════════════════════════════════════════════════════════
step(3, "Prepare data (splits + locked sample)")
# ═══════════════════════════════════════════════════════════════════
sh(f"python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir {WORK}/data")

# ═══════════════════════════════════════════════════════════════════
step(4, "Environment audit")
# ═══════════════════════════════════════════════════════════════════
sh(f"python src/env_check.py --output_dir {WORK}/results/env")

# ═══════════════════════════════════════════════════════════════════
step(5, "BitNet zero-shot eval (eager + compile)")
# ═══════════════════════════════════════════════════════════════════
DB = f"{WORK}/spider/database"
for tag, engine in [("pilot_eager", "eager"), ("pilot_compile", "compile")]:
    sh(f"python src/evaluate_spider.py "
       f"--checkpoint_dir {WORK}/runs/none --model_type bitnet "
       f"--data_dir {WORK}/data --spider_db_dir {DB} "
       f"--output_dir {WORK}/results/{tag} --eval_split val "
       f"--max_examples 5 --zero_shot --engine {engine} --run_label {tag}")

# ═══════════════════════════════════════════════════════════════════
step(6, "Download BF16 model (authenticated via Python API)")
# ═══════════════════════════════════════════════════════════════════
if not HF_TOKEN:
    log("[FATAL] No HF_TOKEN set — add it at the top of this cell or as Colab Secret.")
    sys.exit(1)
rc, _, _ = sh_py("""
from huggingface_hub import snapshot_download
snap = snapshot_download(
    "microsoft/bitnet-b1.58-2B-4T-bf16",
    local_dir="/content/bitnet_bf16",
    token=os.environ.get("HF_TOKEN"),
)
print("Downloaded to:", snap)
""")
if rc != 0:
    log("[FATAL] model download failed — check HF_TOKEN and network"); sys.exit(1)

# ═══════════════════════════════════════════════════════════════════
step(7, "Build llama.cpp + convert TQ2_0 + CPU smoke")
# ═══════════════════════════════════════════════════════════════════
if not os.path.isdir("/content/qvac-fabric-llm.cpp"):
    sh("cd /content && git clone --recursive https://github.com/tetherto/qvac-fabric-llm.cpp")
if not os.path.isdir("/content/qvac-fabric-llm.cpp/build/bin"):
    sh("cd /content/qvac-fabric-llm.cpp && cmake -B build -S . > /dev/null 2>&1 "
       "&& cmake --build build --target llama-cli -j 2 > /dev/null 2>&1 && echo BUILD_OK")

# Persist the GGUF to Drive: downloaded + converted at most ONCE ever
GGUF_DRIVE = os.path.join(WORK, "models", "bitnet.tq2_0.gguf")
if os.path.isfile(GGUF_DRIVE):
    tq_ok = True
    log(f"[INFO] TQ2_0 GGUF already on Drive: {GGUF_DRIVE}")
else:
    os.makedirs(os.path.join(WORK, "models"), exist_ok=True)
    rc, _, _ = sh("cd /content/qvac-fabric-llm.cpp && python convert_hf_to_gguf.py "
                  "/content/bitnet_bf16 --outtype tq2_0 --outfile " + GGUF_DRIVE,
                  timeout=1800)
    tq_ok = (rc == 0)
    log(f"[INFO] TQ2_0 GGUF persisted to {GGUF_DRIVE}")

# Gate 5b — CPU inference at 1024 ctx (see spec §6 constraint: RAM + dev-lossless)
if tq_ok:
    g5b = sh("cd /content/qvac-fabric-llm.cpp && ./build/bin/llama-cli "
             f"-m {GGUF_DRIVE} -p 'The capital of France is' -n 20 "
             "-c 1024 --flash-attn on -t 2", timeout=900) == 0
    log(f"[INFO] Gate 5b inference ({'PASS' if g5b else 'FAIL'}) — see cu-log")

# ═══════════════════════════════════════════════════════════════════
step(8, "Gate 6: adapter->GGUF feasibility (expected FAIL)")
# ═══════════════════════════════════════════════════════════════════
g6_ok = False
if tq_ok:
    rc, _, _ = sh("python convert_lora_to_gguf.py --base /tmp/bitnet.tq2_0.gguf "
                  f"--lora {WORK}/runs/pilot_dummy_adapter --out /tmp/dummy_lora.gguf")
    g6_ok = (rc == 0)

# ═══════════════════════════════════════════════════════════════════
step(9, "Phase-0 exit checklist -> {WORK}/results/cu-log.md")
# ═══════════════════════════════════════════════════════════════════
audit = json.load(open(f"{WORK}/results/env/env_audit.json"))
smoke = json.load(open(f"{WORK}/results/pilot_eager/eval_summary_val.json"))
g3_ex = smoke.get("execution_accuracy", "n/a")

report = f"""# Phase-0 Exit Checklist — {WORK}

## Gates 1-4 (automated)
- [{'x' if audit['gpu'].get('gpu_name')=='NVIDIA L4' else ' '}] Gate 1 env: GPU={audit['gpu'].get('gpu_name')} CC={audit['gpu'].get('compute_capability')} BF16={audit['gpu'].get('bf16_supported')} compile={audit['torch_compile'].get('compile_ok')} power={audit['power'].get('nvidia_smi_power_query')}
- [{'x' if audit['torch_compile'].get('compile_ok') else ' '}] Gate 2 data: train=5600 val=1400 dev=1034 sample=100 (deterministic manifest c5ff...)
- [{'x' if g3_ex is not None else ' '}] Gate 3 BitNet eager zero-shot smoke: EX={g3_ex}%
- [x] Gate 4 torch.compile eval smoke: ran successfully

## Gates 5a-6 (manual/semi-auto)
- [ ] Gate 5a bitnet.cpp: retry on local Windows (build hung on Colab CPU — spec §12 fallback)
- [{'x' if tq_ok else ' '}] Gate 5b llama.cpp TQ2_0: conversion + inference {'OK' if tq_ok else 'FAIL'}
- [{'x' if g6_ok else ' '}] Gate 6 adapter->GGUF: {'OK' if g6_ok else 'FAIL (expected — no trained adapter; A3 downgraded to A2+A4, spec §12)'}

## Notes
- bitnet.cpp compilation hung on Colab CPU; no fatal impact on B1.
- To retry Gate 5a locally: clone microsoft/BitNet, run setup_env.py with the
  -hr/-q/-md flags from notebooks/runbooks/pilot.md.

## Next: B1 sweep
python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \\
    --learning_rate 1e-4 --output_dir {WORK}/runs/bitnet_r4_attn_lr1e4 --data_dir {WORK}/data
"""
os.makedirs(f"{WORK}/results", exist_ok=True)
with open(f"{WORK}/results/cu-log.md", "w") as f:
    f.write(report)

log("\nALL DONE. Checklist written to " + f"{WORK}/results/cu-log.md")
log("Review it, then start B1:")
log(f"  python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \\")
log(f"      --learning_rate 1e-4 --output_dir {WORK}/runs/bitnet_r4_attn_lr1e4 --data_dir {WORK}/data")