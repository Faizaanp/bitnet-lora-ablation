# Kaggle Walkthrough — NL2SQL Efficiency Benchmarking Pipeline

This walkthrough explains how to run the entire benchmarking pipeline on Kaggle with 2× T4 GPUs, from dataset preparation through final paper-ready results.

---

## Overview: Notebook Structure

The pipeline is split across **6 separate Kaggle notebooks**, each handling one phase. This keeps sessions focused, avoids GPU timeout issues, and lets you rerun individual phases without repeating earlier work.

| # | Notebook | GPU Needed? | Est. Time | Output Saved To |
|---|----------|------------|-----------|-----------------|
| 1 | Dataset Preparation | No | 15-30 min | `/kaggle/working/data/` |
| 2 | Fine-tune Qwen (×3 runs) | Yes (T4×2) | 2-6 hrs each | `/kaggle/working/output/` |
| 3 | Fine-tune BitNet | Yes (T4×2) | 5-8 hrs | `/kaggle/working/output/` |
| 4 | Benchmark Qwen | Yes (T4×2) | 1-2 hrs | `/kaggle/working/results/` |
| 5 | Benchmark BitNet | Yes (T4×2) | 2-3 hrs | `/kaggle/working/results/` |
| 6 | Evaluate + Analyze | No (CPU OK) | 15 min | `/kaggle/working/figures/` |

> [!IMPORTANT]
> **Saving outputs between notebooks:** Kaggle wipes `/kaggle/working/` when a session ends. After each notebook completes, **save the output as a Kaggle dataset** (click "Save Version" → "Save & Run All" → the output becomes a dataset you can add as input to the next notebook). This is how you chain data between sessions.

---

## Prerequisites

### Datasets to Add as Kaggle Inputs

Before creating any notebook, add these datasets:

1. **Spider**: Search Kaggle Datasets for `spider` — use a complete upload that includes `tables.json`, `train_spider.json`, `dev.json`, and the `database/` folder with SQLite files. Common ones:
   - `spider` or `spider-dataset`
   - Note the mount path (e.g., `/kaggle/input/spider/`)

2. **BIRD**: Search for `bird-bench` or `bird-sql` — needs `train/train.json`, `dev/dev.json`, and database folders (`train_databases/`, `dev_databases/`). If not available on Kaggle:
   - Download from the [official BIRD website](https://bird-bench.github.io/)
   - Upload as a private Kaggle dataset

3. **Your scripts**: Upload all `.py` files from the `conferencepaper/` directory as a Kaggle dataset:
   - Create a new Kaggle Dataset called `nl2sql-benchmark-scripts`
   - Upload: `training_config.py`, `data_preparation.py`, `finetune_qwen.py`, `finetune_bitnet.py`, `benchmark_qwen.py`, `benchmark_bitnet.py`, `evaluate_accuracy.py`, `analysis.py`
   - This mounts at `/kaggle/input/nl2sql-benchmark-scripts/`

---

## Notebook 1: Dataset Preparation

**Settings:** CPU runtime is fine (no GPU needed).
**Inputs:** Spider dataset, BIRD dataset, your scripts dataset.

### Cell 1 — Install dependencies
```python
!pip install -q transformers datasets
```

### Cell 2 — Copy scripts to working directory
```python
import shutil, os, glob

# Copy all Python scripts to /kaggle/working/ so imports work
script_dir = "/kaggle/input/nl2sql-benchmark-scripts"
for f in glob.glob(os.path.join(script_dir, "*.py")):
    shutil.copy(f, "/kaggle/working/")

os.chdir("/kaggle/working")
```

### Cell 3 — Discover all mounted dataset paths
```python
import os

# Run this first to see exactly what Kaggle has mounted
print("All available input datasets:")
for item in sorted(os.listdir("/kaggle/input")):
    print(f"  /kaggle/input/{item}")
```

### Cell 4 — Set your paths and verify
```python
import os

# === UPDATE THESE TO MATCH YOUR KAGGLE DATASET MOUNT PATHS ===
SPIDER_DIR = "/kaggle/input/datasets/jeromeblanchet/yale-universitys-spider-10-nlp-dataset/spider"
BIRD_TRAIN = "/kaggle/input/datasets/faizaan001/dataset/data (2)/data/bird"   # birdtrain dataset
BIRD_DEV   = "/kaggle/input/<your-birddev-dataset-path>"                      # birddev dataset — update!
# =============================================================

for label, d in [("Spider", SPIDER_DIR), ("BIRD Train", BIRD_TRAIN), ("BIRD Dev", BIRD_DEV)]:
    print(f"\n{label}: {d}")
    if os.path.exists(d):
        for item in os.listdir(d)[:10]:
            print(f"  {item}")
    else:
        print(f"  NOT FOUND — update the path!")
```

### Cell 5 — Run data preparation
```python
import subprocess, sys

result = subprocess.run(
    [
        sys.executable, "data_preparation.py",
        "--spider_dir",     SPIDER_DIR,
        "--bird_train_dir", BIRD_TRAIN,
        "--bird_dev_dir",   BIRD_DEV,
        "--output_dir",     "/kaggle/working/data",
        "--max_seq_length", "2048",
    ],
    capture_output=True, text=True,
)
print(result.stdout)
if result.stderr:
    print("=== STDERR ===")
    print(result.stderr)
print(f"Return code: {result.returncode}")
```

> [!NOTE]
> Always use `subprocess.run([...])` with a list (never `!python ...` shell magic) when any path contains spaces or parentheses — the shell would interpret them as syntax.

### Cell 6 — Verify output
```python
import json, os

for f in sorted(os.listdir("/kaggle/working/data")):
    path = os.path.join("/kaggle/working/data", f)
    if f.endswith(".jsonl"):
        count = sum(1 for _ in open(path))
        print(f"{f}: {count} examples")
    elif f.endswith(".json"):
        with open(path) as fh:
            data = json.load(fh)
        print(f"{f}: {json.dumps(data, indent=2)[:200]}...")

# Quick sanity: view one example
with open("/kaggle/working/data/combined_train.jsonl") as f:
    example = json.loads(f.readline())
print("\nSample prompt (first 500 chars):")
print(example["text"][:500])
```

> [!TIP]
> After this notebook completes, **save the output as a dataset** (e.g., `nl2sql-prepared-data`). You'll add this as input to the fine-tuning notebooks.

---

## Notebook 2: Fine-tune Qwen2.5-3B (Run 3 times)

**Settings:** GPU T4×2, Internet ON (for model download on first run).
**Inputs:** `nl2sql-prepared-data` (from Notebook 1), `nl2sql-benchmark-scripts`.

> [!IMPORTANT]
> You need to run this notebook **3 times** with different `--precision` values: `4bit`, `8bit`, `bf16`. Save each run's output as a separate dataset.

### Cell 1 — Install dependencies
```python
# transformers >= 4.51 is required for native BitNet support (no trust_remote_code)
!pip install -q -U transformers
!pip install -q peft trl bitsandbytes accelerate datasets "torchao>=0.16.0"
```

### Cell 2 — Setup
```python
import shutil, os, glob

# Copy scripts
for f in glob.glob("/kaggle/input/nl2sql-benchmark-scripts/*.py"):
    shutil.copy(f, "/kaggle/working/")

# Copy prepared data
os.makedirs("/kaggle/working/data", exist_ok=True)
for f in glob.glob("/kaggle/input/nl2sql-prepared-data/data/*"):
    shutil.copy(f, "/kaggle/working/data/")

os.chdir("/kaggle/working")
```

### Cell 3 — Fine-tune (change precision per run)
```python
# === CHANGE THIS FOR EACH RUN ===
PRECISION = "4bit"  # Options: "4bit", "8bit", "bf16"
# =================================

!python finetune_qwen.py \
    --precision {PRECISION} \
    --data_dir /kaggle/working/data \
    --output_dir /kaggle/working/output/qwen-3b-{PRECISION}-lora \
    --sanity_check
```

### Cell 4 — Verify checkpoint
```python
import os, json

ckpt_dir = f"/kaggle/working/output/qwen-3b-{PRECISION}-lora"
print("Checkpoint contents:")
for root, dirs, files in os.walk(ckpt_dir):
    for f in files:
        path = os.path.join(root, f)
        size_mb = os.path.getsize(path) / (1024*1024)
        print(f"  {os.path.relpath(path, ckpt_dir)}: {size_mb:.1f} MB")

# Print training metrics
metrics_path = os.path.join(ckpt_dir, "training_metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        print("\nTraining metrics:")
        print(json.dumps(json.load(f), indent=2))
```

> [!TIP]
> Save output datasets as:
> - Run 1 (4bit): `qwen-4bit-checkpoint`
> - Run 2 (8bit): `qwen-8bit-checkpoint`
> - Run 3 (bf16): `qwen-bf16-checkpoint`

---

## Notebook 3: Fine-tune BitNet b1.58 2B4T

**Settings:** GPU T4×2, Internet ON.
**Inputs:** `nl2sql-prepared-data`, `nl2sql-benchmark-scripts`.

### Cell 1 — Install dependencies
```python
# transformers >= 4.51 is required for native BitNet support (no trust_remote_code)
!pip install -q -U transformers
!pip install -q peft trl accelerate datasets "torchao>=0.16.0"
```

### Cell 2 — Setup
```python
import shutil, os, glob

for f in glob.glob("/kaggle/input/nl2sql-benchmark-scripts/*.py"):
    shutil.copy(f, "/kaggle/working/")

os.makedirs("/kaggle/working/data", exist_ok=True)
for f in glob.glob("/kaggle/input/nl2sql-prepared-data/data/*"):
    shutil.copy(f, "/kaggle/working/data/")

os.chdir("/kaggle/working")
```

### Cell 3 — Fine-tune BitNet
```python
!python finetune_bitnet.py \
    --data_dir /kaggle/working/data \
    --output_dir /kaggle/working/output/bitnet-2b-lora \
    --sanity_check
```

### Cell 4 — Verify
```python
import os, json

ckpt_dir = "/kaggle/working/output/bitnet-2b-lora"
metrics_path = os.path.join(ckpt_dir, "training_metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        print(json.dumps(json.load(f), indent=2))
```

> [!TIP]
> Save output as: `bitnet-checkpoint`

---

## Notebook 4: Benchmark Qwen (All 3 Precisions)

**Settings:** GPU T4×2, Internet ON.
**Inputs:** `nl2sql-prepared-data`, `nl2sql-benchmark-scripts`, `qwen-4bit-checkpoint`, `qwen-8bit-checkpoint`, `qwen-bf16-checkpoint`.

### Cell 1 — Install
```python
!pip install -q transformers peft bitsandbytes accelerate
```

### Cell 2 — Setup
```python
import shutil, os, glob

for f in glob.glob("/kaggle/input/nl2sql-benchmark-scripts/*.py"):
    shutil.copy(f, "/kaggle/working/")

os.makedirs("/kaggle/working/data", exist_ok=True)
for f in glob.glob("/kaggle/input/nl2sql-prepared-data/data/*"):
    shutil.copy(f, "/kaggle/working/data/")

os.chdir("/kaggle/working")
```

### Cell 3 — Benchmark all Qwen configs
```python
import gc, torch

for precision in ["4bit", "8bit", "bf16"]:
    # Find the checkpoint path (adjust if your dataset names differ)
    ckpt_base = f"/kaggle/input/qwen-{precision}-checkpoint/output/qwen-3b-{precision}-lora/final"
    
    if not os.path.exists(ckpt_base):
        print(f"[WARN] Checkpoint not found: {ckpt_base}")
        # Try alternative paths
        import glob as g
        candidates = g.glob(f"/kaggle/input/qwen-{precision}*/output/*/final")
        if candidates:
            ckpt_base = candidates[0]
            print(f"  Using: {ckpt_base}")
        else:
            print(f"  Skipping {precision}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Benchmarking Qwen {precision}...")
    print(f"{'='*60}")
    
    !python benchmark_qwen.py \
        --precision {precision} \
        --checkpoint_dir {ckpt_base} \
        --data_dir /kaggle/working/data \
        --output_dir /kaggle/working/results

    # Clean up GPU memory between models
    gc.collect()
    torch.cuda.empty_cache()
```

### Cell 4 — Verify results
```python
import os

print("Results files:")
for f in sorted(os.listdir("/kaggle/working/results")):
    path = os.path.join("/kaggle/working/results", f)
    if f.endswith(".jsonl"):
        count = sum(1 for _ in open(path))
        print(f"  {f}: {count} results")
    else:
        print(f"  {f}")
```

> [!TIP]
> Save output as: `qwen-benchmark-results`

---

## Notebook 5: Benchmark BitNet (Dual-Path)

**Settings:** GPU T4×2, Internet ON.
**Inputs:** `nl2sql-prepared-data`, `nl2sql-benchmark-scripts`, `bitnet-checkpoint`, Spider dataset, BIRD dataset.

> [!WARNING]
> This notebook is the most complex — it runs transformers inference (accuracy), then builds bitnet.cpp, merges LoRA, converts to GGUF, and benchmarks through the C++ engine (speed). Budget extra time for the build step.

### Cell 1 — Install dependencies
```python
!pip install -q transformers peft accelerate "torchao>=0.16.0"
!sudo apt-get update -qq && sudo apt-get install -y -qq clang cmake
```

### Cell 2 — Setup
```python
import shutil, os, glob

for f in glob.glob("/kaggle/input/nl2sql-benchmark-scripts/*.py"):
    shutil.copy(f, "/kaggle/working/")

os.makedirs("/kaggle/working/data", exist_ok=True)
for f in glob.glob("/kaggle/input/nl2sql-prepared-data/data/*"):
    shutil.copy(f, "/kaggle/working/data/")

os.chdir("/kaggle/working")
```

### Cell 3 — Clone and build BitNet
```python
# Clone BitNet repository
!git clone --recursive https://github.com/microsoft/BitNet.git /kaggle/working/BitNet

# Build bitnet.cpp (same build steps from Phase 0 verification)
!rm -rf /kaggle/working/BitNet/build && \
cmake -S /kaggle/working/BitNet -B /kaggle/working/BitNet/build \
    -DBITNET_X86_TL2=OFF \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=ON && \
cmake --build /kaggle/working/BitNet/build --config Release && \
ls -la /kaggle/working/BitNet/build/bin/llama-cli
```

### Cell 4 — Run dual-path benchmark
```python
# Find BitNet checkpoint
BITNET_CKPT = "/kaggle/input/bitnet-checkpoint/output/bitnet-2b-lora/final"

# Adjust if path is different
import glob as g
if not os.path.exists(BITNET_CKPT):
    candidates = g.glob("/kaggle/input/bitnet*/output/*/final")
    if candidates:
        BITNET_CKPT = candidates[0]
        print(f"Using checkpoint: {BITNET_CKPT}")

!python benchmark_bitnet.py \
    --checkpoint_dir {BITNET_CKPT} \
    --data_dir /kaggle/working/data \
    --bitnet_dir /kaggle/working/BitNet \
    --output_dir /kaggle/working/results \
    --speed_n 200
```

> [!TIP]
> Save output as: `bitnet-benchmark-results`

---

## Notebook 6: Evaluate Accuracy + Generate Analysis

**Settings:** CPU is fine (no GPU needed), but GPU works too.
**Inputs:** `nl2sql-prepared-data`, `nl2sql-benchmark-scripts`, `qwen-benchmark-results`, `bitnet-benchmark-results`, Spider dataset, BIRD dataset, all checkpoint datasets (for training metrics).

### Cell 1 — Install
```python
!pip install -q matplotlib numpy
```

### Cell 2 — Setup
```python
import shutil, os, glob

for f in glob.glob("/kaggle/input/nl2sql-benchmark-scripts/*.py"):
    shutil.copy(f, "/kaggle/working/")

# Copy prepared data
os.makedirs("/kaggle/working/data", exist_ok=True)
for f in glob.glob("/kaggle/input/nl2sql-prepared-data/data/*"):
    shutil.copy(f, "/kaggle/working/data/")

# Merge all benchmark results into one directory
os.makedirs("/kaggle/working/results", exist_ok=True)
for dataset_name in ["qwen-benchmark-results", "bitnet-benchmark-results"]:
    src_dir = f"/kaggle/input/{dataset_name}/results"
    if os.path.exists(src_dir):
        for f in glob.glob(os.path.join(src_dir, "*")):
            shutil.copy(f, "/kaggle/working/results/")

# Copy checkpoint metrics (for training loss curves)
os.makedirs("/kaggle/working/output", exist_ok=True)
for ckpt_name in ["qwen-4bit-checkpoint", "qwen-8bit-checkpoint", 
                    "qwen-bf16-checkpoint", "bitnet-checkpoint"]:
    src = f"/kaggle/input/{ckpt_name}/output"
    if os.path.exists(src):
        for item in os.listdir(src):
            src_item = os.path.join(src, item)
            dst_item = os.path.join("/kaggle/working/output", item)
            if os.path.isdir(src_item) and not os.path.exists(dst_item):
                shutil.copytree(src_item, dst_item)

os.chdir("/kaggle/working")

print("Results files:")
for f in sorted(os.listdir("/kaggle/working/results")):
    print(f"  {f}")
```

### Cell 3 — Run accuracy evaluation
```python
# Adjust database paths to your Kaggle dataset mounts
SPIDER_DB_DIR = "/kaggle/input/spider/database"
BIRD_DB_DIR = "/kaggle/input/bird-bench/dev/dev_databases"

!python evaluate_accuracy.py \
    --results_dir /kaggle/working/results \
    --spider_db_dir {SPIDER_DB_DIR} \
    --bird_db_dir {BIRD_DB_DIR} \
    --output_dir /kaggle/working/results
```

### Cell 4 — Generate analysis and figures
```python
!python analysis.py \
    --results_dir /kaggle/working/results \
    --checkpoints_dir /kaggle/working/output \
    --output_dir /kaggle/working/figures
```

### Cell 5 — Display figures
```python
from IPython.display import Image, display
import os

figures_dir = "/kaggle/working/figures"
for f in sorted(os.listdir(figures_dir)):
    if f.endswith(".png"):
        print(f"\n{'='*40}")
        print(f)
        print(f"{'='*40}")
        display(Image(os.path.join(figures_dir, f)))
```

### Cell 6 — Display LaTeX tables
```python
# Ready to paste into your IEEE template
for f in ["results_table.tex", "training_table.tex"]:
    path = os.path.join("/kaggle/working/figures", f)
    if os.path.exists(path):
        print(f"\n{'='*40}")
        print(f)
        print(f"{'='*40}")
        with open(path) as fh:
            print(fh.read())
```

### Cell 7 — View full consolidated results
```python
import json

with open("/kaggle/working/figures/full_results.json") as f:
    results = json.load(f)

for r in results:
    print(json.dumps(r, indent=2))
    print()
```

> [!TIP]
> Save output as: `nl2sql-final-results` — this contains all figures, LaTeX tables, and the consolidated results JSON. Download the figures and `.tex` files for your paper.

---

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `OOM` during Qwen BF16 training | Reduce `QWEN_PER_DEVICE_BATCH` to 1 in `training_config.py` and increase `QWEN_GRAD_ACCUM` to 8 |
| `OOM` during BitNet training | Already using batch=1. Try reducing `MAX_SEQ_LENGTH` to 1536 in `training_config.py` |
| `torchao` version error | Ensure `pip install "torchao>=0.16.0"` — older versions break BitNet LoRA |
| `clang not found` during BitNet build | Run `sudo apt-get install -y clang` |
| `llama-cli not found` | Check that cmake build completed successfully with `-DLLAMA_BUILD_COMMON=ON` |
| `DataCollatorForCompletionOnlyLM` warning about response template | This usually means the tokenized response template wasn't found in some examples — harmless if rare, but check your data format if it's frequent |
| Kaggle session timeout mid-training | Save checkpoints more frequently: change `SAVE_STRATEGY` to `"steps"` and add `save_steps=200` in `training_config.py` |
| BIRD databases not found | Check that your BIRD dataset includes the actual SQLite files, not just the JSON metadata |

### GPU Memory Reference

| Config | Expected Peak Training Memory (per GPU) |
|--------|----------------------------------------|
| Qwen 4-bit | ~6-8 GB |
| Qwen 8-bit | ~8-10 GB |
| Qwen BF16 | ~12-14 GB (with gradient checkpointing) |
| BitNet | ~12-14 GB (with gradient checkpointing) |

### Verifying Data Flow Between Notebooks

When adding a previous notebook's output as input to the next notebook:
1. Go to the completed notebook → "Output" tab → verify files are there
2. In the new notebook → "Add Data" → search your username's datasets → add the output
3. Verify the mount path: `!ls /kaggle/input/<dataset-name>/`

---

## File Reference

| File | Purpose | When to Run |
|------|---------|-------------|
| `training_config.py` | Shared hyperparameters (imported by all other scripts) | Never run directly |
| `data_preparation.py` | Spider + BIRD → unified JSONL format | Notebook 1 |
| `finetune_qwen.py` | Qwen fine-tuning at 3 precision levels | Notebook 2 (×3) |
| `finetune_bitnet.py` | BitNet fine-tuning | Notebook 3 |
| `benchmark_qwen.py` | Qwen inference benchmarking | Notebook 4 |
| `benchmark_bitnet.py` | BitNet dual-path benchmarking | Notebook 5 |
| `evaluate_accuracy.py` | EX/EM accuracy computation | Notebook 6 |
| `analysis.py` | Figures + LaTeX tables | Notebook 6 |
