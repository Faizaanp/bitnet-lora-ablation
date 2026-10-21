# Walkthrough: BitNet LoRA Ablation Study — Step-by-Step Kaggle Guide

This document walks you through running the entire ablation study from start to finish on Kaggle with 2× T4 GPUs. Every command is copy-pasteable.

---

## Prerequisites

- **Kaggle account** with GPU quota (2× T4 sessions)
- **Spider dataset** uploaded as a Kaggle dataset (or accessible from HuggingFace)
- All scripts in `ablation/` uploaded as a Kaggle dataset (e.g., `ablation-scripts`)

---

## Overview

| Phase | Notebooks | GPU | Est. Time |
|-------|-----------|-----|-----------|
| 0. Setup | 1 | CPU | 30 min |
| 1. Pilot | 1 | T4×2 | 1-2 hrs |
| 2. Rank Sweep | 4 | T4×2 | 5-6 hrs each |
| 3. Layer Sweep | 2 | T4×2 | 4-5 hrs each |
| 4. LR Sweep | 2 | T4×2 | 5 hrs each |
| 5. Final + Baseline | 4 | T4×2 | 5-6 hrs each |
| 6. Evaluation (300 samples) | 1 | T4×2 | ~10 min/model |
| **6.5. Final Validation (Top-2)** | 2 | T4×2 | **~35 min each** |
| 7. Analysis | 1 | CPU | 15 min |

**Total GPU hours: ~60-80 hrs (~3 weeks on Kaggle)**

---

## Phase 0: Data Preparation (CPU Notebook)

> [!IMPORTANT]
> This runs on CPU only — no GPU needed. Save output as a Kaggle dataset.

### Step 0.1: Upload Scripts

Upload the entire `ablation/` directory as a Kaggle dataset named `ablation-scripts`.

### Step 0.2: Install Dependencies

```python
!pip install -q transformers datasets peft huggingface_hub
```

### Step 0.3: Prepare Spider Data

```python
import subprocess
import sys

# Set up paths
SCRIPTS = "/kaggle/input/ablation-scripts"
sys.path.insert(0, SCRIPTS)

result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/prepare_spider.py",
     "--spider_dir", "/kaggle/input/spider",
     "--output_dir", "/kaggle/working/data",
     "--val_ratio", "0.20",
     "--val_seed", "42"],
    capture_output=True, text=True,
)
print(result.stdout)
if result.returncode != 0:
    print("STDERR:", result.stderr)
```

### Step 0.4: Verify Output

```python
import json

for f in ["spider_train.jsonl", "spider_val.jsonl", "spider_dev.jsonl"]:
    count = sum(1 for _ in open(f"/kaggle/working/data/{f}"))
    print(f"{f}: {count} examples")

# Expected:
#   spider_train.jsonl: ~5,600 examples (80%)
#   spider_val.jsonl:   ~1,400 examples (20%)
#   spider_dev.jsonl:   ~1,034 examples

with open("/kaggle/working/data/split_info.json") as f:
    info = json.load(f)
print(f"\nSplit info: train={info['train_size']}, val={info['val_size']}, seed={info['seed']}")
```

### Step 0.5: Save as Kaggle Dataset

- Go to **File → Save Version** → **Dataset**
- Name it `ablation-data`
- This dataset will be input for ALL subsequent notebooks

---

## Phase 1: Pilot Verification (GPU Notebook)

> [!IMPORTANT]
> This validates the entire pipeline before committing to expensive sweep runs.
> **DO NOT skip this phase.**

### Step 1.1: Setup

```python
!pip install -q transformers>=4.51 datasets peft trl accelerate "torchao>=0.16.0" bitsandbytes

import sys
SCRIPTS = "/kaggle/input/ablation-scripts"
sys.path.insert(0, SCRIPTS)
```

### Step 1.2: Run Pilot

```python
import subprocess

result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/pilot.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/pilot"],
    capture_output=True, text=True, timeout=3600,
)
print(result.stdout[-3000:])  # last 3000 chars
if result.returncode != 0:
    print("STDERR:", result.stderr[-2000:])
```

### Step 1.3: Review Pilot Results

```python
import json

with open("/kaggle/working/runs/pilot/pilot_metrics.json") as f:
    pilot = json.load(f)

print(f"Overall: {pilot['overall_status']}")
for check, data in pilot["checks"].items():
    status = data.get("status", "?")
    print(f"  {check}: {status}")
```

> [!CAUTION]
> If any check shows `fail`, STOP and debug before proceeding.
> Common issues:
> - `torchao` not installed → `pip install torchao>=0.16.0`
> - OOM → reduce `max_seq_length` to 1536
> - LoRA targets not found → check `transformers` version ≥ 4.51

---

## Phase 2: Rank Sweep (4 GPU Notebooks)

Each run is a **separate Kaggle session** (to avoid 12-hour timeout).

### Run 2.1: Rank = 8 (Baseline)

```python
!pip install -q transformers>=4.51 datasets peft trl accelerate "torchao>=0.16.0" bitsandbytes

import sys, subprocess
SCRIPTS = "/kaggle/input/ablation-scripts"
sys.path.insert(0, SCRIPTS)

result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/train_bitnet.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/bitnet_r8_all_lr1e4",
     "--rank", "8",
     "--learning_rate", "1e-4",
     "--sanity_check"],
    capture_output=False, text=True,
)
```

After completion, **save output as dataset**: `bitnet-r8-all-lr1e4`

### Run 2.2: Rank = 4

Same as above but change:
```python
     "--rank", "4",
     "--output_dir", "/kaggle/working/runs/bitnet_r4_all_lr1e4",
```
Save as: `bitnet-r4-all-lr1e4`

### Run 2.3: Rank = 16

```python
     "--rank", "16",
     "--output_dir", "/kaggle/working/runs/bitnet_r16_all_lr1e4",
```
Save as: `bitnet-r16-all-lr1e4`

### Run 2.4: Rank = 32

```python
     "--rank", "32",
     "--output_dir", "/kaggle/working/runs/bitnet_r32_all_lr1e4",
```
Save as: `bitnet-r32-all-lr1e4`

### Phase 2 Checkpoint: Evaluate Rank Sweep on Validation

> [!IMPORTANT]
> Evaluate on `val` split (NOT `dev`!) to select the best rank.

> [!WARNING]
> **If a run timed out (12 hr Kaggle limit)**, its dataset will have an empty `runs/` folder or only
> a `checkpoint-N/` folder but no `final/`. The code below handles both cases automatically.
> If `runs/` is completely empty, that training session timed out before saving anything — you must
> re-run that rank in a fresh session with `--num_epochs 1` to guarantee it finishes.

Run this in a **new GPU notebook** that inputs all 4 rank sweep datasets:

```python
!pip install -q transformers>=4.51 datasets peft trl accelerate "torchao>=0.16.0"

import sys, subprocess, os, glob
SCRIPTS = "/kaggle/input/ablation-scripts"
sys.path.insert(0, SCRIPTS)

def find_checkpoint(run_name):
    """Find the best available checkpoint for a run."""
    dataset_name = run_name.replace('_', '-')
    run_dir = f"/kaggle/input/{dataset_name}/runs/{run_name}"

    # Best case: 'final' directory exists with adapter_config.json
    final_dir = f"{run_dir}/final"
    if os.path.exists(os.path.join(final_dir, "adapter_config.json")):
        return final_dir, "final"

    # Fallback: find the latest checkpoint-N directory
    checkpoints = sorted(
        glob.glob(f"{run_dir}/checkpoint-*"),
        key=lambda x: int(x.split("-")[-1])
    )
    if checkpoints:
        latest = checkpoints[-1]
        if os.path.exists(os.path.join(latest, "adapter_config.json")):
            return latest, os.path.basename(latest)

    return None, None

# Evaluate each rank on validation set
for run_name in ["bitnet_r4_all_lr1e4", "bitnet_r8_all_lr1e4",
                 "bitnet_r16_all_lr1e4", "bitnet_r32_all_lr1e4"]:

    checkpoint, ckpt_type = find_checkpoint(run_name)

    if checkpoint is None:
        print(f"\n❌ SKIP {run_name}: No valid checkpoint found.")
        print(f"   → Run was likely empty or timed out before saving.")
        print(f"   → Re-run this rank with --num_epochs 1 in a fresh session.\n")
        continue

    if ckpt_type != "final":
        print(f"\n⚠️  {run_name}: 'final' not found. Using {ckpt_type} instead.")
        print(f"   → Results may be from a partially trained model.\n")
    else:
        print(f"\n✅ {run_name}: Using 'final' checkpoint.")

    output = f"/kaggle/working/eval/{run_name}"
    subprocess.run(
        [sys.executable, f"{SCRIPTS}/evaluate_spider.py",
         "--checkpoint_dir", checkpoint,
         "--model_type", "bitnet",
         "--data_dir", "/kaggle/input/ablation-data/data",
         "--eval_split", "val",
         "--spider_db_dir", "/kaggle/input/spider/database",
         "--output_dir", output],
        capture_output=False, text=True,
    )
```

**Review results** and pick the rank with highest validation Execution Accuracy.
Write it down: `BEST_RANK = ???`

---

## Phase 3: Layer Sweep (2 GPU Notebooks)

Use `BEST_RANK` from Phase 2. The "all modules" config is already done (it was the baseline).

### Run 3.1: Attention Only

```python
result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/train_bitnet.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/bitnet_r{BEST_RANK}_attn_lr1e4",
     "--rank", str(BEST_RANK),
     "--target_modules", "q_proj", "k_proj", "v_proj", "o_proj",
     "--learning_rate", "1e-4"],
    capture_output=False, text=True,
)
```

### Run 3.2: MLP Only

```python
result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/train_bitnet.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/bitnet_r{BEST_RANK}_mlp_lr1e4",
     "--rank", str(BEST_RANK),
     "--target_modules", "gate_proj", "up_proj", "down_proj",
     "--learning_rate", "1e-4"],
    capture_output=False, text=True,
)
```

### Phase 3 Checkpoint: Evaluate Layer Sweep on Validation

Same pattern as Phase 2 evaluation — run on `val`, pick `BEST_TARGETS`.

---

## Phase 4: Learning Rate Sweep (2 GPU Notebooks)

Use `BEST_RANK` and `BEST_TARGETS`. The default LR (1e-4) is already done.

### Run 4.1: LR = 5e-5 (0.5× baseline)

```python
     "--rank", str(BEST_RANK),
     "--target_modules", *BEST_TARGETS,
     "--learning_rate", "5e-5",
     "--output_dir", "/kaggle/working/runs/bitnet_r{BEST_RANK}_{BEST_TGT}_lr5e5",
```

### Run 4.2: LR = 2e-4 (2× baseline)

```python
     "--learning_rate", "2e-4",
     "--output_dir", "/kaggle/working/runs/bitnet_r{BEST_RANK}_{BEST_TGT}_lr2e4",
```

### Phase 4 Checkpoint: Evaluate & Lock Configuration

Evaluate all LR variants on `val`. Select `BEST_LR`.

> [!CAUTION]
> After this point, the BitNet configuration is **locked**. No more hyperparameter changes.
> Document: `BEST_RANK`, `BEST_TARGETS`, `BEST_LR`.

---

## Phase 5: Final Validation + Qwen Baseline (4 GPU Notebooks)

### Run 5.1-5.3: BitNet Multi-Seed (3 sessions)

```python
# Seed 42
result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/train_bitnet.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/bitnet_final_seed42",
     "--rank", str(BEST_RANK),
     "--target_modules", *BEST_TARGETS,
     "--learning_rate", str(BEST_LR),
     "--seed", "42"],
    capture_output=False, text=True,
)
```

Repeat with `--seed 123` and `--seed 456`.

### Run 5.4: Qwen 4-bit Matched Baseline

```python
result = subprocess.run(
    [sys.executable, f"{SCRIPTS}/train_qwen.py",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/runs/qwen_4bit_matched",
     "--rank", str(BEST_RANK),
     "--target_modules", *BEST_TARGETS,
     "--learning_rate", str(BEST_LR),
     "--seed", "42"],
    capture_output=False, text=True,
)
```

---

## Phase 6: Final Evaluation + Benchmarks (GPU Notebook)

> [!IMPORTANT]
> Now use `--eval_split dev` (the held-out Spider dev set). This is the ONLY time you evaluate on dev.

### Step 6.1: Evaluate All Final Runs on Dev

```python
# Evaluate BitNet seed runs
for seed in [42, 123, 456]:
    run_name = f"bitnet_final_seed{seed}"
    subprocess.run(
        [sys.executable, f"{SCRIPTS}/evaluate_spider.py",
         "--checkpoint_dir", f"/kaggle/input/{run_name.replace('_', '-')}/runs/{run_name}/final",
         "--model_type", "bitnet",
         "--data_dir", "/kaggle/input/ablation-data/data",
         "--eval_split", "dev",
         "--spider_db_dir", "/kaggle/input/spider/database",
         "--output_dir", f"/kaggle/working/eval/{run_name}"],
        capture_output=False, text=True,
    )

# Evaluate Qwen baseline
subprocess.run(
    [sys.executable, f"{SCRIPTS}/evaluate_spider.py",
     "--checkpoint_dir", "/kaggle/input/qwen-4bit-matched/runs/qwen_4bit_matched/final",
     "--model_type", "qwen_4bit",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--eval_split", "dev",
     "--spider_db_dir", "/kaggle/input/spider/database",
     "--output_dir", "/kaggle/working/eval/qwen_4bit_matched"],
    capture_output=False, text=True,
)
```

### Step 6.2: Inference Benchmarks

```python
# BitNet benchmark
subprocess.run(
    [sys.executable, f"{SCRIPTS}/benchmark_inference.py",
     "--model_type", "bitnet",
     "--checkpoint_dir", "/kaggle/input/bitnet-final-seed42/runs/bitnet_final_seed42/final",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/results",
     "--num_examples", "200"],
    capture_output=False, text=True,
)

# Qwen benchmark
subprocess.run(
    [sys.executable, f"{SCRIPTS}/benchmark_inference.py",
     "--model_type", "qwen_4bit",
     "--checkpoint_dir", "/kaggle/input/qwen-4bit-matched/runs/qwen_4bit_matched/final",
     "--data_dir", "/kaggle/input/ablation-data/data",
     "--output_dir", "/kaggle/working/results",
     "--num_examples", "200"],
    capture_output=False, text=True,
)
```

---

## Phase 7: Analysis & Figures (CPU Notebook)

### Step 7.1: Collect All Results

Before running analysis, make sure ALL eval results and benchmark results are
accessible as input datasets.

### Step 7.2: Build Results

```python
import subprocess, sys

SCRIPTS = "/kaggle/input/ablation-scripts"
sys.path.insert(0, SCRIPTS)

# Copy all metrics.json and eval_summary files into a unified runs/ directory
# (You may need to symlink or copy from multiple input datasets)

subprocess.run(
    [sys.executable, f"{SCRIPTS}/build_results.py",
     "--runs_dir", "/kaggle/working/runs",
     "--output_dir", "/kaggle/working/figures"],
    capture_output=False, text=True,
)
```

### Step 7.3: Review Outputs

```python
import os

for f in sorted(os.listdir("/kaggle/working/figures")):
    size = os.path.getsize(f"/kaggle/working/figures/{f}")
    print(f"  {f} ({size/1024:.1f} KB)")
```

Expected outputs:
- `fig1_rank_vs_accuracy.png` — rank sweep results
- `fig2_accuracy_vs_params.png` — Pareto frontier
- `fig3_target_vs_accuracy.png` — layer sweep results
- `fig4_lr_vs_accuracy.png` — LR sensitivity
- `fig5_accuracy_vs_memory.png` — accuracy vs memory
- `fig6_throughput_comparison.png` — BitNet vs Qwen throughput
- `table1_ablation.tex` — full ablation results table
- `table2_comparison.tex` — final comparison table
- `results_all.csv` — all run data

---

## Troubleshooting

### OOM During Training

```python
# Reduce sequence length
"--max_seq_length", "1536",

# Or increase gradient accumulation (reduces memory at cost of speed)
"--gradient_accumulation", "16",
```

### Kaggle Session Timeout (12 hrs)

Each run should complete within a single session (~5 hrs). If a run times out:
1. Check if any checkpoint was saved (look for `checkpoint-*/`)
2. If yes, resume training from the checkpoint (not currently supported — would need script modification)
3. If no, reduce `max_seq_length` or `num_epochs` and re-run

### `torchao` Import Error

```python
!pip install "torchao>=0.16.0"
```

### BitNet Model Load Failure

```python
# Ensure transformers >= 4.51
!pip install transformers>=4.51
```

### Low Accuracy (< 10% EX on validation)

Check:
1. Prompt format is correct (print 3 examples)
2. Training loss was actually decreasing (check `loss_history.json`)
3. Schema extraction worked (check `spider_train.jsonl` for empty schemas)

---

## Quick Reference: All Experiment Commands

```bash
# Phase 0: Data
python prepare_spider.py --spider_dir /kaggle/input/spider --output_dir /kaggle/working/data

# Phase 1: Pilot
python pilot.py --data_dir /kaggle/working/data --output_dir /kaggle/working/runs/pilot

# Phase 2: Rank sweep (4 runs)
python train_bitnet.py --rank 4  --output_dir runs/bitnet_r4_all_lr1e4  --sanity_check
python train_bitnet.py --rank 8  --output_dir runs/bitnet_r8_all_lr1e4  --sanity_check
python train_bitnet.py --rank 16 --output_dir runs/bitnet_r16_all_lr1e4
python train_bitnet.py --rank 32 --output_dir runs/bitnet_r32_all_lr1e4

# Phase 2 eval
python evaluate_spider.py --checkpoint_dir runs/bitnet_r{R}_all_lr1e4/final --model_type bitnet --eval_split val

# Phase 3: Layer sweep (2 runs)
python train_bitnet.py --rank {R} --target_modules q_proj k_proj v_proj o_proj --output_dir runs/bitnet_r{R}_attn_lr1e4
python train_bitnet.py --rank {R} --target_modules gate_proj up_proj down_proj --output_dir runs/bitnet_r{R}_mlp_lr1e4

# Phase 4: LR sweep (2 runs)
python train_bitnet.py --rank {R} --target_modules {T} --learning_rate 5e-5 --output_dir runs/bitnet_r{R}_{T}_lr5e5
python train_bitnet.py --rank {R} --target_modules {T} --learning_rate 2e-4 --output_dir runs/bitnet_r{R}_{T}_lr2e4

# Phase 5: Multi-seed + Qwen (4 runs)
python train_bitnet.py --rank {R} --target_modules {T} --learning_rate {LR} --seed 42 --output_dir runs/bitnet_final_seed42
python train_bitnet.py --rank {R} --target_modules {T} --learning_rate {LR} --seed 123 --output_dir runs/bitnet_final_seed123
python train_bitnet.py --rank {R} --target_modules {T} --learning_rate {LR} --seed 456 --output_dir runs/bitnet_final_seed456
python train_qwen.py   --rank {R} --target_modules {T} --learning_rate {LR} --output_dir runs/qwen_4bit_matched

# Phase 6: Final evaluation (on dev)
python evaluate_spider.py --checkpoint_dir runs/{RUN}/final --model_type {TYPE} --eval_split dev

# Phase 6: Benchmarks
python benchmark_inference.py --model_type bitnet   --checkpoint_dir runs/bitnet_final_seed42/final
python benchmark_inference.py --model_type qwen_4bit --checkpoint_dir runs/qwen_4bit_matched/final

# Phase 7: Build results
python build_results.py --runs_dir runs --output_dir figures
```

---

## Phase 6.5: Final Validation — Top-2 Finalists on All 1400 Examples

> [!IMPORTANT]
> This phase eliminates the risk of picking the wrong winner from the 300-sample sweep.
> Run it **after all sweep evaluations (Phase 6) are done**, before Phase 7 (Analysis).

### Step 6.5.1: Identify the Top-2 finalists

In a **CPU notebook** that has your eval output dataset mounted:

```python
import subprocess, sys
SCRIPTS = "/kaggle/input/datasets/faizaanpochi/ablation-scripts"
sys.path.insert(0, SCRIPTS)

# Reads all eval/*/summary.json, prints ranked table + copy-paste eval commands
subprocess.run(
    [sys.executable, "-u", f"{SCRIPTS}/build_results.py",
     "--find_top2",
     "--eval_dir", "/kaggle/input/datasets/faizaanpochi/eval-results",
     "--runs_dir", "/kaggle/input/datasets/faizaanpochi/training-runs"],
    capture_output=False, text=True,
)
```

This prints a ranked table like:
```
  Rank  Run                                  EX%    EM%      n
-----------------------------------------------------------------
  1     bitnet_r16_all_lr1e4                55.3%  22.1%   300  ← TOP-2 FINALIST
  2     bitnet_r8_all_lr1e4                 52.7%  19.8%   300  ← TOP-2 FINALIST
  3     bitnet_r32_all_lr1e4                51.2%  18.9%   300
  4     bitnet_r4_all_lr1e4                 44.1%  15.2%   300
```

### Step 6.5.2: Run full evaluation on each finalist

Create **one dedicated GPU notebook per finalist**. The general form:

```python
import subprocess, sys, os

BASE    = "/kaggle/input/datasets/faizaanpochi"
SCRIPTS = f"{BASE}/ablation-scripts"
DATA    = f"{BASE}/ablation-data/data"
SPIDER  = "/kaggle/input/datasets/jeromeblanchet/yale-universitys-spider-10-nlp-dataset/spider/database"

# ← Replace with your actual top-2 run name; run each in a separate session
run_name   = "bitnet_r16_all_lr1e4"
checkpoint = f"{BASE}/{run_name.replace('_','-')}/runs/{run_name}/final"

env = os.environ.copy()
env["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run(
    [sys.executable, "-u", f"{SCRIPTS}/evaluate_spider.py",
     "--checkpoint_dir", checkpoint,
     "--model_type", "bitnet",
     "--data_dir", DATA,
     "--eval_split", "val",
     "--spider_db_dir", SPIDER,
     "--max_examples", "0",        # 0 = all 1400 examples
     "--max_new_tokens", "128",
     "--output_dir", f"/kaggle/working/final_eval/{run_name}"],
    capture_output=False, text=True, env=env,
)
```

> [!NOTE]
> With all 1400 examples, expect **~15 min JIT warmup** then **~25-30 min** generation ≈ **~40-45 min total** per finalist.

### Step 6.5.3: Declare the winner

After both full evals complete, the finalist with the higher full-1400 EX% is your **winning configuration** — this is the number that goes in your paper's main results table.

If they are within 1% of each other, use **parameter count** as the tiebreaker (prefer the smaller/simpler model).

---

## File Map

| File | Purpose |
|------|---------|
| [`config.py`](file:///e:/project/conferencepaper/ablation/config.py) | Experiment defaults & constants |
| [`prepare_spider.py`](file:///e:/project/conferencepaper/ablation/prepare_spider.py) | Spider data prep with 80/20 split |
| [`pilot.py`](file:///e:/project/conferencepaper/ablation/pilot.py) | Pre-sweep verification |
| [`train_bitnet.py`](file:///e:/project/conferencepaper/ablation/train_bitnet.py) | BitNet LoRA training (parameterized) |
| [`train_qwen.py`](file:///e:/project/conferencepaper/ablation/train_qwen.py) | Qwen 4-bit LoRA baseline |
| [`evaluate_spider.py`](file:///e:/project/conferencepaper/ablation/evaluate_spider.py) | EX/EM + component/difficulty analysis |
| [`benchmark_inference.py`](file:///e:/project/conferencepaper/ablation/benchmark_inference.py) | Standardized throughput benchmark |
| [`build_results.py`](file:///e:/project/conferencepaper/ablation/build_results.py) | CSVs + figures + LaTeX tables |
