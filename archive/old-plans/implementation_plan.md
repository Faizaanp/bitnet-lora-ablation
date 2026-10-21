# Efficiency Benchmarking of 1.58-bit vs. Quantized and Full-Precision SLMs for NL2SQL — Implementation Plan

## Background

All infrastructure verification is complete (Phase 0). The project now needs concrete, executable code for dataset preparation, fine-tuning, benchmarking, and analysis. This plan covers the full implementation from the verified checkpoint to paper-ready results.

**Compute:** 2× Tesla T4 (Kaggle, 16 GB each, no NVLink)  
**Models:** BitNet b1.58 2B4T, Qwen2.5-3B at 4-bit/8-bit/BF16  
**Datasets:** BIRD, Spider  
**Timeline:** ~4 weeks to draft

---

## User Review Required

> [!IMPORTANT]
> **Hyperparameter choices** — The LoRA rank, learning rate, batch size, and epoch count proposed below are starting-point defaults. You should confirm these align with what you want, or specify values you prefer, before we begin fine-tuning runs.

> [!IMPORTANT]
> **Evaluation protocol** — The plan uses **Execution Match (EX)** as the primary accuracy metric (execute generated SQL against the database, compare result sets to gold). **Exact Match** is included as a secondary metric. Confirm this is what you want, or if you'd like to use only one.

> [!IMPORTANT]
> **LoRA merge before bitnet.cpp export** — For BitNet, the fine-tuned LoRA adapter must be merged back into the base model weights before converting to the packed GGUF format for bitnet.cpp inference. This is a non-trivial step for ternary weights. Confirm you're comfortable with this approach (merge → requantize → export), or if you want to explore serving the adapter separately.

> [!WARNING]
> **Model size mismatch** — BitNet is 2B params, Qwen is 3B. This is an inherent limitation already noted in the paper plan, but reviewers will raise it. The plan includes explicit language for the paper's limitations section. Just confirming you're proceeding with this known caveat.

---

## Open Questions

> [!IMPORTANT]
> **Q1: Max sequence length** — Long BIRD schemas can exceed 2048 tokens after serialization. What max sequence length do you want to train with? Candidates:
> - **1024** — safest for T4 memory, may truncate some complex schemas
> - **2048** — covers most schemas, tight on memory for BF16 Qwen
> - **Dynamic** — pad to longest in batch, cap at 2048
>
> This directly affects memory budgeting and whether gradient checkpointing is needed.

> [!IMPORTANT]
> **Q2: Schema serialization format** — Two common approaches:
> - **Pipe-delimited flat format**: `Table: users | Columns: id (INT, PK), name (VARCHAR), email (VARCHAR) | FK: orders.user_id → users.id`
> - **CREATE TABLE DDL format**: actual SQL DDL statements as schema representation
>
> DDL format is more natural for SQL generation but longer. Which do you prefer?

> [!IMPORTANT]
> **Q3: Kaggle notebook structure** — Do you want:
> - **One notebook per phase** (dataset prep, fine-tuning, benchmarking, analysis) — cleaner separation, easier to rerun individual phases
> - **One notebook per model** — each notebook does fine-tuning + benchmarking for a single model config
> - **Standalone `.py` scripts** — called from a master notebook
>
> This affects how we structure the code files.

> [!IMPORTANT]
> **Q4: BIRD evaluation** — BIRD's official evaluation uses **execution accuracy with values (EX)** and has a separate **Valid Efficiency Score (VES)**. Do you want to include VES, or just EX/EM?

---

## Proposed Changes

The implementation is organized into 5 phases, each producing concrete deliverables. All code is designed for the Kaggle 2×T4 environment.

---

### Phase 1: Dataset Preparation

#### [NEW] `data_preparation.py`

**Purpose:** Download, parse, and preprocess Spider and BIRD into a unified training format.

**Spider handling:**
- Download from the official Spider repository (or use the copy on Hugging Face `spider` dataset)
- Parse `tables.json` for schema metadata (table names, column names, column types, primary keys, foreign keys)
- Parse `train_spider.json` and `dev.json` for NL question → SQL pairs
- Each example links to a database via `db_id`

**BIRD handling:**
- Download from the BIRD-SQL benchmark (Hugging Face `DAMO-NLP-SG/bird` or official link)
- Parse `train.json` and `dev.json` — similar structure but includes `evidence` field (external knowledge hints)
- Parse database schemas from the provided SQLite databases + `tables.json`

**Unified prompt format (applied identically across all 4 models):**
```
### Task: Generate SQL query for the given question.

### Database Schema:
{serialized_schema}

### Question:
{natural_language_question}

### SQL:
{target_sql}
```

**Schema serialization** (one function, used everywhere):
```python
def serialize_schema(db_id, tables_json) -> str:
    """
    For each table in the database:
      Table: {table_name}
      Columns: {col1} ({type1}), {col2} ({type2}), ...
      Primary Key: {pk_col}

    Foreign Keys:
      {table1}.{col1} = {table2}.{col2}
    """
```

**Output format:** Save as JSONL files:
- `spider_train.jsonl`, `spider_dev.jsonl`
- `bird_train.jsonl`, `bird_dev.jsonl`

Each line: `{"prompt": "...", "completion": "...", "db_id": "...", "gold_sql": "...", "dataset": "spider|bird"}`

**Data statistics to log:**
- Number of train/dev examples per dataset
- Token length distribution (prompt + completion) using the Qwen tokenizer
- Number of examples truncated at the chosen max sequence length

---

### Phase 2: Fine-Tuning — Shared Infrastructure

#### [NEW] `training_config.py`

**Purpose:** Centralized configuration to guarantee identical hyperparameters across all four runs.

```python
# LoRA configuration — identical across all 4 models
LORA_CONFIG = {
    "r": 16,                    # LoRA rank
    "lora_alpha": 32,           # scaling factor
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

# Training arguments — identical across all 4 models
TRAINING_ARGS = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,     # adjust per model memory
    "gradient_accumulation_steps": 8,      # effective batch = 16
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "logging_steps": 10,
    "save_strategy": "epoch",
    "fp16": False,                         # use bf16 on T4
    "bf16": True,
    "optim": "adamw_torch",
    "max_grad_norm": 1.0,
    "report_to": "none",                   # or "wandb" if you set it up
}

MAX_SEQ_LENGTH = 2048  # pending your answer to Q1
```

#### [NEW] `lora_targets.py`

**Purpose:** Map each model to its correct LoRA target modules.

```python
LORA_TARGETS = {
    "bitnet": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    # These are the AutoBitLinear layers confirmed working in Check 3
    
    "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    # Standard attention + MLP projections
}
```

---

### Phase 2a: Fine-Tuning — Qwen2.5-3B (4-bit, 8-bit, BF16)

#### [NEW] `finetune_qwen.py`

**Purpose:** Fine-tune Qwen2.5-3B at three precision levels. Run order: 4-bit → 8-bit → BF16.

**Key implementation details:**

```python
# Model loading per precision
if precision == "4bit":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
elif precision == "8bit":
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
elif precision == "bf16":
    bnb_config = None  # load in full bf16

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B",
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",           # spread across 2× T4
    attn_implementation="eager", # flash_attn not available on T4
)
```

**Memory budget estimates (per T4, approximate):**
| Config | Base model | + LoRA adapters | + Optimizer states | Training viable? |
|--------|-----------|----------------|-------------------|-----------------|
| 4-bit  | ~2 GB     | +0.05 GB       | +0.2 GB           | ✅ Comfortable   |
| 8-bit  | ~3.5 GB   | +0.05 GB       | +0.2 GB           | ✅ Comfortable   |
| BF16   | ~6.5 GB   | +0.05 GB       | +0.2 GB           | ✅ With grad accum, may need gradient checkpointing |

**Training loop:** Uses HuggingFace `SFTTrainer` from `trl`:
```python
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=lora_config,
    max_seq_length=MAX_SEQ_LENGTH,
    args=training_args,
    dataset_text_field="text",  # or formatting_func
)
trainer.train()
trainer.save_model(f"checkpoints/qwen-3b-{precision}-lora")
```

**Per-run logging (saved to JSON):**
- Training loss per step
- Eval loss per epoch
- Wall-clock time per epoch
- Peak GPU memory (via `torch.cuda.max_memory_allocated()`)

---

### Phase 2b: Fine-Tuning — BitNet b1.58 2B4T

#### [NEW] `finetune_bitnet.py`

**Purpose:** Fine-tune BitNet with LoRA on `AutoBitLinear` layers.

**Key differences from Qwen fine-tuning:**
1. Model loads from `microsoft/bitnet-b1.58-2B-4T-bf16` (the BF16 training-compatible variant)
2. LoRA targets are the same projection names but the underlying layer class is `AutoBitLinear`, not `nn.Linear` — confirmed working in Check 3
3. Memory baseline: ~11.58 GB for a single micro-batch step (from Check 2) → likely needs `gradient_checkpointing=True` and `per_device_train_batch_size=1` with higher `gradient_accumulation_steps`

```python
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/bitnet-b1.58-2B-4T-bf16",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,  # required for BitNet custom layers
)
# Requires torchao >= 0.16.0 (verified in Check 3)
```

**BitNet-specific training adjustments:**
```python
BITNET_TRAINING_OVERRIDES = {
    "per_device_train_batch_size": 1,       # tighter memory
    "gradient_accumulation_steps": 16,       # keep effective batch = 16
    "gradient_checkpointing": True,          # may be needed given 11.58GB baseline
}
```

**Output:** `checkpoints/bitnet-2b-lora/` — LoRA adapter weights only (base model weights unchanged)

---

### Phase 3a: Benchmarking — Qwen Variants (Transformers Inference)

#### [NEW] `benchmark_qwen.py`

**Purpose:** Measure inference efficiency for all three Qwen precision configs.

**Workflow per model:**
1. Load base model at target precision
2. Load and merge LoRA adapter
3. Run inference on the full dev set (Spider + BIRD)
4. Measure metrics per example

**Metrics collection:**
```python
import time
import torch

def benchmark_single(model, tokenizer, prompt, max_new_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    
    # Time to first token
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
        )
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0
    
    # Full generation
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    
    generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    peak_memory = torch.cuda.max_memory_allocated() / (1024**3)  # GB
    
    return {
        "ttft": ttft,
        "total_time": total_time,
        "tokens_generated": generated_tokens,
        "tokens_per_sec": generated_tokens / total_time if total_time > 0 else 0,
        "peak_memory_gb": peak_memory,
        "generated_sql": tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True),
    }
```

**Output:** `results/qwen_{precision}_benchmark.jsonl` — one line per dev example with all metrics + generated SQL.

---

### Phase 3b: Benchmarking — BitNet (bitnet.cpp Inference)

#### [NEW] `benchmark_bitnet.py`

**Purpose:** Measure BitNet inference through the optimized bitnet.cpp engine.

**Pre-benchmark steps (scripted):**
1. **Merge LoRA adapter into base model:**
   ```python
   from peft import PeftModel
   base = AutoModelForCausalLM.from_pretrained(
       "microsoft/bitnet-b1.58-2B-4T-bf16",
       torch_dtype=torch.bfloat16,
       trust_remote_code=True,
   )
   model = PeftModel.from_pretrained(base, "checkpoints/bitnet-2b-lora")
   merged = model.merge_and_unload()
   merged.save_pretrained("checkpoints/bitnet-2b-merged")
   ```

2. **Convert merged model to packed 1.58-bit GGUF:**
   ```bash
   cd /kaggle/working/BitNet
   python setup_env.py -md checkpoints/bitnet-2b-merged -q i2_s
   ```

3. **Run inference via llama-cli with timing:**
   ```python
   import subprocess
   import json
   import time
   
   def benchmark_bitnet_single(prompt, model_path, llama_cli_path, max_tokens=256):
       cmd = [
           llama_cli_path,
           "-m", model_path,
           "-p", prompt,
           "-n", str(max_tokens),
           "--no-display-prompt",
           "-ngl", "0",      # CPU inference for BitNet
           "--log-disable",
       ]
       
       t0 = time.perf_counter()
       result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
       total_time = time.perf_counter() - t0
       
       # Parse llama.cpp timing stats from stderr
       # llama.cpp prints: "llama_print_timings: ... tokens per second"
       stats = parse_llama_timings(result.stderr)
       
       return {
           "generated_sql": result.stdout.strip(),
           "total_time": total_time,
           "prompt_tokens_per_sec": stats.get("prompt_t/s"),
           "generation_tokens_per_sec": stats.get("gen_t/s"),
           "tokens_generated": stats.get("n_gen"),
       }
   ```

> [!NOTE]
> BitNet via bitnet.cpp runs on **CPU**, not GPU — that's by design (the efficiency gains are in the ternary-weight kernel, which is CPU-optimized). Memory measurement uses RSS/process memory, not GPU memory. This is a key distinction to highlight in the paper.

**Output:** `results/bitnet_benchmark.jsonl`

---

### Phase 3c: Accuracy Evaluation

#### [NEW] `evaluate_accuracy.py`

**Purpose:** Compute Execution Match and Exact Match for all generated SQL.

**Execution Match (EX):**
```python
import sqlite3

def execution_match(predicted_sql, gold_sql, db_path):
    """Execute both queries against the database, compare result sets."""
    try:
        conn = sqlite3.connect(db_path)
        pred_result = set(conn.execute(predicted_sql).fetchall())
        gold_result = set(conn.execute(gold_sql).fetchall())
        conn.close()
        return pred_result == gold_result
    except Exception:
        return False  # invalid SQL counts as wrong
```

**Exact Match (EM):**
```python
def exact_match(predicted_sql, gold_sql):
    """Normalize and compare SQL strings."""
    return normalize_sql(predicted_sql) == normalize_sql(gold_sql)

def normalize_sql(sql):
    """Lowercase, collapse whitespace, strip trailing semicolons, sort conditions."""
    sql = sql.lower().strip().rstrip(";")
    sql = " ".join(sql.split())
    return sql
```

**Output:** `results/accuracy_summary.json` — per model, per dataset, EX and EM scores.

---

### Phase 4: Analysis & Visualization

#### [NEW] `analysis.py`

**Purpose:** Generate all tables and figures for the paper.

**Core results table (Table 1 in paper):**

| Model | Precision | Spider EX | Spider EM | BIRD EX | BIRD EM | Peak Memory (GB) | TTFT (ms) | Throughput (tok/s) |
|-------|-----------|-----------|-----------|---------|---------|-------------------|-----------|--------------------|
| BitNet b1.58 2B4T | 1.58-bit | — | — | — | — | — | — | — |
| Qwen2.5-3B | 4-bit | — | — | — | — | — | — | — |
| Qwen2.5-3B | 8-bit | — | — | — | — | — | — | — |
| Qwen2.5-3B | BF16 | — | — | — | — | — | — | — |

**Figures to generate:**
1. **Accuracy vs. Memory scatter plot** — X: peak memory, Y: EX score, one point per model, colored by precision type
2. **Accuracy vs. Latency scatter plot** — same layout, X: avg generation time
3. **Bar chart: Throughput comparison** — grouped bars (prompt processing vs generation) per model
4. **Training loss curves** — overlaid for all 4 models (line per model, shared X axis = steps)

**Statistical reporting:**
- Mean ± std for latency and throughput across all dev examples
- Per-difficulty-level breakdown for BIRD (BIRD provides difficulty labels: simple/moderate/challenging)

---

### Phase 5: Paper Writing Support

#### [NEW] `paper_tables.py`

**Purpose:** Auto-generate LaTeX tables and figures from results JSON files, ready to paste into the IEEE template.

```python
def generate_latex_results_table(results_json_path) -> str:
    """Generate the main results table in LaTeX tabular format."""
    ...

def generate_latex_tradeoff_figure(results_json_path, output_path) -> None:
    """Generate accuracy-vs-efficiency scatter plot, save as PDF for includegraphics."""
    ...
```

---

## File Structure Summary

```
conferencepaper/
├── data_preparation.py          # Phase 1: download + preprocess Spider/BIRD
├── training_config.py           # Phase 2: shared hyperparameters
├── lora_targets.py              # Phase 2: LoRA target modules per model
├── finetune_qwen.py             # Phase 2a: Qwen fine-tuning (3 precision levels)
├── finetune_bitnet.py           # Phase 2b: BitNet fine-tuning
├── benchmark_qwen.py            # Phase 3a: Qwen inference benchmarking
├── benchmark_bitnet.py          # Phase 3b: BitNet inference benchmarking
├── evaluate_accuracy.py         # Phase 3c: EX/EM evaluation
├── analysis.py                  # Phase 4: tables + figures
├── paper_tables.py              # Phase 5: LaTeX output
├── data/
│   ├── spider_train.jsonl
│   ├── spider_dev.jsonl
│   ├── bird_train.jsonl
│   └── bird_dev.jsonl
├── checkpoints/
│   ├── qwen-3b-4bit-lora/
│   ├── qwen-3b-8bit-lora/
│   ├── qwen-3b-bf16-lora/
│   ├── bitnet-2b-lora/
│   └── bitnet-2b-merged/
├── results/
│   ├── qwen_4bit_benchmark.jsonl
│   ├── qwen_8bit_benchmark.jsonl
│   ├── qwen_bf16_benchmark.jsonl
│   ├── bitnet_benchmark.jsonl
│   └── accuracy_summary.json
├── figures/
│   ├── accuracy_vs_memory.pdf
│   ├── accuracy_vs_latency.pdf
│   ├── throughput_comparison.pdf
│   └── training_loss_curves.pdf
├── nl2sql_efficiency_paper_plan.md   # existing
└── conv.text                         # existing
```

---

## Verification Plan

### Automated Tests

**Phase 1 verification:**
```bash
# Confirm data files exist and have expected counts
python -c "
import json
for f in ['data/spider_train.jsonl', 'data/spider_dev.jsonl', 'data/bird_train.jsonl', 'data/bird_dev.jsonl']:
    count = sum(1 for _ in open(f))
    print(f'{f}: {count} examples')
"
```
- Spider: ~7,000 train / ~1,034 dev expected
- BIRD: ~9,428 train / ~1,534 dev expected

**Phase 2 verification (per model):**
- Training completes without OOM or NaN loss
- Final training loss < 1.0 (sanity check — not a hard threshold)
- LoRA adapter checkpoint is saved and loadable
- Quick inference on 5 examples produces syntactically valid SQL

**Phase 3 verification:**
- All dev examples produce a generated SQL string (no crashes)
- Execution Match scores are > 0% (sanity — the model learned something)
- Timing measurements are non-zero and consistent across runs (run 3 warmup examples first, then measure)
- BitNet throughput numbers are in the ballpark of the 42.9/11.2 t/s baseline from verification

### Manual Verification

- Review a random sample of 20 generated SQL queries per model for qualitative sanity
- Spot-check that the prompt format fed to each model is identical (print 3 examples per model and visually compare)
- Verify the paper's tables match the raw result JSONs (no copy-paste errors)
- Run the accuracy evaluation twice to confirm determinism (greedy decoding → should be identical)

---

## Execution Order

| Step | Script | Estimated Time | Dependencies |
|------|--------|---------------|--------------|
| 1 | `data_preparation.py` | 15-30 min (download + parse) | None |
| 2 | `finetune_qwen.py --precision 4bit` | ~2-4 hours | Step 1 |
| 3 | `finetune_qwen.py --precision 8bit` | ~3-5 hours | Step 1 |
| 4 | `finetune_qwen.py --precision bf16` | ~4-6 hours | Step 1 |
| 5 | `finetune_bitnet.py` | ~5-8 hours | Step 1 |
| 6 | `benchmark_qwen.py` (all 3) | ~1-2 hours total | Steps 2-4 |
| 7 | `benchmark_bitnet.py` | ~1-2 hours | Step 5 |
| 8 | `evaluate_accuracy.py` | ~30 min | Steps 6-7 |
| 9 | `analysis.py` + `paper_tables.py` | ~15 min | Step 8 |

> [!TIP]
> Steps 2-5 can be interleaved on Kaggle — start 4-bit Qwen first (fastest feedback loop), validate the pipeline works end-to-end, then queue the others. Each fine-tuning run is an independent Kaggle session.
