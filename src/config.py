"""
Configuration defaults for BitNet LoRA ablation study.

All parameters here are DEFAULTS that can be overridden via CLI arguments.
This is deliberately different from the old training_config.py which hard-coded
values — the ablation study needs every hyperparameter to be sweepable.

Baseline LR rationale:
    - QLoRA paper (Dettmers et al., 2023): 2e-4 default
    - Original LoRA paper (Hu et al., 2021): 1e-4 to 3e-4
    - BitNet has ternary weights with potentially noisier gradients through
      the quantization function, suggesting a slightly lower LR.
    - We use 1e-4 as the conservative baseline, with sweep testing 5e-5, 1e-4, 2e-4.
"""

# =============================================================================
# Model Identifiers
# =============================================================================
BITNET_MODEL_ID = "microsoft/bitnet-b1.58-2B-4T-bf16"
QWEN_MODEL_ID = "Qwen/Qwen2.5-3B"

# =============================================================================
# LoRA Defaults
# =============================================================================
DEFAULT_RANK = 8
DEFAULT_ALPHA_MULTIPLIER = 2      # alpha = 2 * rank
DEFAULT_DROPOUT = 0.05
DEFAULT_BIAS = "none"

# Target module groups
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]
ALL_MODULES = ATTENTION_MODULES + MLP_MODULES

# =============================================================================
# Training Defaults
# =============================================================================
DEFAULT_LR = 1e-4                 # Conservative for ternary weights (see docstring)
DEFAULT_OPTIMIZER = "adamw_torch"
DEFAULT_SCHEDULER = "cosine"
DEFAULT_WARMUP_STEPS = 50
DEFAULT_MAX_SEQ_LENGTH = 2048     # BitNet max context = 4096, we use half
DEFAULT_NUM_EPOCHS = 3            # v1 paper's published recipe; per-epoch val-EX
                                 # gives the convergence curve the ISCMI
                                 # reviewer asked for (E17 H4). ~2 GPU-h/run
                                 # on L4 — well within budget.
DEFAULT_SEED = 42
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_WEIGHT_DECAY = 0.01

# Batch size — constrained by L4 24GB VRAM (Colab target, findings-v2 §1)
# BitNet BF16: ~11.58 GB per micro-batch → must use batch=1
BITNET_MICRO_BATCH = 1
BITNET_GRAD_ACCUM = 8             # × 1 GPU = effective batch 8

# Qwen 4-bit: more comfortable on L4
QWEN_MICRO_BATCH = 2
QWEN_GRAD_ACCUM = 4              # × 1 GPU = effective batch 8

# =============================================================================
# Data Splits
# =============================================================================
VALIDATION_RATIO = 0.20           # 80/20 train/val split
VALIDATION_SEED = 42              # Fixed permanently — never change
SPLIT_STRATIFY = True             # Stratify by db_id if possible

# =============================================================================
# Prompt Template (identical for both models)
# =============================================================================
PROMPT_TEMPLATE = """### Task: Generate SQL query for the given question.

### Database Schema:
{schema}

### Question:
{question}

### SQL:
"""

RESPONSE_TEMPLATE = "\n### SQL:\n"

# =============================================================================
# Inference / Evaluation
# =============================================================================
DEFAULT_MAX_NEW_TOKENS = 256
WARMUP_EXAMPLES = 3
BENCHMARK_N = 200                 # Number of examples for speed benchmarks

# =============================================================================
# Kaggle Paths
# =============================================================================
DEFAULT_SPIDER_DIR = "/kaggle/input/spider"
DEFAULT_DATA_DIR = "/kaggle/working/data"
DEFAULT_OUTPUT_DIR = "/kaggle/working/runs"
DEFAULT_RESULTS_DIR = "/kaggle/working/results"
DEFAULT_FIGURES_DIR = "/kaggle/working/figures"
DEFAULT_BITNET_DIR = "/kaggle/working/BitNet"

# =============================================================================
# Sweep Configurations (for reference / run_sweep.sh)
# =============================================================================
RANK_SWEEP = [4, 8, 16, 32]

TARGET_SWEEP = {
    "attention": ATTENTION_MODULES,
    "mlp": MLP_MODULES,
    "all": ALL_MODULES,
}

LR_SWEEP_MULTIPLIERS = [0.5, 1.0, 2.0]  # Applied to DEFAULT_LR

MULTI_SEED = [42, 123, 456]

# =============================================================================
# Logging
# =============================================================================
LOGGING_STEPS = 10
# E24: checkpoint every 100 optimizer steps (~11 min at 6.3 s/step on L4)
# instead of only at epoch end. Colab reclaimed the runtime mid-epoch and
# cost 11 min of training because no checkpoint existed yet.
SAVE_STRATEGY = "steps"
SAVE_STEPS = 100
SAVE_TOTAL_LIMIT = 3

# =============================================================================
# Metrics Schema (every run must record these)
# =============================================================================
METRICS_FIELDS = [
    "run_id", "model", "model_revision", "dataset", "split", "seed",
    "rank", "target_modules", "alpha", "dropout", "learning_rate",
    "batch_size", "grad_accum", "max_seq_len", "num_epochs", "steps",
    "trainable_params", "trainable_pct", "total_params",
    "final_train_loss", "final_val_loss",
    "execution_accuracy", "exact_match",
    "training_time_sec", "peak_gpu_mem_gb", "adapter_size_mb",
    "environment",
]

# =============================================================================
# V2 — Experimental backbone (spec §5, design doc 2026-10-21)
# =============================================================================

# Multi-seed finalists: spec §5.2 — mean±std + significance tests
SEEDS = [42, 123, 456]

# Fixed hyperparameter-selection sample: spec §5.1 — 100 examples, stratified,
# seed-locked ONCE and never regenerated (indices recorded in manifest).
VAL_SAMPLE_SIZE = 100
VAL_SAMPLE_SEED = 42          # NEVER change — comparability across all runs

# Spider official dev set size (verified at data-prep time; see runbooks)
FULL_DEV_SIZE = 1034

# Engines for eval/benchmark (spec §6)
ENGINES = ["eager", "compile"]

# V2 metrics record — superset of v1 METRICS_FIELDS (spec §11)
V2_METRICS_FIELDS = METRICS_FIELDS + [
    "engine", "energy_j_per_prompt", "adapter_format",
    "checkpoint_epoch", "val_ex_history",
]
