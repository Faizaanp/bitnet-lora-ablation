"""
Shared configuration for NL2SQL Efficiency Benchmarking.
All hyperparameters that MUST remain identical across the four model configurations
to ensure the only variable is base-model weight precision.
"""

# =============================================================================
# LoRA Configuration (identical across all 4 models)
# =============================================================================
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"

# Target modules — same projection names for both Qwen and BitNet
# (BitNet uses AutoBitLinear instead of nn.Linear, but the projection names match)
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# =============================================================================
# Training Hyperparameters (identical across all 4 models)
# =============================================================================
NUM_EPOCHS = 1
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
LR_SCHEDULER = "cosine"
MAX_GRAD_NORM = 1.0
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
SAVE_STRATEGY = "epoch"
OPTIM = "adamw_torch"

# Effective batch size = per_device_batch * gradient_accumulation * num_gpus
# Default: 2 * 4 * 2 = 16 (for Qwen), BitNet overrides per_device to 1
EFFECTIVE_BATCH_SIZE = 16

# Qwen defaults (comfortable on T4)
QWEN_PER_DEVICE_BATCH = 2
QWEN_GRAD_ACCUM = 4  # 2 * 4 * 2 GPUs = 16

# BitNet overrides (tighter memory: ~11.58 GB baseline from verification)
BITNET_PER_DEVICE_BATCH = 1
BITNET_GRAD_ACCUM = 8  # 1 * 8 * 2 GPUs = 16

# =============================================================================
# Sequence Length
# =============================================================================
MAX_SEQ_LENGTH = 2048

# =============================================================================
# Prompt Template
# =============================================================================
PROMPT_TEMPLATE = """### Task: Generate SQL query for the given question.

### Database Schema:
{schema}

{evidence_section}### Question:
{question}

### SQL:
"""

# Template with evidence (for BIRD examples that include external knowledge)
EVIDENCE_TEMPLATE = """### Evidence:
{evidence}

"""

# Used by DataCollatorForCompletionOnlyLM to mask prompt tokens from loss
RESPONSE_TEMPLATE = "\n### SQL:\n"

# =============================================================================
# Model Identifiers
# =============================================================================
QWEN_MODEL_ID = "Qwen/Qwen2.5-3B"
BITNET_MODEL_ID = "microsoft/bitnet-b1.58-2B-4T-bf16"

# =============================================================================
# Kaggle Default Paths
# =============================================================================
DEFAULT_SPIDER_DIR = "/kaggle/input/spider"
DEFAULT_BIRD_DIR = "/kaggle/input/bird-bench"
DEFAULT_OUTPUT_DIR = "/kaggle/working/output"
DEFAULT_DATA_DIR = "/kaggle/working/data"
DEFAULT_RESULTS_DIR = "/kaggle/working/results"
DEFAULT_FIGURES_DIR = "/kaggle/working/figures"
DEFAULT_BITNET_DIR = "/kaggle/working/BitNet"

# =============================================================================
# Benchmarking
# =============================================================================
# Number of examples to use for speed benchmarking via bitnet.cpp
# (full dev set used for accuracy; subset for per-example timing to avoid
# model-reload overhead per subprocess invocation)
BITNET_SPEED_BENCHMARK_N = 200

# Max tokens to generate during inference
MAX_NEW_TOKENS = 256

# Number of warmup examples before timing (excluded from metrics)
WARMUP_EXAMPLES = 3

