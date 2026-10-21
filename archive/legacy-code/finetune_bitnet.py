"""
Fine-tune BitNet b1.58 2B4T with LoRA on AutoBitLinear layers.
Uses identical hyperparameters from training_config.py, with per-device batch
size reduced to 1 (compensated by higher gradient accumulation) due to BitNet's
larger memory footprint on T4 (~11.58 GB per micro-batch from verification).

Usage:
    python finetune_bitnet.py --data_dir /kaggle/working/data --output_dir /kaggle/working/checkpoints/bitnet-lora

Requires: torchao >= 0.16.0 (verified in Phase 0 Check 3)
"""

import argparse
import json
import os
import time
from datetime import datetime

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
try:
    from trl import DataCollatorForCompletionOnlyLM
except ImportError:
    try:
        from trl.trainer.utils import DataCollatorForCompletionOnlyLM
    except ImportError:
        DataCollatorForCompletionOnlyLM = None

import training_config as cfg


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

_BF16_REPO = "microsoft/bitnet-b1.58-2B-4T-bf16"  # BF16 weights for training


def load_model_and_tokenizer():
    """Load BitNet b1.58 2B4T in BF16 (training-compatible variant).

    Background:
        Neither the -bf16 repo nor the packed repo ship configuration_bitnet.py /
        modeling_bitnet.py as hub files — both repos contain only safetensors +
        tokenizer assets.  However, transformers >= 4.51 registers BitNetConfig
        and BitNetForCausalLM natively, so trust_remote_code is not needed at all
        with an up-to-date install.

    Strategy:
        1. snapshot_download the BF16 weights to a local directory (avoids
           the hub auto_map lookup on every from_pretrained call).
        2. Try loading WITHOUT trust_remote_code (works with transformers >= 4.51
           that has native BitNet support).
        3. Fall back to trust_remote_code=True for older transformers that may
           have BitNet registered via a different mechanism.
        4. If both fail, raise with a clear pip-upgrade instruction.
    """
    print(f"\nLoading BitNet b1.58 2B4T...")
    print(f"  Model ID: {cfg.BITNET_MODEL_ID}")

    # Download weights locally so we always load from a local path.
    # This sidesteps the hub auto_map lookup that triggers the missing-.py error.
    print("  Downloading BF16 weights (snapshot)...")
    local_model_dir = snapshot_download(_BF16_REPO)
    print(f"  Snapshot cached at: {local_model_dir}")

    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # --- Attempt 1: native transformers BitNet support (no remote code needed) ---
    try:
        print("  Trying native load (transformers >= 4.51 with built-in BitNet support)...")
        model = AutoModelForCausalLM.from_pretrained(local_model_dir, **load_kwargs)
        print("  Native load succeeded.")
    except (OSError, EnvironmentError, ValueError, ImportError) as e1:
        print(f"  Native load failed: {e1}")

        # --- Attempt 2: trust_remote_code for older transformers installs ---
        try:
            print("  Retrying with trust_remote_code=True ...")
            model = AutoModelForCausalLM.from_pretrained(
                local_model_dir, trust_remote_code=True, **load_kwargs
            )
            print("  trust_remote_code load succeeded.")
        except Exception as e2:
            raise RuntimeError(
                f"Could not load BitNet model with either method.\n"
                f"  Attempt 1 (native):            {e1}\n"
                f"  Attempt 2 (trust_remote_code): {e2}\n\n"
                "FIX: upgrade transformers to get native BitNet support:\n"
                "  !pip install -U transformers\n"
                "Then restart the kernel and rerun."
            ) from e2

    # Tokenizer (no custom code in tokenizer files — no trust_remote_code needed)
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir)

    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "right"  # required for training

    print(f"  Model loaded. Device map: {model.hf_device_map}")
    print(f"  Model memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return model, tokenizer


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(data_dir: str):
    """Load the preprocessed JSONL files as HuggingFace Datasets."""
    train_path = os.path.join(data_dir, "spider_train.jsonl")
    eval_path = os.path.join(data_dir, "spider_dev.jsonl")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"Eval data not found: {eval_path}")

    def load_jsonl(path):
        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
        return examples

    train_data = load_jsonl(train_path)
    eval_data = load_jsonl(eval_path)

    train_dataset = Dataset.from_list(train_data)
    eval_dataset = Dataset.from_list(eval_data)

    print(f"  Train examples: {len(train_dataset)}")
    print(f"  Eval examples:  {len(eval_dataset)}")

    return train_dataset, eval_dataset


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(data_dir: str, output_dir: str):
    """Run the full BitNet fine-tuning pipeline."""
    run_start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # BitNet-specific batch size (Hardcoded overrides for T4 OOM prevention)
    per_device_batch = 1
    grad_accum = cfg.BITNET_GRAD_ACCUM * cfg.BITNET_PER_DEVICE_BATCH

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()

    # Load data
    train_dataset, eval_dataset = load_data(data_dir)

    # LoRA configuration — identical to Qwen runs
    lora_config = LoraConfig(
        r=cfg.LORA_R,
        lora_alpha=cfg.LORA_ALPHA,
        lora_dropout=cfg.LORA_DROPOUT,
        bias=cfg.LORA_BIAS,
        task_type=TaskType.CAUSAL_LM,
        target_modules=cfg.LORA_TARGET_MODULES,
    )

    # Completion-only loss collator
    if DataCollatorForCompletionOnlyLM is not None:
        response_template_ids = tokenizer.encode(
            cfg.RESPONSE_TEMPLATE, add_special_tokens=False
        )
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template_ids,
            tokenizer=tokenizer,
        )
        print("  Using completion-only loss (DataCollatorForCompletionOnlyLM)")
    else:
        from transformers import DataCollatorForLanguageModeling
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        print("  [WARN] DataCollatorForCompletionOnlyLM unavailable — training on full sequence")

    # Manually tokenize datasets (bypasses all SFTTrainer tokenization bugs)
    print("  Tokenizing datasets...")
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=cfg.MAX_SEQ_LENGTH,
            padding=False,
        )
    
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=train_dataset.column_names)
    eval_dataset = eval_dataset.map(tokenize_fn, batched=True, remove_columns=eval_dataset.column_names)

    # Apply LoRA to model
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    # Avoid PyTorch 2.0 warnings about use_reentrant
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    
    model = get_peft_model(model, lora_config)

    # Build standard TrainingArguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.NUM_EPOCHS,
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=cfg.LEARNING_RATE,
        warmup_steps=50,  # replaced warmup_ratio to avoid TypeError in newer transformers
        lr_scheduler_type=cfg.LR_SCHEDULER,
        max_grad_norm=cfg.MAX_GRAD_NORM,
        weight_decay=cfg.WEIGHT_DECAY,
        logging_steps=cfg.LOGGING_STEPS,
        save_strategy=cfg.SAVE_STRATEGY,
        eval_strategy="epoch",
        bf16=True,
        fp16=False,
        optim=cfg.OPTIM,
        gradient_checkpointing=True,
        report_to="none",
        save_total_limit=2,
        load_best_model_at_end=False,
        dataloader_num_workers=2,
        remove_unused_columns=True, # safely removes any non-tensor columns
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Ensure tokenizer is attached for correct model saving
    trainer.tokenizer = tokenizer

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable parameters: {trainable_params:,} / {all_params:,} "
          f"({trainable_params / all_params * 100:.4f}%)")

    # Train
    print(f"\n{'='*60}")
    print(f"Starting training: BitNet b1.58 2B4T")
    print(f"  Epochs: {cfg.NUM_EPOCHS}")
    print(f"  Effective batch size: {per_device_batch} × {grad_accum} × {torch.cuda.device_count()} = "
          f"{per_device_batch * grad_accum * torch.cuda.device_count()}")
    print(f"  Learning rate: {cfg.LEARNING_RATE}")
    print(f"  LoRA rank: {cfg.LORA_R}")
    print(f"  Gradient checkpointing: True")
    print(f"  NOTE: batch_size=1, grad_accum={grad_accum} (BitNet memory constraint)")
    print(f"{'='*60}\n")

    train_result = trainer.train()

    # Save final model
    final_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n  Model saved to {final_dir}")

    # Log training metrics
    run_time = time.time() - run_start
    metrics = {
        "model": cfg.BITNET_MODEL_ID,
        "precision": "1.58-bit (ternary, BF16 master weights)",
        "lora_r": cfg.LORA_R,
        "lora_alpha": cfg.LORA_ALPHA,
        "epochs": cfg.NUM_EPOCHS,
        "learning_rate": cfg.LEARNING_RATE,
        "effective_batch_size": per_device_batch * grad_accum * torch.cuda.device_count(),
        "max_seq_length": cfg.MAX_SEQ_LENGTH,
        "gradient_checkpointing": True,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_pct": round(trainable_params / all_params * 100, 4),
        "train_loss": train_result.training_loss,
        "train_runtime_sec": train_result.metrics.get("train_runtime", 0),
        "total_runtime_sec": round(run_time, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "timestamp": datetime.now().isoformat(),
    }

    metrics_path = os.path.join(output_dir, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to {metrics_path}")

    print(f"\n{'='*60}")
    print(f"Training complete: BitNet b1.58 2B4T")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print(f"  Runtime: {run_time / 60:.1f} minutes")
    print(f"  Peak GPU memory: {metrics['peak_gpu_memory_gb']} GB")
    print(f"{'='*60}")

    return metrics


# ---------------------------------------------------------------------------
# Quick Inference Sanity Check
# ---------------------------------------------------------------------------

def sanity_check(output_dir: str, data_dir: str, n: int = 3):
    """Generate SQL for a few examples to verify the model learned something."""
    print(f"\n{'='*60}")
    print(f"Sanity check: generating {n} examples...")
    print(f"{'='*60}")

    from peft import PeftModel

    model, tokenizer = load_model_and_tokenizer()
    final_dir = os.path.join(output_dir, "final")
    model = PeftModel.from_pretrained(model, final_dir)
    model.eval()

    tokenizer.padding_side = "left"  # for generation

    dev_path = os.path.join(data_dir, "spider_dev.jsonl")
    examples = []
    with open(dev_path, "r") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            examples.append(json.loads(line))

    for i, ex in enumerate(examples):
        prompt = ex["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=cfg.MAX_SEQ_LENGTH).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        print(f"\n--- Example {i+1} ---")
        print(f"  Gold SQL: {ex['gold_sql'][:100]}")
        print(f"  Pred SQL: {generated[:100]}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune BitNet b1.58 2B4T with LoRA"
    )
    parser.add_argument(
        "--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR,
        help="Directory containing preprocessed JSONL data files",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--sanity_check", action="store_true",
        help="Run a quick inference sanity check after training",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(cfg.DEFAULT_OUTPUT_DIR, "bitnet-2b-lora")

    metrics = train(args.data_dir, args.output_dir)

    if args.sanity_check:
        sanity_check(args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
