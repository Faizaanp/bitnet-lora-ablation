"""
Parameterized BitNet LoRA training for the ablation study.

Every hyperparameter is a CLI argument, enabling the rank/layer/LR sweep
without modifying source code between runs.

Usage:
    # Baseline (r=8, all modules, LR=1e-4)
    python train_bitnet.py --output_dir runs/bitnet_r8_all_lr1e4

    # Rank sweep
    python train_bitnet.py --rank 4  --output_dir runs/bitnet_r4_all_lr1e4
    python train_bitnet.py --rank 16 --output_dir runs/bitnet_r16_all_lr1e4
    python train_bitnet.py --rank 32 --output_dir runs/bitnet_r32_all_lr1e4

    # Layer sweep (using best rank)
    python train_bitnet.py --rank 8 --target_modules q_proj k_proj v_proj o_proj \\
        --output_dir runs/bitnet_r8_attn_lr1e4
    python train_bitnet.py --rank 8 --target_modules gate_proj up_proj down_proj \\
        --output_dir runs/bitnet_r8_mlp_lr1e4

    # LR sweep
    python train_bitnet.py --learning_rate 5e-5 --output_dir runs/bitnet_r8_all_lr5e5
    python train_bitnet.py --learning_rate 2e-4 --output_dir runs/bitnet_r8_all_lr2e4

Outputs:
    {output_dir}/
    ├── final/              — LoRA adapter + tokenizer
    ├── metrics.json        — standardized experiment record
    ├── loss_history.json   — per-step loss curve
    └── run_config.json     — full CLI config for reproducibility
"""

import argparse
import hashlib
import json
import os
import sys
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
from peft_torchao_guard import apply_guard as _apply_peft_torchao_guard

_apply_peft_torchao_guard()   # findings-v2 E11: peft 0.21 hard-raises on Colab's torchao 0.10

try:
    from trl import DataCollatorForCompletionOnlyLM
except ImportError:
    try:
        from trl.trainer.utils import DataCollatorForCompletionOnlyLM
    except ImportError:
        DataCollatorForCompletionOnlyLM = None

import config as cfg

from completion_collator import CompletionOnlyCollator, verify_template_matches
from train_callbacks import EpochEXCallback, build_sample


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def get_environment_info():
    """Collect version info for the metrics record."""
    import transformers
    import peft
    env = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda or "N/A",
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }
    try:
        import torchao
        env["torchao"] = torchao.__version__
    except ImportError:
        env["torchao"] = "not installed"
    try:
        import bitsandbytes
        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = "not installed"
    return env


def generate_run_id(args):
    """Create a unique run ID from the config hash."""
    config_str = json.dumps(vars(args), sort_keys=True, default=str)
    short_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"bitnet_{timestamp}_{short_hash}"


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer():
    """Load BitNet b1.58 2B4T in BF16."""
    print(f"\nLoading BitNet b1.58 2B4T...")
    print(f"  Model ID: {cfg.BITNET_MODEL_ID}")

    local_dir = snapshot_download(cfg.BITNET_MODEL_ID)
    print(f"  Snapshot at: {local_dir}")

    load_kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")

    try:
        print("  Trying native load (transformers >= 4.51)...")
        model = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs)
        print("  ✅ Native load succeeded")
    except (OSError, EnvironmentError, ValueError, ImportError) as e1:
        print(f"  Native load failed: {e1}")
        try:
            print("  Retrying with trust_remote_code=True...")
            model = AutoModelForCausalLM.from_pretrained(
                local_dir, trust_remote_code=True, **load_kwargs
            )
            print("  ✅ trust_remote_code load succeeded")
        except Exception as e2:
            raise RuntimeError(
                f"Could not load BitNet.\n"
                f"  Attempt 1: {e1}\n  Attempt 2: {e2}\n"
                "FIX: pip install -U transformers"
            ) from e2

    tokenizer = AutoTokenizer.from_pretrained(local_dir, fix_mistral_regex=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    print(f"  Model memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(data_dir: str):
    """Load Spider train and validation JSONL."""
    train_path = os.path.join(data_dir, "spider_train.jsonl")
    val_path = os.path.join(data_dir, "spider_val.jsonl")

    for path, name in [(train_path, "train"), (val_path, "validation")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} data not found: {path}")

    def load_jsonl(path):
        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
        return examples

    train_data = Dataset.from_list(load_jsonl(train_path))
    val_data = Dataset.from_list(load_jsonl(val_path))

    print(f"  Train: {len(train_data)}, Validation: {len(val_data)}")
    return train_data, val_data


# ---------------------------------------------------------------------------
# Custom Callback for Loss Logging
# ---------------------------------------------------------------------------

class LossLoggerCallback(torch.nn.Module):
    """Records per-step training loss for loss curves."""

    def __init__(self):
        super().__init__()
        self.losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append({
                "step": state.global_step,
                "loss": logs["loss"],
                "epoch": round(state.epoch, 4) if state.epoch else 0,
            })


from transformers import TrainerCallback

class LossCallback(TrainerCallback):
    def __init__(self):
        self.losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append({
                "step": state.global_step,
                "loss": round(logs["loss"], 6),
                "epoch": round(state.epoch, 4) if state.epoch else 0,
            })


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    """Main training pipeline."""
    run_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    run_id = generate_run_id(args)
    print(f"\n{'='*60}")
    print(f"BitNet LoRA Training — Run: {run_id}")
    print(f"{'='*60}")

    # Save run config immediately
    run_config = vars(args).copy()
    run_config["run_id"] = run_id
    run_config["command"] = " ".join(sys.argv)
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w") as f:
        json.dump(run_config, f, indent=2, default=str)

    # Compute alpha from rank
    alpha = args.alpha if args.alpha else args.rank * cfg.DEFAULT_ALPHA_MULTIPLIER

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()

    # Load data
    train_dataset, val_dataset = load_data(args.data_dir)

    # LoRA configuration
    print(f"\n  LoRA config:")
    print(f"    rank: {args.rank}")
    print(f"    alpha: {alpha}")
    print(f"    dropout: {args.dropout}")
    print(f"    target_modules: {args.target_modules}")
    print(f"    learning_rate: {args.learning_rate}")

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=alpha,
        lora_dropout=args.dropout,
        bias=cfg.DEFAULT_BIAS,
        task_type=TaskType.CAUSAL_LM,
        target_modules=args.target_modules,
    )

    # Data collator — trl-independent CompletionOnlyCollator (trl 1.17.1
    # moved/renamed DataCollatorForCompletionOnlyLM and the import failed on
    # Colab, silently degrading to full-sequence loss — findings-v2 E11).
    # NEVER silently fall back to full-sequence: mask must be SQL-tokens-only.
    response_template_ids = tokenizer.encode(
        cfg.RESPONSE_TEMPLATE, add_special_tokens=False
    )
    if DataCollatorForCompletionOnlyLM is not None:
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template_ids,
            tokenizer=tokenizer,
        )
        print("  Using trl completion-only loss")
    else:
        data_collator = CompletionOnlyCollator(
            tokenizer=tokenizer,
            response_template=cfg.RESPONSE_TEMPLATE,
        )
        print("  Using local CompletionOnlyCollator (completion-only loss)")

    # Pre-training fast-fail (findings-v2 E15): the regex fix can fuse tokens
    # so the standalone template no longer matches -> every row fully masked
    # -> loss 0 / grad_norm 0 and a wasted run. Fail in seconds, not 74 min.
    match_rate = verify_template_matches(
        tokenizer, cfg.RESPONSE_TEMPLATE, train_dataset["text"][:50]
    )
    print(f"  Response-template match rate on 50 train samples: {match_rate:.0%}")

    # Tokenize
    print("  Tokenizing datasets...")
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )

    train_dataset = train_dataset.map(tokenize_fn, batched=True,
                                       remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(tokenize_fn, batched=True,
                                   remove_columns=val_dataset.column_names)

    # Apply LoRA
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(model, lora_config)

    # Print and validate trainable modules
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = trainable_params / total_params * 100

    print(f"\n  Trainable: {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")

    # Verify at least some LoRA params exist
    lora_names = [n for n, p in model.named_parameters() if p.requires_grad and "lora" in n.lower()]
    if len(lora_names) == 0:
        raise RuntimeError("No LoRA parameters found! Check target_modules.")
    print(f"  LoRA parameter groups: {len(lora_names)}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=cfg.DEFAULT_WARMUP_STEPS,
        lr_scheduler_type=cfg.DEFAULT_SCHEDULER,
        max_grad_norm=cfg.DEFAULT_MAX_GRAD_NORM,
        weight_decay=cfg.DEFAULT_WEIGHT_DECAY,
        logging_steps=cfg.LOGGING_STEPS,
        save_strategy=cfg.SAVE_STRATEGY,
        eval_strategy="epoch",
        bf16=True,
        fp16=False,
        optim=cfg.DEFAULT_OPTIMIZER,
        gradient_checkpointing=True,
        report_to="none",
        save_total_limit=2,
        load_best_model_at_end=False,
        dataloader_num_workers=2,
        remove_unused_columns=True,
        seed=args.seed,
    )

    loss_callback = LossCallback()

    # v2: locked sample + db map for per-epoch val-EX (spec 5.1)
    sample = build_sample(args.data_dir)
    db_map = {}
    for s in sample:
        db_map[s["db_id"]] = s.get("db_path", "") or db_map.get(s["db_id"], "")
    ex_callback = EpochEXCallback(
        tokenizer=tokenizer, sample=sample, db_map=db_map,
        output_dir=args.output_dir, max_new_tokens=128,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[loss_callback, ex_callback],
    )
    trainer.tokenizer = tokenizer

    # Train
    effective_batch = args.batch_size * args.gradient_accumulation * torch.cuda.device_count()
    print(f"\n  Effective batch size: {args.batch_size} × {args.gradient_accumulation} × "
          f"{torch.cuda.device_count()} = {effective_batch}")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Seed: {args.seed}")
    print(f"  Starting training...\n")

    if args.resume:
        last_ckpt = None
        if os.path.isdir(args.output_dir):
            cands = [d for d in os.listdir(args.output_dir)
                     if d.startswith("checkpoint-")]
            if cands:
                last_ckpt = os.path.join(
                    args.output_dir,
                    sorted(cands, key=lambda d: int(d.split("-")[-1]))[-1],
                )
        print(f"  Resuming from: {last_ckpt}")
        train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        train_result = trainer.train()

    # Evaluate on validation set
    val_metrics = trainer.evaluate()

    # Save final model
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n  Model saved to {final_dir}")

    # Compute adapter size
    adapter_size_mb = sum(
        os.path.getsize(os.path.join(final_dir, f))
        for f in os.listdir(final_dir)
        if os.path.isfile(os.path.join(final_dir, f))
    ) / (1024 * 1024)

    # Save loss history
    loss_path = os.path.join(args.output_dir, "loss_history.json")
    with open(loss_path, "w") as f:
        json.dump(loss_callback.losses, f, indent=2)

    # Build comprehensive metrics record (§17 of the plan)
    run_time = time.time() - run_start
    metrics = {
        "run_id": run_id,
        "model": cfg.BITNET_MODEL_ID,
        "model_type": "bitnet",
        "dataset": "spider",
        "split": "train",
        "seed": args.seed,
        "rank": args.rank,
        "target_modules": args.target_modules,
        "alpha": alpha,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "grad_accum": args.gradient_accumulation,
        "effective_batch_size": effective_batch,
        "max_seq_len": args.max_seq_length,
        "num_epochs": args.num_epochs,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "final_train_loss": round(train_result.training_loss, 6),
        "final_val_loss": round(val_metrics.get("eval_loss", 0), 6),
        "val_ex_history": ex_callback.history,
        "training_time_sec": round(run_time, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "adapter_size_mb": round(adapter_size_mb, 2),
        "command": " ".join(sys.argv),
        "environment": get_environment_info(),
        "timestamp": datetime.now().isoformat(),
    }

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to {metrics_path}")

    print(f"\n{'='*60}")
    print(f"Training complete: {run_id}")
    print(f"  Final train loss: {train_result.training_loss:.4f}")
    print(f"  Final val loss:   {val_metrics.get('eval_loss', 'N/A')}")
    print(f"  Runtime: {run_time / 60:.1f} minutes")
    print(f"  Peak GPU: {metrics['peak_gpu_mem_gb']} GB")
    print(f"  Adapter size: {adapter_size_mb:.1f} MB")
    print(f"{'='*60}")

    return metrics


# ---------------------------------------------------------------------------
# Sanity Check
# ---------------------------------------------------------------------------

def sanity_check(output_dir: str, data_dir: str, n: int = 3):
    """Generate SQL on a few examples to verify the trained model."""
    print(f"\n{'='*60}")
    print(f"Sanity check: generating {n} examples...")
    print(f"{'='*60}")

    from peft import PeftModel

    model, tokenizer = load_model_and_tokenizer()
    final_dir = os.path.join(output_dir, "final")
    model = PeftModel.from_pretrained(model, final_dir)
    model.eval()
    tokenizer.padding_side = "left"

    val_path = os.path.join(data_dir, "spider_val.jsonl")
    examples = []
    with open(val_path) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            examples.append(json.loads(line))

    for i, ex in enumerate(examples):
        inputs = tokenizer(ex["prompt"], return_tensors="pt",
                           truncation=True, max_length=cfg.DEFAULT_MAX_SEQ_LENGTH
                           ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=cfg.DEFAULT_MAX_NEW_TOKENS,
                do_sample=False, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        print(f"\n--- Example {i+1} ---")
        print(f"  Gold: {ex['gold_sql'][:100]}")
        print(f"  Pred: {generated[:100]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune BitNet b1.58 2B4T with LoRA (parameterized for ablation)"
    )

    # Data / output
    parser.add_argument("--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for this run")

    # LoRA hyperparameters (the sweep variables)
    parser.add_argument("--rank", type=int, default=cfg.DEFAULT_RANK,
                        help=f"LoRA rank (default: {cfg.DEFAULT_RANK})")
    parser.add_argument("--target_modules", nargs="+", default=cfg.ALL_MODULES,
                        help=f"LoRA target modules (default: all)")
    parser.add_argument("--learning_rate", type=float, default=cfg.DEFAULT_LR,
                        help=f"Learning rate (default: {cfg.DEFAULT_LR})")
    parser.add_argument("--alpha", type=int, default=None,
                        help="LoRA alpha (default: 2 * rank)")
    parser.add_argument("--dropout", type=float, default=cfg.DEFAULT_DROPOUT,
                        help=f"LoRA dropout (default: {cfg.DEFAULT_DROPOUT})")

    # Training
    parser.add_argument("--batch_size", type=int, default=cfg.BITNET_MICRO_BATCH,
                        help=f"Per-device micro batch (default: {cfg.BITNET_MICRO_BATCH})")
    parser.add_argument("--gradient_accumulation", type=int, default=cfg.BITNET_GRAD_ACCUM,
                        help=f"Gradient accumulation steps (default: {cfg.BITNET_GRAD_ACCUM})")
    parser.add_argument("--max_seq_length", type=int, default=cfg.DEFAULT_MAX_SEQ_LENGTH,
                        help=f"Max sequence length (default: {cfg.DEFAULT_MAX_SEQ_LENGTH})")
    parser.add_argument("--num_epochs", type=int, default=cfg.DEFAULT_NUM_EPOCHS,
                        help=f"Number of training epochs (default: {cfg.DEFAULT_NUM_EPOCHS})")
    parser.add_argument("--seed", type=int, default=cfg.DEFAULT_SEED,
                        help=f"Random seed (default: {cfg.DEFAULT_SEED})")

    # Post-training
    parser.add_argument("--sanity_check", action="store_true",
                        help="Run inference sanity check after training")
    parser.add_argument("--resume", action="store_true",
                        help="resume from the latest Trainer checkpoint in output_dir")

    args = parser.parse_args()

    metrics = train(args)

    if args.sanity_check:
        sanity_check(args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
