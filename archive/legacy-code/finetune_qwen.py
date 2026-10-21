"""
Fine-tune Qwen2.5-3B at three precision levels (4-bit, 8-bit, BF16) with LoRA.
Uses identical hyperparameters from training_config.py for all runs.

Usage:
    python finetune_qwen.py --precision 4bit --data_dir /kaggle/working/data --output_dir /kaggle/working/checkpoints/qwen-4bit
    python finetune_qwen.py --precision 8bit --data_dir /kaggle/working/data --output_dir /kaggle/working/checkpoints/qwen-8bit
    python finetune_qwen.py --precision bf16 --data_dir /kaggle/working/data --output_dir /kaggle/working/checkpoints/qwen-bf16

Recommended run order: 4bit → 8bit → bf16 (cheapest first to catch data/prompt bugs)
"""

import argparse
import json
import os
import time
from datetime import datetime

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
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

def load_model_and_tokenizer(precision: str):
    """Load Qwen2.5-3B at the specified precision."""
    print(f"\nLoading Qwen2.5-3B at {precision} precision...")

    # Quantization config
    bnb_config = None
    torch_dtype = torch.bfloat16

    if precision == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif precision == "8bit":
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    elif precision == "bf16":
        bnb_config = None
    else:
        raise ValueError(f"Unknown precision: {precision}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.QWEN_MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation="eager",  # flash_attn not available on T4
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.QWEN_MODEL_ID,
        trust_remote_code=True,
    )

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
    # Use Spider dev for training-time eval (lighter than full combined dev)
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

    # Convert to HuggingFace Dataset — only need the "text" field for SFTTrainer
    train_dataset = Dataset.from_list(train_data)
    eval_dataset = Dataset.from_list(eval_data)

    print(f"  Train examples: {len(train_dataset)}")
    print(f"  Eval examples:  {len(eval_dataset)}")

    return train_dataset, eval_dataset


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(precision: str, data_dir: str, output_dir: str):
    """Run the full training pipeline."""
    run_start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # Determine batch size (Hardcoded overrides for T4 OOM prevention)
    per_device_batch = 1
    grad_accum = cfg.QWEN_GRAD_ACCUM * cfg.QWEN_PER_DEVICE_BATCH  # preserve effective batch size

    # Always use gradient checkpointing to save VRAM on 15GB T4 GPUs
    use_grad_ckpt = True

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(precision)

    # Load data
    train_dataset, eval_dataset = load_data(data_dir)

    # LoRA configuration
    lora_config = LoraConfig(
        r=cfg.LORA_R,
        lora_alpha=cfg.LORA_ALPHA,
        lora_dropout=cfg.LORA_DROPOUT,
        bias=cfg.LORA_BIAS,
        task_type=TaskType.CAUSAL_LM,
        target_modules=cfg.LORA_TARGET_MODULES,
    )

    # Prepare the data collator for completion-only loss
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
    # Must prepare for k-bit training to fix `element 0 of tensors does not require grad` error
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=use_grad_ckpt
    )
    if use_grad_ckpt:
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
        gradient_checkpointing=use_grad_ckpt,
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
    print(f"Starting training: Qwen2.5-3B {precision}")
    print(f"  Epochs: {cfg.NUM_EPOCHS}")
    print(f"  Effective batch size: {per_device_batch} × {grad_accum} × {torch.cuda.device_count()} = "
          f"{per_device_batch * grad_accum * torch.cuda.device_count()}")
    print(f"  Learning rate: {cfg.LEARNING_RATE}")
    print(f"  LoRA rank: {cfg.LORA_R}")
    print(f"  Gradient checkpointing: {use_grad_ckpt}")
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
        "model": cfg.QWEN_MODEL_ID,
        "precision": precision,
        "lora_r": cfg.LORA_R,
        "lora_alpha": cfg.LORA_ALPHA,
        "epochs": cfg.NUM_EPOCHS,
        "learning_rate": cfg.LEARNING_RATE,
        "effective_batch_size": per_device_batch * grad_accum * torch.cuda.device_count(),
        "max_seq_length": cfg.MAX_SEQ_LENGTH,
        "gradient_checkpointing": use_grad_ckpt,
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

    # Print summary
    print(f"\n{'='*60}")
    print(f"Training complete: Qwen2.5-3B {precision}")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print(f"  Runtime: {run_time / 60:.1f} minutes")
    print(f"  Peak GPU memory: {metrics['peak_gpu_memory_gb']} GB")
    print(f"{'='*60}")

    return metrics


# ---------------------------------------------------------------------------
# Quick Inference Sanity Check
# ---------------------------------------------------------------------------

def sanity_check(output_dir: str, data_dir: str, precision: str, n: int = 3):
    """Generate SQL for a few examples to verify the model learned something."""
    print(f"\n{'='*60}")
    print(f"Sanity check: generating {n} examples...")
    print(f"{'='*60}")

    from peft import PeftModel

    # Reload model fresh
    model, tokenizer = load_model_and_tokenizer(precision)
    final_dir = os.path.join(output_dir, "final")
    model = PeftModel.from_pretrained(model, final_dir)
    model.eval()

    tokenizer.padding_side = "left"  # for generation

    # Load a few dev examples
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
        print(f"  Question: {ex.get('prompt', '').split('### Question:')[-1].split('### SQL:')[0].strip()[:100]}...")
        print(f"  Gold SQL: {ex['gold_sql'][:100]}")
        print(f"  Pred SQL: {generated[:100]}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-3B with LoRA at specified precision"
    )
    parser.add_argument(
        "--precision", type=str, required=True,
        choices=["4bit", "8bit", "bf16"],
        help="Model precision: 4bit, 8bit, or bf16",
    )
    parser.add_argument(
        "--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR,
        help="Directory containing preprocessed JSONL data files",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory for checkpoints (default: auto-generated)",
    )
    parser.add_argument(
        "--sanity_check", action="store_true",
        help="Run a quick inference sanity check after training",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(cfg.DEFAULT_OUTPUT_DIR, f"qwen-3b-{args.precision}-lora")

    metrics = train(args.precision, args.data_dir, args.output_dir)

    if args.sanity_check:
        sanity_check(args.output_dir, args.data_dir, args.precision)


if __name__ == "__main__":
    main()
