"""
Qwen2.5-3B 4-bit LoRA training for the controlled baseline comparison.

Same CLI interface as train_bitnet.py for matched experiment protocol.
Always loads with NF4 4-bit quantization via bitsandbytes.

Usage:
    python train_qwen.py \\
        --output_dir runs/qwen_4bit_matched \\
        --rank 8 \\
        --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \\
        --learning_rate 1e-4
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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from peft_torchao_guard import apply_guard as _apply_peft_torchao_guard

_apply_peft_torchao_guard()   # findings-v2 E11: peft 0.21 hard-raises on Colab's torchao 0.10

import config as cfg

from completion_collator import CompletionOnlyCollator, verify_template_matches, completion_start_indices

from train_callbacks import EpochEXCallback, build_sample, build_db_map


MODEL_ATTN_IMPL = {"value": "unknown"}


def get_environment_info():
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
        # provenance: attention backend actually in use (SDPA is the default
        # for BitNet in transformers >= 5.21; do not confuse with "engine")
        "attn_implementation": MODEL_ATTN_IMPL["value"],
    }
    try:
        import bitsandbytes
        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = "not installed"
    return env


def generate_run_id(args):
    config_str = json.dumps(vars(args), sort_keys=True, default=str)
    short_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"qwen4bit_{timestamp}_{short_hash}"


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


def load_model_and_tokenizer():
    """Load Qwen2.5-3B with NF4 4-bit quantization."""
    print(f"\nLoading Qwen2.5-3B with NF4 4-bit quantization...")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU visible to this process. Fix: Runtime -> Change "
            "runtime type -> L4 GPU, then re-run. (Findings-v2 E18.)"
        )
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.QWEN_MODEL_ID,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
        trust_remote_code=True,
    )

    # E17 H3: pin + record the HF snapshot revision used for this run.
    try:
        from huggingface_hub import model_info
        model_revision = model_info(cfg.QWEN_MODEL_ID).sha
    except Exception:
        model_revision = "unknown"

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.QWEN_MODEL_ID, trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    MODEL_ATTN_IMPL["value"] = getattr(
        getattr(model, "config", None), "_attn_implementation", "unknown")

    print(f"  Model memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer, model_revision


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


def train(args):
    """Main training pipeline."""
    run_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    run_id = generate_run_id(args)
    print(f"\n{'='*60}")
    print(f"Qwen 4-bit LoRA Training — Run: {run_id}")
    print(f"{'='*60}")

    alpha = args.alpha if args.alpha else args.rank * cfg.DEFAULT_ALPHA_MULTIPLIER

    # Response template for completion-only masking (E25): Phase-3 tasks
    # use '### Output:' instead of Spider's '### SQL:'. Same code path.
    response_template = getattr(args, "response_template", None) or cfg.RESPONSE_TEMPLATE


    model, tokenizer, model_revision = load_model_and_tokenizer()
    train_dataset, val_dataset = load_data(args.data_dir)

    # Enriched run config (E17 M6/H3): derived alpha, revision, data hashes
    run_config = vars(args).copy()
    run_config.update({
        "run_id": run_id,
        "command": " ".join(sys.argv),
        "alpha_effective": alpha,
        "model_revision": model_revision,
    })
    import hashlib

    def _sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    for name in ("spider_train.jsonl", "spider_val.jsonl", "spider_dev.jsonl"):
        p = os.path.join(args.data_dir, name)
        if os.path.isfile(p):
            run_config[f"{name}_sha256"] = _sha256(p)
    manifest = os.path.join(args.data_dir, "sample_manifest.json")
    if os.path.isfile(manifest):
        run_config["sample_manifest_sha256"] = _sha256(manifest)
        with open(manifest) as f:
            run_config["sample_manifest_seed"] = json.load(f).get("seed")
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2, default=str)

    print(f"\n  LoRA config:")
    print(f"    rank: {args.rank}, alpha: {alpha}, LR: {args.learning_rate}")
    print(f"    targets: {args.target_modules}")

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=alpha,
        lora_dropout=args.dropout,
        bias=cfg.DEFAULT_BIAS,
        task_type=TaskType.CAUSAL_LM,
        target_modules=args.target_modules,
    )

    # Data collator — local, offset-mapping based (fusion-immune; E12/E15).
    # Not trl's: its token-subsequence matching silently breaks under the
    # mistral-regex fix, and its import fails on current environments anyway.
    data_collator = CompletionOnlyCollator(tokenizer=tokenizer)
    print("  Using local CompletionOnlyCollator (offset-mapping completion-only loss)")

    # Pre-training fast-fail (findings-v2 E15): see train_bitnet.py for rationale.
    match_rate = verify_template_matches(
        tokenizer, response_template, train_dataset["text"][:50]
    )
    print(f"  Response-template match rate on 50 train samples: {match_rate:.0%}")

    # Tokenize — completion boundary computed from OFFSET MAPPING in the same
    # call (immune to token-boundary fusion; findings-v2 E15).
    def tokenize_fn(examples):
        enc = tokenizer(examples["text"], truncation=True,
                        max_length=args.max_seq_length, padding=False,
                        return_offsets_mapping=True)
        enc["completion_start"] = completion_start_indices(
            enc.pop("offset_mapping"), examples["text"], response_template
        )
        return enc

    train_dataset = train_dataset.map(tokenize_fn, batched=True,
                                       remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(tokenize_fn, batched=True,
                                   remove_columns=val_dataset.column_names)

    # Apply LoRA — seed FIRST (E17 H1: TrainingArguments' seed only applies
    # at Trainer init, after lora_A is drawn).
    set_seed(args.seed)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = trainable_params / total_params * 100
    print(f"  Trainable: {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")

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
        save_steps=getattr(cfg, "SAVE_STEPS", 100),   # E24: mid-epoch durability
        eval_strategy="epoch",
        bf16=True,
        fp16=False,
        optim=cfg.DEFAULT_OPTIMIZER,
        gradient_checkpointing=True,
        report_to="none",
        save_total_limit=getattr(cfg, "SAVE_TOTAL_LIMIT", 3),
        load_best_model_at_end=False,
        dataloader_num_workers=0,   # E17 H5: workers would fork collator state
        remove_unused_columns=False,   # E16: Trainer must NOT drop 'completion_start'
        seed=args.seed,
    )

    loss_callback = LossCallback()

    # v2: locked sample + LIVE db map for per-epoch val-EX (spec 5.1; E17 B5).
    # E33: Phase-3 task dirs have no Spider-style locked sample; the
    # per-epoch EX callback is Spider-specific. Build it only when the
    # sample exists; task-specific evaluation runs separately.
    _sample_path = os.path.join(args.data_dir, "val_sample_100.jsonl")
    ex_callback = None
    if os.path.isfile(_sample_path):
        sample = build_sample(args.data_dir)
        db_map = build_db_map(args.spider_db_dir)
        unresolved = sorted({ex["db_id"] for ex in sample if not db_map.get(ex["db_id"])})
        if unresolved:
            raise RuntimeError(
                f"{len(unresolved)} sample db_ids have no sqlite under "
                f"{args.spider_db_dir}: {unresolved[:5]}{'...' if len(unresolved) > 5 else ''}"
            )
        sample_meta = {
            "sample_file": "val_sample_100.jsonl",
            "sample_size": len(sample),
            "sample_seed": run_config.get("sample_manifest_seed"),
            "model_type": "qwen_4bit",
            "model_revision": model_revision,
            "db_dir": args.spider_db_dir,
        }
        ex_callback = EpochEXCallback(
            tokenizer=tokenizer, sample=sample, db_map=db_map,
            output_dir=args.output_dir, sample_meta=sample_meta,
        )
    else:
        print("  [info] no val_sample_100.jsonl - per-epoch EX disabled")

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=data_collator, processing_class=tokenizer,  # E17 M7
        callbacks=[c for c in (loss_callback, ex_callback) if c is not None],
    )

    world_size = training_args.world_size
    effective_batch = args.batch_size * args.gradient_accumulation * max(1, world_size)
    print(f"  Effective batch: {effective_batch} (world_size={max(1, world_size)}), "
          f"Seed: {args.seed}")
    print(f"  Starting training...\n")

    if args.resume:
        last_ckpt = None
        if os.path.isdir(args.output_dir):
            cands = []
            for d in os.listdir(args.output_dir):
                if d.startswith("checkpoint-") and d.split("-")[-1].isdigit():
                    cands.append(d)          # E17 B4: skip non-numeric dirs
            if cands:
                last_ckpt = os.path.join(
                    args.output_dir,
                    sorted(cands, key=lambda d: int(d.split("-")[-1]))[-1],
                )
            else:
                print("  [resume] no numeric checkpoint-* dir; starting fresh")
        print(f"  Resuming from: {last_ckpt}")
        train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        train_result = trainer.train()
    val_metrics = trainer.evaluate()
    if "eval_loss" not in val_metrics:      # E17 L2: no silent 0.0 loss
        raise RuntimeError(f"trainer.evaluate() returned no eval_loss: {val_metrics}")

    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    adapter_size_mb = sum(
        os.path.getsize(os.path.join(final_dir, f))
        for f in os.listdir(final_dir)
        if f.startswith("adapter_model.") or f == "adapter_config.json"
    ) / (1024 * 1024)

    # Save loss history
    with open(os.path.join(args.output_dir, "loss_history.json"), "w") as f:
        json.dump(loss_callback.losses, f, indent=2)

    run_time = time.time() - run_start
    metrics = {
        "run_id": run_id,
        "model": cfg.QWEN_MODEL_ID,
        "model_type": "qwen_4bit",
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
        "val_ex_history": ex_callback.history if ex_callback else [],
        "model_revision": model_revision,
        "alpha_effective": alpha,
        "engine": "eager",
        "training_time_sec": round(run_time, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "adapter_size_mb": round(adapter_size_mb, 2),
        "command": " ".join(sys.argv),
        "environment": get_environment_info(),
        "timestamp": datetime.now().isoformat(),
    }

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Complete: {run_id}")
    print(f"  Train loss: {train_result.training_loss:.4f}")
    print(f"  Val loss: {val_metrics.get('eval_loss', 'N/A')}")
    print(f"  Runtime: {run_time / 60:.1f} min | GPU: {metrics['peak_gpu_mem_gb']} GB")
    print(f"{'='*60}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-3B 4-bit with LoRA (matched baseline)"
    )
    parser.add_argument("--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR)
    parser.add_argument("--spider_db_dir", type=str,
                        default="/content/drive/MyDrive/bitnet_v2/spider/database",
                        help="Directory containing Spider SQLite databases "
                             "(builds the db map for per-epoch val-EX)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--rank", type=int, default=cfg.DEFAULT_RANK)
    parser.add_argument("--target_modules", nargs="+", default=cfg.ALL_MODULES)
    parser.add_argument("--learning_rate", type=float, default=cfg.DEFAULT_LR)
    parser.add_argument("--alpha", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=cfg.DEFAULT_DROPOUT)
    parser.add_argument("--batch_size", type=int, default=cfg.QWEN_MICRO_BATCH)
    parser.add_argument("--gradient_accumulation", type=int, default=cfg.QWEN_GRAD_ACCUM)
    parser.add_argument("--max_seq_length", type=int, default=cfg.DEFAULT_MAX_SEQ_LENGTH)
    parser.add_argument("--num_epochs", type=int, default=cfg.DEFAULT_NUM_EPOCHS)
    parser.add_argument("--response_template", type=str, default=None,
                        help="Completion marker (default: cfg.RESPONSE_TEMPLATE, "
                             "i.e. Spider's '### SQL:'). Phase-3 tasks pass "
                             "'### Output:'.")
    parser.add_argument("--seed", type=int, default=cfg.DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true",
                        help="resume from the latest Trainer checkpoint in output_dir")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
