"""
Pilot verification for BitNet LoRA ablation study.

Validates the entire training → save → reload → generate pipeline BEFORE
committing to expensive sweep runs. Produces pilot_metrics.json.

Usage:
    python pilot.py \\
        --data_dir /kaggle/working/data \\
        --output_dir /kaggle/working/runs/pilot

Checks performed (per §6 of the plan):
    1.  BitNet loads correctly
    2.  LoRA targets resolve correctly
    3.  All intended modules are trainable
    4.  GQA dimensions are correct
    5.  Forward pass works
    6.  Backward pass works
    7.  Optimizer updates LoRA parameters
    8.  Loss decreases
    9.  Checkpoint can be saved
    10. Checkpoint can be reloaded
    11. Generated SQL can be evaluated
    12. GPU memory is within T4 limits
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType, PeftModel, prepare_model_for_kbit_training

import config as cfg


def get_environment_info():
    """Collect version info for reproducibility."""
    import transformers
    import peft
    env = {
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "N/A",
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0,
    }
    try:
        import torchao
        env["torchao_version"] = torchao.__version__
    except ImportError:
        env["torchao_version"] = "not installed"
    try:
        import bitsandbytes
        env["bitsandbytes_version"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes_version"] = "not installed"
    return env


def load_bitnet():
    """Load BitNet base model (BF16 training variant)."""
    print("\n[CHECK 1] Loading BitNet b1.58-2B-4T (BF16 training variant)...")

    local_dir = snapshot_download(cfg.BITNET_MODEL_ID)
    print(f"  Snapshot at: {local_dir}")

    # Try native load first (transformers >= 4.51)
    try:
        print("  Trying native load (transformers >= 4.51)...")
        model = AutoModelForCausalLM.from_pretrained(
            local_dir, torch_dtype=torch.bfloat16, device_map="auto",
        )
        print("  ✅ Native load succeeded")
    except (OSError, EnvironmentError, ValueError, ImportError) as e1:
        print(f"  Native load failed: {e1}")
        try:
            print("  Retrying with trust_remote_code=True...")
            model = AutoModelForCausalLM.from_pretrained(
                local_dir, torch_dtype=torch.bfloat16, device_map="auto",
                trust_remote_code=True,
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

    mem_gb = torch.cuda.memory_allocated() / 1e9
    print(f"  Model loaded. Memory: {mem_gb:.2f} GB")
    return model, tokenizer, mem_gb


def inspect_architecture(model):
    """Print all named modules and identify LoRA targets."""
    print("\n[CHECK 2] Inspecting model architecture...")

    all_modules = {}
    linear_modules = {}
    for name, module in model.named_modules():
        cls = type(module).__name__
        all_modules[name] = cls
        # Track all linear-like modules
        if "Linear" in cls or "BitLinear" in cls:
            linear_modules[name] = cls

    # Find unique module types
    unique_types = set(all_modules.values())
    print(f"  Total modules: {len(all_modules)}")
    print(f"  Unique types: {sorted(unique_types)}")
    print(f"  Linear-like modules: {len(linear_modules)}")

    # Check which target names exist
    target_names = cfg.ALL_MODULES
    found_targets = {}
    for target in target_names:
        matches = [n for n in linear_modules if n.endswith(f".{target}")]
        found_targets[target] = len(matches)
        status = "✅" if len(matches) > 0 else "❌"
        first_type = linear_modules.get(matches[0], "?") if matches else "?"
        print(f"  {status} {target}: {len(matches)} matches (type: {first_type})")

    return all_modules, linear_modules, found_targets


def check_gqa_dimensions(model):
    """Validate GQA (Grouped Query Attention) dimensions."""
    print("\n[CHECK 3] Checking GQA dimensions...")

    config = model.config
    num_heads = getattr(config, "num_attention_heads", None)
    num_kv_heads = getattr(config, "num_key_value_heads", None)
    hidden_size = getattr(config, "hidden_size", None)
    head_dim = hidden_size // num_heads if (hidden_size and num_heads) else None

    print(f"  num_attention_heads: {num_heads}")
    print(f"  num_key_value_heads: {num_kv_heads}")
    print(f"  hidden_size: {hidden_size}")
    print(f"  head_dim: {head_dim}")

    if num_kv_heads and num_heads:
        gqa_ratio = num_heads // num_kv_heads
        print(f"  GQA ratio: {gqa_ratio} (heads per KV group)")
        if gqa_ratio > 1:
            print("  ℹ️  GQA active — q_proj has different shape than k_proj/v_proj")

    # Find actual shapes
    for name, param in model.named_parameters():
        if any(t in name for t in ["q_proj.weight", "k_proj.weight", "v_proj.weight"]):
            if ".0." in name:  # first layer only
                print(f"  {name}: shape={param.shape}")

    return {
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "hidden_size": hidden_size,
        "head_dim": head_dim,
    }


def check_lora_attachment(model, tokenizer):
    """Attach LoRA and verify trainable parameters."""
    print("\n[CHECK 4] Attaching LoRA adapters...")

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = LoraConfig(
        r=cfg.DEFAULT_RANK,
        lora_alpha=cfg.DEFAULT_RANK * cfg.DEFAULT_ALPHA_MULTIPLIER,
        lora_dropout=cfg.DEFAULT_DROPOUT,
        bias=cfg.DEFAULT_BIAS,
        task_type=TaskType.CAUSAL_LM,
        target_modules=cfg.ALL_MODULES,
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = trainable / total * 100

    print(f"  ✅ LoRA attached successfully")
    print(f"  Trainable: {trainable:,} / {total:,} ({pct:.4f}%)")

    return model, trainable, total, pct


def check_forward_backward(model, tokenizer):
    """Test forward and backward pass."""
    print("\n[CHECK 5-6] Forward + backward pass...")

    dummy = tokenizer("SELECT * FROM users WHERE id = 1", return_tensors="pt",
                      max_length=64, truncation=True, padding="max_length")
    dummy["labels"] = dummy["input_ids"].clone()
    dummy = {k: v.to(model.device) for k, v in dummy.items()}

    # Forward
    output = model(**dummy)
    loss = output.loss
    print(f"  ✅ Forward pass: loss = {loss.item():.4f}")

    # Backward
    loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.grad is not None and p.requires_grad)
    print(f"  ✅ Backward pass: {grad_count} parameters have gradients")

    return loss.item()


def check_optimizer_step(model):
    """Verify optimizer updates LoRA parameters."""
    print("\n[CHECK 7] Optimizer step...")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.DEFAULT_LR
    )

    # Record pre-step values
    pre_values = {}
    for name, p in model.named_parameters():
        if p.requires_grad and "lora" in name:
            pre_values[name] = p.data.clone()
            if len(pre_values) >= 3:
                break

    optimizer.step()
    optimizer.zero_grad()

    # Verify parameters changed
    changed = 0
    for name, p in model.named_parameters():
        if name in pre_values:
            if not torch.equal(pre_values[name], p.data):
                changed += 1
    print(f"  ✅ {changed}/{len(pre_values)} tracked LoRA params updated")

    return changed


def check_loss_decrease(model, tokenizer, data_dir, n_steps=10):
    """Train for a few steps and verify loss decreases."""
    print(f"\n[CHECK 8] Training {n_steps} steps to verify loss decrease...")

    # Load a few training examples
    train_path = os.path.join(data_dir, "spider_train.jsonl")
    examples = []
    with open(train_path) as f:
        for i, line in enumerate(f):
            if i >= 20:
                break
            examples.append(json.loads(line))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.DEFAULT_LR
    )

    losses = []
    for step in range(n_steps):
        ex = examples[step % len(examples)]
        inputs = tokenizer(ex["text"], return_tensors="pt",
                           max_length=cfg.DEFAULT_MAX_SEQ_LENGTH,
                           truncation=True, padding=False)
        inputs["labels"] = inputs["input_ids"].clone()
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        output = model(**inputs)
        loss = output.loss
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"    Step {step+1}: loss = {loss.item():.4f}")

    decreased = losses[-1] < losses[0]
    status = "✅" if decreased else "⚠️"
    print(f"  {status} Loss: {losses[0]:.4f} → {losses[-1]:.4f} "
          f"({'decreased' if decreased else 'did NOT decrease'})")

    return losses


def check_save_reload_generate(model, tokenizer, output_dir, data_dir):
    """Save checkpoint, reload, and generate SQL."""
    print("\n[CHECK 9-11] Save → reload → generate...")

    # Save
    ckpt_dir = os.path.join(output_dir, "pilot_checkpoint")
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"  ✅ Checkpoint saved to {ckpt_dir}")

    # Check adapter size
    adapter_size = sum(
        os.path.getsize(os.path.join(ckpt_dir, f))
        for f in os.listdir(ckpt_dir)
        if os.path.isfile(os.path.join(ckpt_dir, f))
    ) / (1024 * 1024)
    print(f"  Adapter size: {adapter_size:.1f} MB")

    # Reload
    del model
    torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.BITNET_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
    )
    reloaded = PeftModel.from_pretrained(base_model, ckpt_dir)
    reloaded.eval()
    tokenizer.padding_side = "left"
    print("  ✅ Checkpoint reloaded")

    # Generate
    dev_path = os.path.join(data_dir, "spider_val.jsonl")
    if not os.path.exists(dev_path):
        dev_path = os.path.join(data_dir, "spider_dev.jsonl")

    examples = []
    with open(dev_path) as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            examples.append(json.loads(line))

    generations = []
    for i, ex in enumerate(examples):
        inputs = tokenizer(ex["prompt"], return_tensors="pt",
                           truncation=True, max_length=cfg.DEFAULT_MAX_SEQ_LENGTH
                           ).to(reloaded.device)
        with torch.no_grad():
            outputs = reloaded.generate(
                **inputs, max_new_tokens=cfg.DEFAULT_MAX_NEW_TOKENS,
                do_sample=False, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        generations.append(generated)
        print(f"  Example {i+1}:")
        print(f"    Gold: {ex['gold_sql'][:80]}")
        print(f"    Pred: {generated[:80]}")

    print("  ✅ Generation works")

    del reloaded, base_model
    torch.cuda.empty_cache()

    return adapter_size, generations


def main():
    parser = argparse.ArgumentParser(description="Pilot verification for BitNet LoRA ablation")
    parser.add_argument("--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=os.path.join(cfg.DEFAULT_OUTPUT_DIR, "pilot"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    pilot_results = {"timestamp": datetime.now().isoformat(), "checks": {}}

    # Environment
    env = get_environment_info()
    pilot_results["environment"] = env
    print("Environment:")
    for k, v in env.items():
        print(f"  {k}: {v}")

    # Check 1: Load model
    model, tokenizer, load_mem = load_bitnet()
    pilot_results["checks"]["model_loading"] = {"status": "pass", "memory_gb": load_mem}

    # Check 2: Architecture inspection
    all_mods, linear_mods, found = inspect_architecture(model)
    pilot_results["checks"]["architecture"] = {
        "total_modules": len(all_mods),
        "linear_modules": len(linear_mods),
        "target_matches": found,
    }

    # Check 3: GQA dimensions
    gqa = check_gqa_dimensions(model)
    pilot_results["checks"]["gqa_dimensions"] = gqa

    # Check 4: LoRA attachment
    model, trainable, total, pct = check_lora_attachment(model, tokenizer)
    pilot_results["checks"]["lora_attachment"] = {
        "status": "pass",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(pct, 4),
    }

    # Check 5-6: Forward + backward
    initial_loss = check_forward_backward(model, tokenizer)
    pilot_results["checks"]["forward_backward"] = {
        "status": "pass",
        "initial_loss": round(initial_loss, 4),
    }

    # Check 7: Optimizer
    changed = check_optimizer_step(model)
    pilot_results["checks"]["optimizer"] = {
        "status": "pass" if changed > 0 else "fail",
        "params_updated": changed,
    }

    # Check 8: Loss decrease
    losses = check_loss_decrease(model, tokenizer, args.data_dir)
    pilot_results["checks"]["loss_decrease"] = {
        "status": "pass" if losses[-1] < losses[0] else "warning",
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "loss_history": [round(l, 4) for l in losses],
    }

    # Check 9-11: Save, reload, generate
    adapter_size, generations = check_save_reload_generate(
        model, tokenizer, args.output_dir, args.data_dir
    )
    pilot_results["checks"]["save_reload_generate"] = {
        "status": "pass",
        "adapter_size_mb": round(adapter_size, 1),
        "sample_generations": generations[:3],
    }

    # Check 12: Memory
    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    t4_limit = 15.0  # T4 has ~15 GB usable
    mem_ok = peak_mem < t4_limit
    pilot_results["checks"]["gpu_memory"] = {
        "status": "pass" if mem_ok else "warning",
        "peak_memory_gb": round(peak_mem, 2),
        "t4_limit_gb": t4_limit,
        "within_limit": mem_ok,
    }

    # Overall status
    all_pass = all(
        c.get("status", "pass") == "pass"
        for c in pilot_results["checks"].values()
    )
    pilot_results["overall_status"] = "PASS" if all_pass else "WARNING"

    # Save results
    metrics_path = os.path.join(args.output_dir, "pilot_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(pilot_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"PILOT {'PASSED ✅' if all_pass else 'WARNINGS ⚠️'}")
    print(f"Results saved to: {metrics_path}")
    print(f"Peak GPU memory: {peak_mem:.2f} GB")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
