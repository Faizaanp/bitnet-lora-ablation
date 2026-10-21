"""
Benchmark Qwen2.5-3B inference at three precision levels (4-bit, 8-bit, BF16).
Measures accuracy (generated SQL), memory, latency, and throughput on dev sets.

Usage:
    python benchmark_qwen.py \
        --precision 4bit \
        --checkpoint_dir /kaggle/working/checkpoints/qwen-4bit/final \
        --data_dir /kaggle/working/data \
        --output_dir /kaggle/working/results

Runs inference on both Spider dev and BIRD dev, saves per-example results.
"""

import argparse
import gc
import json
import os
import time
from datetime import datetime

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import training_config as cfg


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model_with_lora(precision: str, checkpoint_dir: str):
    """Load base model at specified precision and merge LoRA adapter."""
    print(f"\nLoading Qwen2.5-3B ({precision}) + LoRA from {checkpoint_dir}...")

    # Quantization config
    bnb_config = None
    if precision == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif precision == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.QWEN_MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.QWEN_MODEL_ID, trust_remote_code=True,
    )

    # Always sync pad_token between tokenizer and model config — do NOT guard with `is None`.
    # Qwen's tokenizer may already have pad_token set to something else, but model.config
    # still has pad_token_id=None, which causes generate() to print a warning and
    # auto-assign it on every single call (contaminating TTFT timings).
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    # Load LoRA adapter
    model = PeftModel.from_pretrained(model, checkpoint_dir)

    # For bf16, merge LoRA into base for faster inference
    if precision == "bf16":
        print("  Merging LoRA adapter into base model (bf16)...")
        model = model.merge_and_unload()

    model.eval()
    tokenizer.padding_side = "left"  # for generation

    print(f"  Model loaded. Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Single-Example Benchmark
# ---------------------------------------------------------------------------

def benchmark_single(model, tokenizer, prompt: str, max_new_tokens: int = 256):
    """Benchmark a single inference example. Returns metrics dict."""
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True,
        max_length=cfg.MAX_SEQ_LENGTH,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]

    # --- Time to First Token (TTFT) ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0

    # --- Full Generation ---
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0

    output_len = outputs.shape[1] - input_len
    peak_memory = torch.cuda.max_memory_allocated() / (1024**3)

    generated_text = tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True,
    ).strip()

    return {
        "ttft_sec": round(ttft, 4),
        "total_time_sec": round(total_time, 4),
        "input_tokens": input_len,
        "output_tokens": output_len,
        "tokens_per_sec": round(output_len / total_time, 2) if total_time > 0 else 0,
        "peak_memory_gb": round(peak_memory, 3),
        "generated_sql": generated_text,
    }


# ---------------------------------------------------------------------------
# Batch Benchmark
# ---------------------------------------------------------------------------

def run_benchmark(model, tokenizer, examples: list, warmup: int = 3):
    """Run benchmark on a list of examples, with warmup."""
    results = []

    # Warmup (excluded from metrics)
    print(f"  Running {warmup} warmup examples...")
    for i in range(min(warmup, len(examples))):
        _ = benchmark_single(model, tokenizer, examples[i]["prompt"])

    # Actual benchmark
    total = len(examples)
    for i, ex in enumerate(examples):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Benchmarking example {i+1}/{total}...")

        metrics = benchmark_single(model, tokenizer, ex["prompt"])
        metrics["db_id"] = ex["db_id"]
        metrics["dataset"] = ex["dataset"]
        metrics["gold_sql"] = ex["gold_sql"]
        metrics["db_path"] = ex.get("db_path", "")
        if "difficulty" in ex:
            metrics["difficulty"] = ex["difficulty"]

        results.append(metrics)

    return results


# ---------------------------------------------------------------------------
# Summary Statistics
# ---------------------------------------------------------------------------

def compute_summary(results: list):
    """Compute aggregate statistics from benchmark results."""
    if not results:
        return {}

    ttfts = [r["ttft_sec"] for r in results]
    total_times = [r["total_time_sec"] for r in results]
    throughputs = [r["tokens_per_sec"] for r in results if r["tokens_per_sec"] > 0]
    memories = [r["peak_memory_gb"] for r in results]

    def stats(values):
        if not values:
            return {}
        values_sorted = sorted(values)
        n = len(values_sorted)
        return {
            "mean": round(sum(values) / n, 4),
            "median": round(values_sorted[n // 2], 4),
            "min": round(values_sorted[0], 4),
            "max": round(values_sorted[-1], 4),
            "p90": round(values_sorted[int(n * 0.9)], 4),
            "std": round((sum((v - sum(values)/n)**2 for v in values) / n) ** 0.5, 4),
        }

    return {
        "n_examples": len(results),
        "ttft_sec": stats(ttfts),
        "total_time_sec": stats(total_times),
        "tokens_per_sec": stats(throughputs),
        "peak_memory_gb": stats(memories),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen2.5-3B inference (LoRA fine-tuned)"
    )
    parser.add_argument(
        "--precision", type=str, required=True,
        choices=["4bit", "8bit", "bf16"],
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, required=True,
        help="Path to the LoRA checkpoint (the 'final' subdirectory)",
    )
    parser.add_argument(
        "--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--output_dir", type=str, default=cfg.DEFAULT_RESULTS_DIR,
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model, tokenizer = load_model_with_lora(args.precision, args.checkpoint_dir)

    # Load dev data
    all_results = {}
    for dataset_name in ["spider", "bird"]:
        dev_path = os.path.join(args.data_dir, f"{dataset_name}_dev.jsonl")
        if not os.path.exists(dev_path):
            print(f"  [WARN] {dev_path} not found, skipping {dataset_name}")
            continue

        examples = []
        with open(dev_path, "r") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))

        print(f"\n{'='*60}")
        print(f"Benchmarking Qwen2.5-3B {args.precision} on {dataset_name} dev ({len(examples)} examples)")
        print(f"{'='*60}")

        results = run_benchmark(model, tokenizer, examples, warmup=cfg.WARMUP_EXAMPLES)

        # Save per-example results
        result_file = os.path.join(
            args.output_dir, f"qwen_{args.precision}_{dataset_name}_results.jsonl"
        )
        with open(result_file, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved {len(results)} results to {result_file}")

        # Compute and save summary
        summary = compute_summary(results)
        summary["model"] = cfg.QWEN_MODEL_ID
        summary["precision"] = args.precision
        summary["dataset"] = dataset_name
        summary["timestamp"] = datetime.now().isoformat()
        all_results[dataset_name] = summary

        print(f"\n  Summary ({dataset_name}):")
        print(f"    TTFT:       {summary['ttft_sec']['mean']:.4f}s (mean)")
        print(f"    Total time: {summary['total_time_sec']['mean']:.4f}s (mean)")
        print(f"    Throughput: {summary['tokens_per_sec']['mean']:.2f} tok/s (mean)")
        print(f"    Peak mem:   {summary['peak_memory_gb']['max']:.3f} GB (max)")

    # Save combined summary
    summary_file = os.path.join(args.output_dir, f"qwen_{args.precision}_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Combined summary saved to {summary_file}")

    # Clean up
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"Benchmarking complete: Qwen2.5-3B {args.precision}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
