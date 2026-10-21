"""
Benchmark BitNet b1.58 2B4T through two paths:
1. Accuracy: transformers inference (full dev set) — for SQL generation quality
2. Speed/Memory: bitnet.cpp/llama-cli (subset) — for real-world efficiency metrics

The dual-path approach is necessary because BitNet's efficiency advantage only
materializes through its dedicated C++ inference engine, not through standard
transformers inference (as noted in Microsoft's own model card).

Usage:
    python benchmark_bitnet.py \
        --checkpoint_dir /kaggle/working/checkpoints/bitnet-lora/final \
        --data_dir /kaggle/working/data \
        --bitnet_dir /kaggle/working/BitNet \
        --output_dir /kaggle/working/results

Steps executed:
    1. Load base model + merge LoRA → generate SQL via transformers (accuracy)
    2. Save merged model → convert to GGUF → run bitnet.cpp (speed/memory)
"""

import argparse
import gc
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import training_config as cfg


# ============================================================================
# PATH 1: Transformers Inference (Accuracy)
# ============================================================================

def load_bitnet_with_lora(checkpoint_dir: str):
    """Load BitNet base model and merge LoRA adapter."""
    print(f"\nLoading BitNet base model + LoRA adapter...")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.BITNET_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.BITNET_MODEL_ID, trust_remote_code=True,
    )


    # Always sync pad_token — do NOT guard with `is None` (model.config stays None otherwise).
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id


    # Load and merge LoRA
    model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    tokenizer.padding_side = "left"

    print(f"  Model loaded. Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


def generate_sql_transformers(model, tokenizer, examples: list):
    """Generate SQL for all examples using transformers inference."""
    results = []
    total = len(examples)

    for i, ex in enumerate(examples):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Generating SQL {i+1}/{total}...")

        prompt = ex["prompt"]
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=cfg.MAX_SEQ_LENGTH,
        ).to(model.device)

        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_text = tokenizer.decode(
            outputs[0][input_len:], skip_special_tokens=True,
        ).strip()

        results.append({
            "db_id": ex["db_id"],
            "dataset": ex["dataset"],
            "gold_sql": ex["gold_sql"],
            "generated_sql": generated_text,
            "db_path": ex.get("db_path", ""),
            "difficulty": ex.get("difficulty", ""),
            "input_tokens": input_len,
            "output_tokens": outputs.shape[1] - input_len,
        })

    return results


# ============================================================================
# PATH 2: bitnet.cpp Inference (Speed/Memory)
# ============================================================================

def merge_and_save(checkpoint_dir: str, merged_dir: str):
    """Merge LoRA adapter into base BitNet model and save for GGUF conversion."""
    print(f"\n{'='*60}")
    print(f"Merging LoRA adapter into BitNet base model...")
    print(f"{'='*60}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.BITNET_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # on CPU for merge (avoids GPU memory issues)
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.BITNET_MODEL_ID, trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, checkpoint_dir)
    merged = model.merge_and_unload()

    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    print(f"  Merged model saved to {merged_dir}")

    del model, merged
    gc.collect()
    torch.cuda.empty_cache()

    return merged_dir


def convert_to_gguf(merged_dir: str, bitnet_dir: str):
    """Convert merged HF model to packed 1.58-bit GGUF via BitNet's setup_env.py."""
    print(f"\n{'='*60}")
    print(f"Converting to GGUF format...")
    print(f"{'='*60}")

    setup_script = os.path.join(bitnet_dir, "setup_env.py")
    if not os.path.exists(setup_script):
        raise FileNotFoundError(
            f"BitNet setup_env.py not found at {setup_script}. "
            f"Ensure --bitnet_dir points to the BitNet repository."
        )

    cmd = [
        "python", setup_script,
        "-md", merged_dir,
        "-q", "i2_s",
    ]

    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=bitnet_dir, timeout=600,
    )

    if result.returncode != 0:
        print(f"  STDERR: {result.stderr}")
        raise RuntimeError(f"GGUF conversion failed with code {result.returncode}")

    # Find the generated GGUF file
    models_dir = os.path.join(bitnet_dir, "models")
    gguf_files = list(Path(models_dir).rglob("*.gguf"))
    if not gguf_files:
        # Also check the merged_dir
        gguf_files = list(Path(merged_dir).rglob("*.gguf"))

    if not gguf_files:
        raise FileNotFoundError("No GGUF file found after conversion")

    gguf_path = str(gguf_files[-1])  # take the most recent
    print(f"  GGUF model: {gguf_path}")
    return gguf_path


def find_llama_cli(bitnet_dir: str) -> str:
    """Locate the llama-cli binary in the BitNet build directory."""
    candidates = [
        os.path.join(bitnet_dir, "build", "bin", "llama-cli"),
        os.path.join(bitnet_dir, "build", "Release", "bin", "llama-cli"),
        os.path.join(bitnet_dir, "build", "bin", "Release", "llama-cli"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"llama-cli not found in {bitnet_dir}/build/. "
        f"Run the BitNet build step first (see walkthrough)."
    )


def parse_llama_timings(stderr_text: str) -> dict:
    """Parse llama.cpp timing statistics from stderr output."""
    timings = {}

    # Pattern: "prompt eval time = XXX ms / YYY tokens (ZZZ ms per token, WWW tokens per second)"
    prompt_match = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\("
        r"([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        stderr_text,
    )
    if prompt_match:
        timings["prompt_time_ms"] = float(prompt_match.group(1))
        timings["prompt_tokens"] = int(prompt_match.group(2))
        timings["prompt_ms_per_token"] = float(prompt_match.group(3))
        timings["prompt_tokens_per_sec"] = float(prompt_match.group(4))

    # Pattern: "eval time = XXX ms / YYY runs (ZZZ ms per token, WWW tokens per second)"
    eval_match = re.search(
        r"(?<!\w)eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\("
        r"([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        stderr_text,
    )
    if eval_match:
        timings["gen_time_ms"] = float(eval_match.group(1))
        timings["gen_tokens"] = int(eval_match.group(2))
        timings["gen_ms_per_token"] = float(eval_match.group(3))
        timings["gen_tokens_per_sec"] = float(eval_match.group(4))

    # Total time
    total_match = re.search(
        r"total time\s*=\s*([\d.]+)\s*ms", stderr_text,
    )
    if total_match:
        timings["total_time_ms"] = float(total_match.group(1))

    # Load time
    load_match = re.search(
        r"load time\s*=\s*([\d.]+)\s*ms", stderr_text,
    )
    if load_match:
        timings["load_time_ms"] = float(load_match.group(1))

    return timings


def benchmark_bitnet_cpp_single(
    llama_cli_path: str,
    gguf_path: str,
    prompt: str,
    max_tokens: int = 256,
    timeout: int = 120,
) -> dict:
    """Run a single inference through bitnet.cpp and parse results."""
    cmd = [
        llama_cli_path,
        "-m", gguf_path,
        "-p", prompt,
        "-n", str(max_tokens),
        "--no-display-prompt",
        "-ngl", "0",           # CPU inference (BitNet optimization target)
        "--temp", "0",         # greedy decoding
        "--log-disable",
    ]

    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        total_time = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "total_time_sec": timeout}

    if result.returncode != 0:
        return {
            "error": f"exit code {result.returncode}",
            "stderr": result.stderr[:500],
        }

    # Parse timings from stderr
    timings = parse_llama_timings(result.stderr)

    return {
        "generated_text": result.stdout.strip(),
        "total_wall_time_sec": round(total_time, 4),
        **timings,
    }


def benchmark_bitnet_cpp(
    llama_cli_path: str,
    gguf_path: str,
    examples: list,
    n_examples: int = 200,
    warmup: int = 3,
):
    """Benchmark a subset of examples through bitnet.cpp for speed metrics."""
    print(f"\n{'='*60}")
    print(f"Benchmarking via bitnet.cpp ({n_examples} examples)...")
    print(f"{'='*60}")

    # Use a representative subset
    subset = examples[:n_examples]

    # Warmup
    print(f"  Running {warmup} warmup examples...")
    for i in range(min(warmup, len(subset))):
        _ = benchmark_bitnet_cpp_single(llama_cli_path, gguf_path, subset[i]["prompt"])

    # Benchmark
    results = []
    for i, ex in enumerate(subset):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  Benchmarking example {i+1}/{len(subset)}...")

        metrics = benchmark_bitnet_cpp_single(
            llama_cli_path, gguf_path, ex["prompt"],
        )
        metrics["db_id"] = ex["db_id"]
        metrics["dataset"] = ex["dataset"]
        results.append(metrics)

    return results


def compute_bitnet_cpp_summary(results: list) -> dict:
    """Compute aggregate speed metrics from bitnet.cpp results."""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {"error": "no valid results"}

    def safe_stats(values):
        if not values:
            return {}
        values_sorted = sorted(values)
        n = len(values_sorted)
        mean = sum(values) / n
        return {
            "mean": round(mean, 4),
            "median": round(values_sorted[n // 2], 4),
            "min": round(values_sorted[0], 4),
            "max": round(values_sorted[-1], 4),
            "std": round((sum((v - mean)**2 for v in values) / n) ** 0.5, 4),
        }

    prompt_tps = [r["prompt_tokens_per_sec"] for r in valid if "prompt_tokens_per_sec" in r]
    gen_tps = [r["gen_tokens_per_sec"] for r in valid if "gen_tokens_per_sec" in r]
    total_times = [r["total_wall_time_sec"] for r in valid if "total_wall_time_sec" in r]

    return {
        "n_valid": len(valid),
        "n_errors": len(results) - len(valid),
        "prompt_tokens_per_sec": safe_stats(prompt_tps),
        "gen_tokens_per_sec": safe_stats(gen_tps),
        "total_wall_time_sec": safe_stats(total_times),
        "inference_engine": "bitnet.cpp (CPU, i2_s quantization)",
    }


# ============================================================================
# Memory Measurement (bitnet.cpp process)
# ============================================================================

def measure_process_memory(llama_cli_path: str, gguf_path: str, prompt: str):
    """
    Measure peak RSS memory of the bitnet.cpp process.
    Since BitNet runs on CPU, GPU memory isn't relevant — RSS is the metric.
    """
    import resource

    # Use /usr/bin/time for accurate peak memory on Linux
    cmd = [
        "/usr/bin/time", "-v",
        llama_cli_path,
        "-m", gguf_path,
        "-p", prompt,
        "-n", "32",
        "--no-display-prompt",
        "-ngl", "0",
        "--temp", "0",
        "--log-disable",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60,
        )
        # Parse peak RSS from /usr/bin/time -v output
        rss_match = re.search(
            r"Maximum resident set size.*?:\s*(\d+)",
            result.stderr,
        )
        if rss_match:
            rss_kb = int(rss_match.group(1))
            return round(rss_kb / (1024 * 1024), 3)  # Convert to GB
    except Exception as e:
        print(f"  [WARN] Memory measurement failed: {e}")

    return None


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark BitNet b1.58 2B4T (dual-path: transformers + bitnet.cpp)"
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, required=True,
        help="Path to the LoRA checkpoint (the 'final' subdirectory)",
    )
    parser.add_argument(
        "--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--bitnet_dir", type=str, default=cfg.DEFAULT_BITNET_DIR,
        help="Path to the BitNet repository (containing setup_env.py and build/)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=cfg.DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--merged_dir", type=str, default=None,
        help="Path to save merged model (default: output_dir/bitnet-merged)",
    )
    parser.add_argument(
        "--skip_transformers", action="store_true",
        help="Skip transformers inference (use if already done)",
    )
    parser.add_argument(
        "--skip_bitnet_cpp", action="store_true",
        help="Skip bitnet.cpp benchmarking",
    )
    parser.add_argument(
        "--speed_n", type=int, default=cfg.BITNET_SPEED_BENCHMARK_N,
        help="Number of examples for speed benchmarking via bitnet.cpp",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.merged_dir is None:
        args.merged_dir = os.path.join(args.output_dir, "bitnet-merged")

    # ------------------------------------------------------------------
    # PATH 1: Transformers inference for accuracy
    # ------------------------------------------------------------------
    if not args.skip_transformers:
        model, tokenizer = load_bitnet_with_lora(args.checkpoint_dir)

        for dataset_name in ["spider", "bird"]:
            dev_path = os.path.join(args.data_dir, f"{dataset_name}_dev.jsonl")
            if not os.path.exists(dev_path):
                print(f"  [WARN] {dev_path} not found, skipping")
                continue

            examples = []
            with open(dev_path, "r") as f:
                for line in f:
                    if line.strip():
                        examples.append(json.loads(line))

            print(f"\n{'='*60}")
            print(f"Transformers inference: BitNet on {dataset_name} dev ({len(examples)} examples)")
            print(f"{'='*60}")

            results = generate_sql_transformers(model, tokenizer, examples)

            result_file = os.path.join(
                args.output_dir, f"bitnet_{dataset_name}_accuracy_results.jsonl"
            )
            with open(result_file, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")
            print(f"  Saved {len(results)} results to {result_file}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PATH 2: bitnet.cpp for speed/memory
    # ------------------------------------------------------------------
    if not args.skip_bitnet_cpp:
        # Step 2a: Merge LoRA into base model
        merge_and_save(args.checkpoint_dir, args.merged_dir)

        # Step 2b: Convert to GGUF
        gguf_path = convert_to_gguf(args.merged_dir, args.bitnet_dir)

        # Step 2c: Find llama-cli
        llama_cli = find_llama_cli(args.bitnet_dir)
        print(f"  Using llama-cli: {llama_cli}")

        # Step 2d: Measure memory
        dev_path = os.path.join(args.data_dir, "spider_dev.jsonl")
        sample_prompt = ""
        with open(dev_path, "r") as f:
            sample_prompt = json.loads(f.readline())["prompt"]

        memory_gb = measure_process_memory(llama_cli, gguf_path, sample_prompt)
        if memory_gb:
            print(f"  Peak RSS memory: {memory_gb} GB")

        # Step 2e: Speed benchmark on subset
        all_examples = []
        for dataset_name in ["spider", "bird"]:
            dev_path = os.path.join(args.data_dir, f"{dataset_name}_dev.jsonl")
            if os.path.exists(dev_path):
                with open(dev_path, "r") as f:
                    for line in f:
                        if line.strip():
                            all_examples.append(json.loads(line))

        speed_results = benchmark_bitnet_cpp(
            llama_cli, gguf_path, all_examples,
            n_examples=args.speed_n,
        )

        # Save speed results
        speed_file = os.path.join(args.output_dir, "bitnet_speed_results.jsonl")
        with open(speed_file, "w") as f:
            for r in speed_results:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved {len(speed_results)} speed results to {speed_file}")

        # Compute and save summary
        summary = compute_bitnet_cpp_summary(speed_results)
        summary["model"] = cfg.BITNET_MODEL_ID
        summary["precision"] = "1.58-bit (i2_s)"
        summary["gguf_path"] = gguf_path
        summary["peak_rss_memory_gb"] = memory_gb
        summary["timestamp"] = datetime.now().isoformat()

        summary_file = os.path.join(args.output_dir, "bitnet_speed_summary.json")
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*60}")
        print(f"BitNet speed summary:")
        if summary.get("prompt_tokens_per_sec"):
            print(f"  Prompt: {summary['prompt_tokens_per_sec'].get('mean', 'N/A')} tok/s (mean)")
        if summary.get("gen_tokens_per_sec"):
            print(f"  Generation: {summary['gen_tokens_per_sec'].get('mean', 'N/A')} tok/s (mean)")
        print(f"  Peak RSS memory: {memory_gb} GB")
        print(f"{'='*60}")

    print(f"\n{'='*60}")
    print(f"BitNet benchmarking complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
