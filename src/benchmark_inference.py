"""
Unified inference benchmark for BitNet and Qwen.

Standardized throughput/latency measurement protocol (§16 of the plan):
    - Same input prompts
    - Same max output tokens
    - Same decoding strategy
    - Same warmup runs
    - Same batch size

Usage:
    # BitNet via transformers (GPU)
    python benchmark_inference.py \\
        --model_type bitnet \\
        --checkpoint_dir runs/bitnet_r8_all_lr1e4/final \\
        --data_dir /kaggle/working/data \\
        --output_dir /kaggle/working/results

    # Qwen 4-bit via transformers (GPU)
    python benchmark_inference.py \\
        --model_type qwen_4bit \\
        --checkpoint_dir runs/qwen_4bit_matched/final \\
        --data_dir /kaggle/working/data \\
        --output_dir /kaggle/working/results

Outputs:
    benchmark_{model_type}.json   — per-example + aggregate timing metrics
"""

import argparse
import json
import os
import time

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import config as cfg


def load_model(checkpoint_dir: str, model_type: str):
    """Load base model + LoRA adapter for benchmarking."""
    print(f"\nLoading {model_type} for benchmarking...")

    if model_type == "bitnet":
        model = AutoModelForCausalLM.from_pretrained(
            cfg.BITNET_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.BITNET_MODEL_ID, fix_mistral_regex=True)
    elif model_type == "qwen_4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.QWEN_MODEL_ID, quantization_config=bnb_config,
            torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation="eager", trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.QWEN_MODEL_ID, trust_remote_code=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    tokenizer.padding_side = "left"

    return model, tokenizer


def benchmark_single(model, tokenizer, prompt: str, max_new_tokens: int):
    """Benchmark a single generation with detailed timing."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=cfg.DEFAULT_MAX_SEQ_LENGTH).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # Time to first token (TTFT) — generate just 1 token
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(
            **inputs, max_new_tokens=1, do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0

    # Full generation
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0

    output_len = outputs.shape[1] - input_len
    peak_memory = torch.cuda.max_memory_allocated() / (1024**3)

    generated = tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True,
    ).strip()

    # Approximate prefill vs decode
    if output_len > 1 and total_time > ttft:
        decode_time = total_time - ttft
        decode_tok_s = (output_len - 1) / decode_time if decode_time > 0 else 0
    else:
        decode_tok_s = 0

    prefill_tok_s = input_len / ttft if ttft > 0 else 0

    return {
        "input_tokens": input_len,
        "output_tokens": output_len,
        "ttft_ms": round(ttft * 1000, 2),
        "total_time_ms": round(total_time * 1000, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_tok_s": round(decode_tok_s, 1),
        "peak_memory_gb": round(peak_memory, 3),
        "generated_text": generated,
    }


def run_benchmark(args):
    """Run the full benchmark suite."""
    print(f"\n{'='*60}")
    print(f"Inference Benchmark — {args.model_type}")
    print(f"{'='*60}")

    model, tokenizer = load_model(args.checkpoint_dir, args.model_type)

    # Load eval examples
    eval_path = os.path.join(args.data_dir, "spider_dev.jsonl")
    examples = []
    with open(eval_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    # Use subset for benchmarking
    n = min(args.num_examples, len(examples))
    examples = examples[:n]

    print(f"  Benchmarking {n} examples")
    print(f"  Warmup: {args.warmup} examples (excluded from metrics)")

    # Warmup (excluded from metrics)
    for i in range(min(args.warmup, len(examples))):
        _ = benchmark_single(model, tokenizer, examples[i]["prompt"], args.max_new_tokens)
        print(f"  Warmup {i+1}/{args.warmup} done")

    # Timed runs
    results = []
    for i in range(len(examples)):
        if (i + 1) % 20 == 0:
            print(f"  Benchmarking {i+1}/{n}...")
        result = benchmark_single(model, tokenizer, examples[i]["prompt"], args.max_new_tokens)
        result["example_idx"] = i
        results.append(result)

    # Aggregate statistics
    ttfts = [r["ttft_ms"] for r in results]
    totals = [r["total_time_ms"] for r in results]
    prefills = [r["prefill_tok_s"] for r in results if r["prefill_tok_s"] > 0]
    decodes = [r["decode_tok_s"] for r in results if r["decode_tok_s"] > 0]
    memories = [r["peak_memory_gb"] for r in results]

    def stats(values):
        if not values:
            return {"mean": 0, "std": 0, "min": 0, "max": 0, "median": 0}
        import statistics
        return {
            "mean": round(statistics.mean(values), 2),
            "std": round(statistics.stdev(values), 2) if len(values) > 1 else 0,
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "median": round(statistics.median(values), 2),
        }

    summary = {
        "model_type": args.model_type,
        "checkpoint": args.checkpoint_dir,
        "num_examples": len(results),
        "max_new_tokens": args.max_new_tokens,
        "warmup_examples": args.warmup,
        "first_token_latency_ms": stats(ttfts),
        "end_to_end_latency_ms": stats(totals),
        "prefill_tok_s": stats(prefills),
        "decode_tok_s": stats(decodes),
        "peak_memory_gb": stats(memories),
        "total_generated_tokens": sum(r["output_tokens"] for r in results),
    }

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"benchmark_{args.model_type}.json")
    with open(output_path, "w") as f:
        json.dump({"summary": summary, "per_example": results}, f, indent=2)

    # Print
    print(f"\n{'='*60}")
    print(f"BENCHMARK RESULTS — {args.model_type}")
    print(f"{'='*60}")
    print(f"  First-token latency: {summary['first_token_latency_ms']['mean']:.1f} ± "
          f"{summary['first_token_latency_ms']['std']:.1f} ms")
    print(f"  End-to-end latency:  {summary['end_to_end_latency_ms']['mean']:.1f} ± "
          f"{summary['end_to_end_latency_ms']['std']:.1f} ms")
    print(f"  Prefill throughput:  {summary['prefill_tok_s']['mean']:.1f} tok/s")
    print(f"  Decode throughput:   {summary['decode_tok_s']['mean']:.1f} tok/s")
    print(f"  Peak memory:         {summary['peak_memory_gb']['mean']:.2f} GB")
    print(f"  Results saved to: {output_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Unified inference benchmark for BitNet and Qwen"
    )
    parser.add_argument("--model_type", type=str, required=True,
                        choices=["bitnet", "qwen_4bit"])
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=cfg.DEFAULT_RESULTS_DIR)
    parser.add_argument("--num_examples", type=int, default=cfg.BENCHMARK_N)
    parser.add_argument("--max_new_tokens", type=int, default=cfg.DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--warmup", type=int, default=cfg.WARMUP_EXAMPLES)

    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
