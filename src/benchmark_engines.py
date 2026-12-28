"""Contribution C — engine matrix benchmark harness (spec §6).

Same checkpoints, same fixed prompt list, same 3-warmup/greedy protocol across
HF eager (C1), HF ``torch.compile`` (C2), and llama.cpp ternary paths
(C4/C5).  The pure core (JSONL prompt parsing, per-call metric math, the
llama.cpp timing-line parser) is import-safe on a CPU-only machine; torch /
transformers / evaluate_spider are imported lazily only by the runtime paths.

CPU ternary engines run at ``-c 1024 --flash-attn on -t 2`` because the
default 2048 context OOMs Colab's 53 GB RAM (findings-v2 E4, Gate 5b).  That
context is dev-eval-lossless: Spider dev P99 prompt length is 890 tokens
(spec §6).

The llama-cli line parsed here is the exact Phase-0 Gate 5b output
(findings-v2 §2)::

    [ Prompt: 27.4 t/s | Generation: 12.4 t/s ]

Output JSON mirrors ``results/v1-t4/benchmark_*.json``: ``summary`` carries
mean/std/min/max/median blocks and ``per_example`` carries one row per call.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time

# Exact format observed on Colab CPU (findings-v2 Gate 5b):
#     "[ Prompt: 27.4 t/s | Generation: 12.4 t/s ]"
_LLAMACPP_RATE_RE = re.compile(
    r"\[\s*Prompt:\s*(?P<prompt>[0-9]+(?:\.[0-9]+)?)\s*t/s\s*"
    r"\|\s*Generation:\s*(?P<generation>[0-9]+(?:\.[0-9]+)?)\s*t/s\s*\]"
)
# Optional companion line from llama-cli's perf dump; used to recover the
# prompt-token count when available (never required).
_LLAMACPP_PROMPT_TOKENS_RE = re.compile(
    r"prompt eval time\s*=\s*(?P<ms>[0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*"
    r"(?P<tokens>[0-9]+)\s*tokens"
)

_PROMPT_KEYS = ("prompt", "text", "input", "question")
_PROMPT_FILENAMES = ("dev.jsonl", "spider_dev.jsonl", "val.jsonl",
                     "spider_val.jsonl")


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def _resolve_prompt_file(data_dir: str) -> str:
    """Accept a JSONL path or a directory containing a known split file."""
    if os.path.isfile(data_dir):
        return data_dir
    if os.path.isdir(data_dir):
        for name in _PROMPT_FILENAMES:
            candidate = os.path.join(data_dir, name)
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(
            f"no prompt JSONL in {data_dir!r} (looked for {_PROMPT_FILENAMES})"
        )
    raise FileNotFoundError(f"prompt source does not exist: {data_dir!r}")


def load_prompts(path: str) -> list:
    """Read prompt texts from a JSONL file (or a split directory).

    Each line is either a bare JSON string or an object carrying one of
    ``prompt`` / ``text`` / ``input`` / ``question`` — the shapes produced by
    ``prepare_spider`` and the evaluation loaders.  Empty lines are skipped.
    """
    resolved = _resolve_prompt_file(path)
    prompts = []
    with open(resolved, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{resolved}:{lineno}: invalid JSON") from exc
            if isinstance(row, str):
                text = row
            elif isinstance(row, dict):
                text = next(
                    (row[k] for k in _PROMPT_KEYS
                     if isinstance(row.get(k), str) and row[k].strip()),
                    None,
                )
                if text is None:
                    raise ValueError(
                        f"{resolved}:{lineno}: object has none of "
                        f"{_PROMPT_KEYS} as a non-empty string"
                    )
            else:
                raise ValueError(
                    f"{resolved}:{lineno}: expected string or object, "
                    f"got {type(row).__name__}"
                )
            prompts.append(text)
    if not prompts:
        raise ValueError(f"no prompts found in {resolved}")
    return prompts


# ---------------------------------------------------------------------------
# Metric math (pure)
# ---------------------------------------------------------------------------

def _summarize(values) -> dict:
    """mean/std/min/max/median with sample std (n-1), matching stats.py."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
                "median": 0.0}
    mean = sum(vals) / n
    if n > 1:
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    else:
        std = 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "median": round(statistics.median(vals), 4),
    }


def _call_rates(call: dict) -> tuple:
    """(decode_tok_s, prefill_tok_s, e2e_ms) for one per-call timing row."""
    decode_seconds = float(call["decode_seconds"])
    prefill_seconds = float(call["prefill_seconds"])
    decode_tokens = float(call["decode_tokens"])
    prefill_tokens = float(call["prefill_tokens"])
    ttft_ms = float(call["ttft_ms"])

    decode_tok_s = decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
    prefill_tok_s = (
        prefill_tokens / prefill_seconds if prefill_seconds > 0 else 0.0
    )
    return decode_tok_s, prefill_tok_s, ttft_ms + decode_seconds * 1000.0


def compute_metrics(calls: list) -> dict:
    """Aggregate per-call timings into per-path metrics.

    Each call must carry ``ttft_ms``, ``decode_tokens``, ``decode_seconds``,
    ``prefill_tokens``, ``prefill_seconds`` and may carry ``peak_mem_mb``.
    ``e2e_ms`` is TTFT plus decode time (the two phases generation spends
    wall-clock time in); prefill throughput is the first-token window only.
    """
    if not calls:
        raise ValueError("compute_metrics needs at least one call")

    ttft, decode, prefill, e2e, peak = [], [], [], [], []
    total_generated = 0
    total_input = 0
    n_valid_ttft = 0
    for i, call in enumerate(calls):
        missing = [
            k for k in ("ttft_ms", "decode_tokens", "decode_seconds",
                        "prefill_tokens", "prefill_seconds")
            if k not in call
        ]
        if missing:
            raise KeyError(f"call {i} missing keys: {missing}")
        dec_rate, pre_rate, end_to_end = _call_rates(call)
        # E108/E111: llm.cpp sometimes omits the prompt perf line; calls with
        # zero prompt tokens make TTFT/prefill unmeasurable. Do not let those
        # silent zeros drag down published means; count valid rows instead.
        has_prefill = (float(call.get("prefill_tokens") or 0) > 0
                       and float(call.get("prefill_seconds") or 0) > 0
                       and float(call.get("ttft_ms") or 0) > 0)
        if has_prefill:
            ttft.append(call["ttft_ms"])
            prefill.append(pre_rate)
            e2e.append(end_to_end)
            n_valid_ttft += 1
        decode.append(dec_rate)
        peak.append((call.get("peak_mem_mb") or 0.0) / 1024.0)
        total_generated += int(call["decode_tokens"])
        total_input += int(call["prefill_tokens"])

    return {
        "ttft_ms": _summarize(ttft),
        "decode_tok_s": _summarize(decode),
        "prefill_tok_s": _summarize(prefill),
        "e2e_ms": _summarize(e2e),
        "peak_memory_gb": _summarize(peak),
        "n_calls": len(calls),
        "n_valid_ttft": n_valid_ttft,
        "n_invalid_ttft": len(calls) - n_valid_ttft,
        "total_generated_tokens": total_generated,
        "total_input_tokens": total_input,
    }


def _per_example_row(call: dict, idx: int) -> dict:
    dec_rate, pre_rate, end_to_end = _call_rates(call)
    return {
        "input_tokens": int(call["prefill_tokens"]),
        "output_tokens": int(call["decode_tokens"]),
        "ttft_ms": round(float(call["ttft_ms"]), 2),
        "total_time_ms": round(end_to_end, 2),
        "prefill_tok_s": round(pre_rate, 2),
        "decode_tok_s": round(dec_rate, 2),
        "peak_memory_gb": round((call.get("peak_mem_mb") or 0.0) / 1024.0, 3),
        "generated_text": call.get("generated_text", ""),
        "example_idx": int(call.get("example_idx", idx)),
    }


def _measure_energy(fn, n_prompts):
    """Run ``fn`` under NVML power sampling and return (summary fields, calls).

    Energy is measured over the generation loop including the warmup prompts,
    because warmup is part of the engine's real cost in a serving loop; the
    scope string says so explicitly (spec §7). Sampling failures never fail the
    benchmark: ``stop()`` returns None and the fields become null.
    """
    from energy import NvmlSampler, energy_per_prompt, tokens_per_joule

    sampler = NvmlSampler().start()
    try:
        calls = fn()
    finally:
        sample = sampler.stop()

    scope = "generation loop incl. warmup prompts"
    fields = {"energy_j": None, "j_per_prompt": None, "energy_scope": scope}
    if sample is not None:
        tokens = sum(int(c.get("decode_tokens", 0)) for c in calls)
        fields.update({
            "energy_j": round(sample.joules, 3),
            "energy_samples": sample.samples,
            "energy_duration_s": round(sample.duration_s, 3),
            "mean_watts": round(sample.mean_watts, 3),
            "j_per_prompt": _round_or_none(
                energy_per_prompt(sample.joules, n_prompts)),
            "tokens_per_joule": _round_or_none(
                tokens_per_joule(tokens, sample.joules)),
        })
    fields["_calls"] = calls
    return fields


def _round_or_none(value):
    return None if value is None else round(float(value), 4)


def resolve_output_path(output_dir, path, model_type, output_file=None):
    """Where a benchmark result is written.

    E39: the default keeps the v1 name (`benchmark_<path>.json`), but phase2
    needs one file per (path, model) pair -- otherwise BitNet-eager and
    Qwen-eager both write `benchmark_hf_eager.json`, the second silently
    replaces the first, and the orchestrator's exists-check never matches.
    """
    return os.path.join(output_dir, output_file or f"benchmark_{path}.json")


def build_benchmark_payload(model_type: str, checkpoint: str, calls: list,
                            max_new_tokens: int = 128,
                            warmup_examples: int = 3,
                            note: str | None = None,
                            energy: dict | None = None) -> dict:
    """Build a benchmark JSON payload in the v1 ``benchmark_*.json`` schema.

    ``energy`` (spec §7) is merged into ``summary`` only when supplied, so the
    v1 schema stays byte-compatible for callers that do not sample power.
    """
    metrics = compute_metrics(calls)
    summary = {
        "model_type": model_type,
        "checkpoint": checkpoint,
        "num_examples": len(calls),
        "max_new_tokens": int(max_new_tokens),
        "warmup_examples": int(warmup_examples),
        "first_token_latency_ms": metrics["ttft_ms"],
        "end_to_end_latency_ms": metrics["e2e_ms"],
        "prefill_tok_s": metrics["prefill_tok_s"],
        "decode_tok_s": metrics["decode_tok_s"],
        "peak_memory_gb": metrics["peak_memory_gb"],
        "total_generated_tokens": metrics["total_generated_tokens"],
    }
    if note:
        summary["note"] = note
    if energy:
        summary.update(energy)
    return {
        "summary": summary,
        "per_example": [
            _per_example_row(call, i) for i, call in enumerate(calls)
        ],
    }


# ---------------------------------------------------------------------------
# llama.cpp path (C4/C5)
# ---------------------------------------------------------------------------

def parse_llamacpp_output(text: str):
    """Parse the ``[ Prompt: X t/s | Generation: Y t/s ]`` line.

    Returns ``{"prompt_tok_s", "decode_tok_s"}`` plus optional
    ``prompt_ms`` / ``prompt_tokens`` when llama-cli also dumped its perf
    summary; returns ``None`` when no rate line is present.  The last match
    wins if a transcript contains several runs.
    """
    if not text:
        return None
    matches = list(_LLAMACPP_RATE_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    parsed = {
        "prompt_tok_s": float(m.group("prompt")),
        "decode_tok_s": float(m.group("generation")),
    }
    prompt_matches = list(_LLAMACPP_PROMPT_TOKENS_RE.finditer(text))
    if prompt_matches:
        pm = prompt_matches[-1]
        parsed["prompt_ms"] = float(pm.group("ms"))
        parsed["prompt_tokens"] = int(pm.group("tokens"))
    return parsed


def run_llamacpp_path(binary: str, gguf_path: str, prompt: str,
                      n_predict: int, ctx: int = 1024,
                      lora_path: str | None = None) -> dict:
    """Run one llama-cli generation and parse its throughput line.

    Forced CPU-ternary flags (findings-v2 E4): ``-c 1024 --flash-attn on
    -t 2``.  The prompt is passed as an argv element (never a shell string).
    When ``lora_path`` is given, appends ``--lora <gguf>`` (A3 runtime LoRA).
    """
    cmd = [
        str(binary), "-m", str(gguf_path), "-p", str(prompt),
        "-n", str(int(n_predict)),
        "-c", str(int(ctx)), "--flash-attn", "on", "-t", "2",
        "--temp", "0", "--seed", "42",
    ]
    if lora_path:
        cmd += ["--lora", str(lora_path)]
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    wall_s = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama.cpp failed rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout)[-2000:]}"
        )
    parsed = parse_llamacpp_output(f"{proc.stdout}\n{proc.stderr}")
    if parsed is None:
        raise RuntimeError(
            "llama.cpp produced no '[ Prompt: ... t/s | Generation: ... t/s ]' "
            f"line; tail: {(proc.stdout or proc.stderr)[-1000:]}"
        )
    parsed["wall_s"] = wall_s
    parsed["returncode"] = proc.returncode
    parsed["stdout"] = proc.stdout
    parsed["stderr"] = proc.stderr
    return parsed


def calls_from_llamacpp(parsed: dict, n_predict: int,
                        example_idx: int = 0) -> dict:
    """Turn a parsed llama.cpp run into the shared per-call timing shape.

    llama-cli reports rates, not a TTFT timestamp.  When the perf dump gives
    the prompt-token count we use ``tokens / prompt_tok_s`` as the prefill
    window; otherwise we estimate it from wall time minus the decode window
    implied by the reported generation rate.  CPU paths have no VRAM reading.
    """
    prompt_rate = float(parsed.get("prompt_tok_s") or 0.0)
    decode_rate = float(parsed.get("decode_tok_s") or 0.0)
    decode_tokens = int(parsed.get("generated_tokens") or n_predict)
    decode_seconds = (
        decode_tokens / decode_rate if decode_rate > 0 else 0.0
    )

    prefill_tokens = int(parsed.get("prompt_tokens") or 0)
    if prefill_tokens and prompt_rate > 0:
        prefill_seconds = prefill_tokens / prompt_rate
    elif parsed.get("wall_s") is not None:
        prefill_seconds = max(float(parsed["wall_s"]) - decode_seconds, 0.0)
        prefill_tokens = int(round(prompt_rate * prefill_seconds))
    else:
        prefill_seconds = 0.0

    return {
        "ttft_ms": prefill_seconds * 1000.0,
        "decode_tokens": decode_tokens,
        "decode_seconds": decode_seconds,
        "prefill_tokens": prefill_tokens,
        "prefill_seconds": prefill_seconds,
        "peak_mem_mb": 0.0,
        "generated_text": "",
        "example_idx": example_idx,
    }


# ---------------------------------------------------------------------------
# HF paths (C1/C2)
# ---------------------------------------------------------------------------

def _sync(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_hf_path(model, tokenizer, prompts, engine: str = "eager",
                max_new_tokens: int = 128,
                max_seq_length: int = 2048) -> list:
    """Greedy HF generation with the evaluation stopping criteria.

    Uses ``evaluate_spider.get_sql_stopping_criteria`` verbatim (imported
    lazily, spec §6 / E17 parity) plus a non-stopping first-token stamp so
    TTFT and decode time can be separated.  Left padding is set explicitly
    because batch-size-1 prompts would otherwise silently inherit a training
    side.
    """
    if engine not in ("eager", "compile"):
        raise ValueError(f"engine must be 'eager' or 'compile', got {engine!r}")

    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    try:
        from evaluate_spider import get_sql_stopping_criteria
    except Exception as exc:  # pragma: no cover - runtime-only dependency path
        raise RuntimeError(
            "run_hf_path needs src/evaluate_spider.py importable "
            "(torch/transformers/peft installed and src/ on sys.path)"
        ) from exc

    class _FirstTokenStamp(StoppingCriteria):
        """Records when generation emits its first token; never stops."""

        def __init__(self):
            self.time = None

        def __call__(self, input_ids, scores, **kwargs):
            if self.time is None:
                self.time = time.perf_counter()
            return False

    if engine == "compile" and torch.cuda.is_available():
        try:
            model = torch.compile(model, dynamic=True)
            print("  [benchmark] torch.compile ENABLED")
        except Exception as exc:  # noqa: BLE001
            print(f"  [benchmark][WARN] torch.compile failed ({exc}); eager")

    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = getattr(model, "device", None)
    base_stop = list(get_sql_stopping_criteria(tokenizer))
    calls = []

    for idx, prompt in enumerate(prompts):
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=max_seq_length,
        )
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        stamp = _FirstTokenStamp()
        stopping = StoppingCriteriaList(base_stop + [stamp])
        _sync(torch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                stopping_criteria=stopping,
            )
        _sync(torch)
        ended = time.perf_counter()

        prompt_len = int(inputs["input_ids"].shape[1])
        generated = output[0][prompt_len:]
        decode_tokens = max(int(generated.shape[0]) - 1, 0)
        if stamp.time is not None:
            ttft_ms = max((stamp.time - started) * 1000.0, 0.0)
            decode_seconds = max(ended - stamp.time, 0.0)
        else:                      # EOS on the very first step / no tokens
            ttft_ms = (ended - started) * 1000.0
            decode_seconds = 0.0
            decode_tokens = 0
        peak_mem_mb = (
            torch.cuda.max_memory_allocated() / 1e6
            if torch.cuda.is_available() else 0.0
        )
        calls.append({
            "ttft_ms": ttft_ms,
            "decode_tokens": decode_tokens,
            "decode_seconds": decode_seconds,
            "prefill_tokens": prompt_len,
            # TTFT covers the prefill forward plus the first decode step;
            # using it as the prefill window is the standard approximation.
            "prefill_seconds": ttft_ms / 1000.0,
            "peak_mem_mb": peak_mem_mb,
            "generated_text": tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip(),
            "example_idx": idx,
        })
    return calls


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Engine-matrix benchmark for one deployment path (spec §6)"
    )
    ap.add_argument("--model_type", required=True,
                    choices=["bitnet", "qwen_4bit"])
    ap.add_argument("--checkpoint_dir", default=None,
                    help="LoRA checkpoint (required for HF paths)")
    ap.add_argument("--data_dir", required=True,
                    help="data dir containing dev.jsonl, or a JSONL path")
    ap.add_argument("--spider_db_dir", default="",
                    help="recorded for provenance only; no EX scoring here")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--output_file", default=None,
                    help="explicit output filename; defaults to "
                         "benchmark_<path>.json. phase2_runner passes "
                         "benchmark_<path>_<model_type>.json so that BitNet and "
                         "Qwen eager runs cannot overwrite each other (E39).")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--path", required=True,
                    choices=["hf_eager", "hf_compile", "llamacpp"])
    ap.add_argument("--engine_binary", default="llama-cli",
                    help="llama.cpp binary (llamacpp path)")
    ap.add_argument("--gguf", default=None,
                    help="GGUF model file (llamacpp path)")
    ap.add_argument("--lora", default=None,
                    help="optional LoRA adapter GGUF for runtime LoRA (A3)")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    args = ap.parse_args(argv)

    if args.n <= 0:
        raise SystemExit("--n must be positive")
    if args.path == "llamacpp" and not args.gguf:
        raise SystemExit("--gguf is required for --path llamacpp")
    if args.path != "llamacpp" and not args.checkpoint_dir:
        raise SystemExit("--checkpoint_dir is required for HF paths")

    prompts = load_prompts(args.data_dir)
    if len(prompts) <= args.warmup:
        raise SystemExit(
            f"need more than {args.warmup} prompts, got {len(prompts)}"
        )
    wanted = prompts[: args.warmup + args.n]

    if args.path == "llamacpp":
        for prompt in wanted[: args.warmup]:
            run_llamacpp_path(args.engine_binary, args.gguf, prompt,
                              args.max_new_tokens, lora_path=args.lora)
        calls = [
            calls_from_llamacpp(
                run_llamacpp_path(args.engine_binary, args.gguf, prompt,
                                  args.max_new_tokens, lora_path=args.lora),
                args.max_new_tokens, i,
            )
            for i, prompt in enumerate(wanted[args.warmup:])
        ]
        checkpoint = args.gguf
        # CPU path: nvidia-smi would read an idle GPU, so attributing those
        # watts to llama.cpp would be a fabricated number (spec §7).
        energy = {"energy_j": None, "j_per_prompt": None,
                  "energy_scope": "not sampled (CPU path)"}
    else:
        # Lazy: model download / CUDA only on the benchmark host.
        from evaluate_spider import load_model
        # E99: load eager here; run_hf_path applies torch.compile once for
        # engine=="compile". load_model(engine="compile") already compiles,
        # and compiling the resulting OptimizedModule again returns a
        # function without .generate (AttributeError observed 18:02 UTC).
        engine = "compile" if args.path == "hf_compile" else "eager"
        model, tokenizer = load_model(
            args.checkpoint_dir, args.model_type, engine="eager"
        )
        energy = _measure_energy(
            lambda: run_hf_path(model, tokenizer, wanted, engine=engine,
                                max_new_tokens=args.max_new_tokens),
            n_prompts=len(wanted),
        )
        all_calls = energy.pop("_calls")
        calls = all_calls[args.warmup:]
        checkpoint = args.checkpoint_dir

    payload = build_benchmark_payload(
        model_type=args.model_type,
        checkpoint=checkpoint,
        calls=calls,
        max_new_tokens=args.max_new_tokens,
        warmup_examples=args.warmup,
        # E45: without --lora this path times the base TQ2_0 GGUF; say so in
        # the artifact instead of letting a reader assume fine-tuned timing.
        note=(
            (f"TQ2_0 base + runtime LoRA GGUF ({os.path.basename(args.lora)}); "
             "A3 escape path; greedy (--temp 0 --seed 42); fixed-length "
             "generation without stop strings"
             if args.path == "llamacpp" and args.lora else
             "base TQ2_0 GGUF, no LoRA merged; timing only; greedy; "
             "fixed-length generation without stop strings"
             if args.path == "llamacpp" else None)),
        energy=energy,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = resolve_output_path(args.output_dir, args.path,
                                   args.model_type, args.output_file)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    s = payload["summary"]
    print(f"\n{args.path}: {s['num_examples']} examples -> {out_path}")
    print(f"  TTFT       {s['first_token_latency_ms']['mean']:.2f} ms")
    print(f"  prefill    {s['prefill_tok_s']['mean']:.2f} tok/s")
    print(f"  decode     {s['decode_tok_s']['mean']:.2f} tok/s")
    print(f"  e2e        {s['end_to_end_latency_ms']['mean']:.2f} ms")
    print(f"  peak VRAM  {s['peak_memory_gb']['mean']:.2f} GB")
    return payload


if __name__ == "__main__":
    main()
