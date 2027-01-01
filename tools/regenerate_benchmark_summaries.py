#!/usr/bin/env python3
"""Recompute benchmark summaries from per-example rows (E111 valid-TTFT fix).

llama.cpp rows whose prompt perf line was missing have zero input tokens,
TTFT and prefill rate. ``benchmark_engines.compute_metrics`` now excludes those
rows from TTFT/prefill/e2e means; this script applies the same aggregation to
already-saved benchmark artifacts without rerunning inference. The old summary
is preserved under ``summary_legacy_pre_E111`` for provenance.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from benchmark_engines import _summarize  # noqa: E402


def recompute(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("per_example") or []
    if not rows:
        raise ValueError(f"{path}: no per_example rows")
    valid = [r for r in rows
             if float(r.get("input_tokens") or 0) > 0
             and float(r.get("ttft_ms") or 0) > 0
             and float(r.get("prefill_tok_s") or 0) > 0]
    old = data.get("summary") or {}
    if "summary_legacy_pre_E111" not in data:
        data["summary_legacy_pre_E111"] = old
    summary = dict(old)
    summary.update({
        "first_token_latency_ms": _summarize([r.get("ttft_ms", 0) for r in valid]),
        "prefill_tok_s": _summarize([r.get("prefill_tok_s", 0) for r in valid]),
        "end_to_end_latency_ms": _summarize([r.get("total_time_ms", 0) for r in valid]),
        "decode_tok_s": _summarize([r.get("decode_tok_s", 0) for r in rows]),
        "peak_memory_gb": _summarize([r.get("peak_memory_gb", 0) for r in rows]),
        "n_valid_ttft": len(valid),
        "n_invalid_ttft": len(rows) - len(valid),
        "summary_note": "E111: TTFT/prefill/e2e means exclude zero-input/zero-TTFT rows; "
                        "decode/peak means use all rows",
    })
    data["summary"] = summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    args = ap.parse_args()
    for name in ("benchmark_llamacpp_bitnet.json",
                 "benchmark_llamacpp_bitnet_lora.json"):
        p = os.path.join(args.results_dir, name)
        if not os.path.isfile(p):
            print("missing", p)
            continue
        s = recompute(p)
        print(name, "valid", s["n_valid_ttft"], "invalid",
              s["n_invalid_ttft"], "TTFT",
              s["first_token_latency_ms"]["mean"], "prefill",
              s["prefill_tok_s"]["mean"])


if __name__ == "__main__":
    main()
