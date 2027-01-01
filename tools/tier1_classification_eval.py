#!/usr/bin/env python3
"""Tier-1 extra classification evaluations on Banking77 (GPU runtime).

Modes:
  test200 : evaluate the tied Qwen r4/all seed42 classifier on the same
            seed-42 200-example test subset used in Phase-3 (tie sensitivity).
  full    : evaluate the six val-selected winner classifiers + tied Qwen
            r4/all seed42 on the full 3,080-row Banking77 test split;
            optional --zero_shot adds the two base models.

Uses saved Phase-3 adapters under /content/runs_phase3/<run>/final and the
corrected /content/data/classification_test.jsonl. Outputs go to --out-dir.
"""
import argparse
import gc
import json
import os
import sys

import importlib.util

REPO = "/content/bitnet_v2" if os.path.isdir("/content/bitnet_v2") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "phase3_runner", os.path.join(REPO, "notebooks", "phase3_runner.py"))
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)

RUNS = "/content/runs_phase3"
DATA = "/content/data"
WINNERS = [
    ("classification_bitnet_r16_all_seed42", "bitnet", 16, "all", 42),
    ("classification_bitnet_r16_all_seed123", "bitnet", 16, "all", 123),
    ("classification_bitnet_r16_all_seed456", "bitnet", 16, "all", 456),
    ("classification_qwen_4bit_r16_attn_seed42", "qwen_4bit", 16, "attn", 42),
    ("classification_qwen_4bit_r16_attn_seed123", "qwen_4bit", 16, "attn", 123),
    ("classification_qwen_4bit_r16_attn_seed456", "qwen_4bit", 16, "attn", 456),
]
TIE = ("classification_qwen_4bit_r4_all_seed42", "qwen_4bit", 4, "all", 42)


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test200", "full"], required=True)
    ap.add_argument("--out_dir", default="/content/results/tier1")
    ap.add_argument("--zero_shot", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_rows(os.path.join(DATA, "classification_test.jsonl"))
    if args.mode == "test200":
        examples = p3._select_examples(rows, 200, seed=42)
        runs = [TIE]
        tag = "test200"
    else:
        examples = rows
        runs = WINNERS + [TIE]
        tag = "test3080"
    labels = sorted({e["gold"] for e in examples})
    print(f"mode={args.mode} n={len(examples)} labels={len(labels)}", flush=True)
    model = tokenizer = None
    loaded_for = None
    for run, mt, rank, mods, seed in runs:
        out_summary = os.path.join(args.out_dir, f"{run}_{tag}.json")
        out_results = os.path.join(args.out_dir, f"{run}_{tag}_results.json")
        if os.path.isfile(out_summary):
            print("skip existing", run, flush=True)
            continue
        ckpt = os.path.join(RUNS, run, "final")
        if not os.path.isdir(ckpt):
            raise SystemExit(f"missing checkpoint {ckpt}")
        if loaded_for != (mt, ckpt):
            if model is not None:
                del model
                model = tokenizer = None
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            model, tokenizer = p3._load_eval_model(ckpt, mt)
            loaded_for = (mt, ckpt)
        print("evaluating", run, mt, flush=True)
        metric, records = p3._score_examples(
            "classification", model, tokenizer, mt, examples)
        summary = {
            "run": run, "task": "classification", "model": mt,
            "rank": rank, "mods": mods, "seed": seed,
            "split": "test", "subset": tag, "n_examples": len(examples),
            "checkpoint": ckpt,
            "checkpoint_selection_basis": "final-epoch artifact",
            "n_labels_present": len(labels),
            "tier1_extra_eval": True,
            **metric,
        }
        with open(out_results, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        with open(out_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("RESULT", run, metric, flush=True)
    if args.mode == "full" and args.zero_shot:
        for mt in ("bitnet", "qwen_4bit"):
            out_summary = os.path.join(args.out_dir,
                                       f"zero_shot_{mt}_classification_{tag}.json")
            out_results = out_summary[:-5] + "_results.json"
            if os.path.isfile(out_summary):
                print("skip existing zero-shot", mt, flush=True)
                continue
            if model is not None:
                del model
                model = tokenizer = None
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            model, tokenizer = p3._load_eval_model("", mt, zero_shot=True)
            loaded_for = None
            print("evaluating zero-shot", mt, flush=True)
            metric, records = p3._score_examples(
                "classification", model, tokenizer, mt, examples)
            summary = {
                "run": f"zero_shot_{mt}_classification", "task": "classification",
                "model": mt, "rank": None, "mods": None, "seed": None,
                "zero_shot": True, "split": "test", "subset": tag,
                "n_examples": len(examples), "checkpoint": None,
                "n_labels_present": len(labels), "tier1_extra_eval": True,
                **metric,
            }
            with open(out_results, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            with open(out_summary, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("RESULT zero-shot", mt, metric, flush=True)


if __name__ == "__main__":
    main()
