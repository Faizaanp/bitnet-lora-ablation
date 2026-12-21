#!/usr/bin/env python3
"""Automated consistency checks between artifacts, tables and paper claims.

Checks (when the corresponding artifacts exist):
  1. Every Stage E full-dev summary has n=1034, 0 ex_timeouts, 0 db_missing,
     and its checkpoint matches the best-epoch save implied by the run's
     eval_history.json (when available locally).
  2. If b2/seed_aggregate.json exists, its mean/std match values recomputed
     from the finalist eval_summary_dev.json files.
  3. If b2/stats_pairs_all.json exists, it covers 3 seed pairs and has CIs.
  4. With --strict, generated docs/tables/*.md contain no PENDING marker.

Exit 0 when all checks pass; 1 when any inconsistency is found.
"""
import argparse
import glob
import json
import math
import os
import sys

FINALISTS = [
    ("bitnet_r32_all_lr1e4", "bitnet", "bitnet_r32_all_lr1e4"),
    ("bitnet_best_all_r32_1e-4_seed123", "bitnet",
     "bitnet_best_all_r32_1e-4_seed123"),
    ("bitnet_best_all_r32_1e-4_seed456", "bitnet",
     "bitnet_best_all_r32_1e-4_seed456"),
    ("qwen_4bit_seed42", "qwen_4bit", "qwen_4bit_seed42"),
    ("qwen_4bit_seed123", "qwen_4bit", "qwen_4bit_seed123"),
    ("qwen_4bit_seed456", "qwen_4bit", "qwen_4bit_seed456"),
]


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def expected_epoch(hist_path):
    h = _load(hist_path)
    if not h:
        return None
    best = max(h, key=lambda r: r.get("val_ex", -1))
    return best.get("epoch")


def check_stage_e(results_dir, errors):
    b2 = os.path.join(results_dir, "b2")
    for label, _mt, hist_label in FINALISTS:
        sp = os.path.join(b2, label, "eval_summary_dev.json")
        if not os.path.isfile(sp):
            continue
        s = _load(sp)
        if not s:
            errors.append(f"{label}: eval_summary_dev.json unparseable")
            continue
        if s.get("total_examples") != 1034:
            errors.append(f"{label}: total_examples={s.get('total_examples')} != 1034")
        if s.get("ex_timeouts") != 0:
            errors.append(f"{label}: ex_timeouts={s.get('ex_timeouts')} != 0")
        if s.get("db_missing") != 0:
            errors.append(f"{label}: db_missing={s.get('db_missing')} != 0")
        hist = os.path.join(results_dir, "b1_histories", hist_label,
                            "eval_history.json")
        ep = expected_epoch(hist)
        ckpt = os.path.basename(str(s.get("checkpoint", "")))
        if ep is not None and ckpt != f"checkpoint_epoch{ep}":
            errors.append(
                f"{label}: checkpoint={ckpt} but eval_history best epoch={ep}")


def check_aggregate(results_dir, errors):
    b2 = os.path.join(results_dir, "b2")
    agg = _load(os.path.join(b2, "seed_aggregate.json"))
    if not agg:
        return
    for mt in ("bitnet", "qwen_4bit"):
        vals_ex, vals_em = [], []
        for label, model_type, _h in FINALISTS:
            if model_type != mt:
                continue
            s = _load(os.path.join(b2, label, "eval_summary_dev.json"))
            if s:
                vals_ex.append(float(s["execution_accuracy"]))
                vals_em.append(float(s["exact_match"]))
        if not vals_ex:
            continue
        for field, vals in (("execution_accuracy", vals_ex),
                            ("exact_match", vals_em)):
            a = (agg.get(mt) or {}).get(field) or {}
            if "mean" not in a:
                errors.append(f"aggregate {mt}/{field}: missing mean")
                continue
            mean = sum(vals) / len(vals)
            if abs(mean - a["mean"]) > 0.02:
                errors.append(
                    f"aggregate {mt}/{field} mean={a['mean']} but recomputed "
                    f"{mean:.4f} from {len(vals)} summaries")
            std = (math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
                   if len(vals) > 1 else 0.0)
            if "std" in a and abs(std - a["std"]) > 0.02:
                errors.append(
                    f"aggregate {mt}/{field} std={a['std']} but recomputed "
                    f"{std:.4f}")


def check_pairs_all(results_dir, errors):
    p = _load(os.path.join(results_dir, "b2", "stats_pairs_all.json"))
    if not p:
        return
    if p.get("n_seeds") != 3:
        errors.append(f"stats_pairs_all n_seeds={p.get('n_seeds')} != 3")
    h = p.get("hierarchical") or {}
    for k in ("delta", "p_value", "ci_low", "ci_high"):
        if k not in h:
            errors.append(f"stats_pairs_all hierarchical missing {k}")


def check_tables(tables_dir, errors, strict=False):
    if not strict:
        return
    for p in sorted(glob.glob(os.path.join(tables_dir, "table*.md"))):
        txt = open(p, encoding="utf-8").read()
        if "PENDING" in txt:
            errors.append(f"{os.path.basename(p)} still contains PENDING")


def run_checks(results_dir="results/v2", tables_dir="docs/tables",
               strict=False):
    errors = []
    check_stage_e(results_dir, errors)
    check_aggregate(results_dir, errors)
    check_pairs_all(results_dir, errors)
    check_tables(tables_dir, errors, strict=strict)
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--tables_dir", default="docs/tables")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    errs = run_checks(a.results_dir, a.tables_dir, strict=a.strict)
    if errs:
        print("INCONSISTENCIES:")
        for e in errs:
            print(" -", e)
        return 1
    print("consistency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
