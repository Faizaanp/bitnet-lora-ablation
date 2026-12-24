#!/usr/bin/env python3
"""Phase-3 multi-task reporting from runtime artifacts (no GPU, no network).

Reads results/v2/phase3/{phase3_val_metrics,phase3_metrics,phase3_zero_shot}.json
plus saved per-example results and emits:

  docs/tables/table10_multitask.md
  docs/tables/table11_extraction_failures.md

Selection is validated against the validation-split metrics (winner config per
task/model, seed 42); test metrics for that config are aggregated over seeds
42/123/456. Zero-shot baselines come from the same 200-example task test
subsets. All percentages are rendered from artifacts, never recomputed in the
paper by hand.
"""
import argparse
import glob
import json
import os
import re
import statistics

PENDING = "PENDING"
METRIC_KEY = {"extraction": "entity_f1", "classification": "accuracy"}
METRIC_LABEL = {"extraction": "entity F1", "classification": "accuracy"}
MODELS = ["bitnet", "qwen_4bit"]
TASKS = ["extraction", "classification"]
SEEDS = [42, 123, 456]
_RUN_RE = re.compile(
    r"^(?P<task>[a-z0-9]+)_(?P<model>.+?)_r(?P<rank>\d+)"
    r"_(?P<mods>attn|all|mlp)_seed(?P<seed>\d+)$")


def _load(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _pct(v, nd=1):
    if v is None:
        return PENDING
    return f"{float(v) * 100:.{nd}f}%"


def _pp(v, nd=1):
    if v is None:
        return PENDING
    return f"{float(v) * 100:+.{nd}f} pp"


def _mean_std(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None, None
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def parse_run_label(label):
    m = _RUN_RE.match(label or "")
    if not m:
        return None
    d = m.groupdict()
    d["rank"] = int(d["rank"])
    d["seed"] = int(d["seed"])
    return d


def winner_configs(val_rows):
    """Best seed-42 validation metric per (task, model) -> config dict."""
    best = {}
    for r in val_rows or []:
        if r.get("seed") != 42:
            continue
        task, model = r.get("task"), r.get("model")
        key = METRIC_KEY.get(task)
        if not model or not key:
            continue
        val = r.get(key)
        if val is None:
            continue
        k = (task, model)
        if k not in best or float(val) > float(best[k]["value"]):
            best[k] = {"value": float(val), "rank": r.get("rank"),
                       "mods": r.get("mods"), "run": r.get("run")}
    return best


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def table_multitask(val_rows, test_rows, zero_rows):
    winners = winner_configs(val_rows)
    zmap = {(r.get("task"), r.get("model")): r
            for r in (zero_rows or []) if r.get("task") and r.get("model")}
    headers = ["task", "metric", "model", "val-selected config",
               "val (n=100)", "test mean ± s.d. (3 seeds)",
               "zero-shot", "Δ vs zero-shot", "test n", "per-seed test"]
    body = []
    for task in TASKS:
        key = METRIC_KEY[task]
        for model in MODELS:
            w = winners.get((task, model))
            rows_match = [r for r in (test_rows or [])
                          if r.get("task") == task and r.get("model") == model
                          and w and r.get("rank") == w["rank"]
                          and r.get("mods") == w["mods"]]
            rows_match.sort(key=lambda r: r.get("seed", 0))
            vals = [r.get(key) for r in rows_match]
            n = rows_match[0].get("n_examples") if rows_match else None
            mean, std = _mean_std(vals)
            z = zmap.get((task, model))
            zval = z.get(key) if z else None
            delta = (mean - float(zval)) if (mean is not None
                                             and zval is not None) else None
            per_seed = ", ".join(
                f"{r.get('seed')}: {_pct(r.get(key))}" for r in rows_match)
            body.append([
                task, METRIC_LABEL[task], model,
                f"r{w['rank']}/{w['mods']}" if w else PENDING,
                _pct(w["value"]) if w else PENDING,
                (f"{_pct(mean)} ± {std * 100:.1f} pp" if mean is not None
                 else PENDING),
                _pct(zval) if zval is not None else PENDING,
                _pp(delta), n if n is not None else PENDING,
                per_seed or PENDING,
            ])
    table = _table(headers, body)
    return table + (
        "\n\n_Val-selected config = best seed-42 model on the 100-example "
        "validation split (`phase3_val_metrics.json`); test = same config "
        "retrained at seeds 42/123/456 on the 200-example task test subset "
        "(`phase3_metrics.json`). Zero-shot = base model with no adapters on "
        "the same 200-example test subset (`phase3_zero_shot.json`). "
        "Extraction reports micro entity F1; classification reports exact "
        "label accuracy after normalization._")


def _norm_entities(ents):
    return {(str(e.get("type", "")).strip().upper(),
             " ".join(str(e.get("text", "")).split()))
            for e in (ents or []) if isinstance(e, dict)}


def classify_extraction_failure(record):
    """Primary failure category for one extraction per-example record."""
    gold = _norm_entities(record.get("gold"))
    pred = record.get("pred")
    if pred is None:
        return "json_parse_failure"
    pred_set = _norm_entities(pred)
    if pred_set == gold:
        return "exact"
    gold_by_text = {}
    for t, s in gold:
        gold_by_text.setdefault(s.lower(), set()).add(t)
    pred_by_text = {}
    for t, s in pred_set:
        pred_by_text.setdefault(s.lower(), set()).add(t)
    # Same surface text, different entity type.
    for text in set(gold_by_text) & set(pred_by_text):
        if gold_by_text[text] != pred_by_text[text]:
            return "type_error"
    # Overlapping boundary: one predicted surface is a substring of a gold
    # surface (or vice versa), or they share a leading/trailing token.
    for g in gold_by_text:
        for p in pred_by_text:
            if not g or not p:
                continue
            if g in p or p in g:
                return "span_boundary_error"
            gw, pw = g.split(), p.split()
            if gw and pw and (gw[0] == pw[0] or gw[-1] == pw[-1]):
                return "span_boundary_error"
    return "other_error"


def table_extraction_failures(phase3_dir, test_rows):
    """Table 11: extraction failure modes for winning configs, all seeds."""
    headers = ["model", "seeds", "examples", "exact", "JSON parse failure",
               "type error", "span-boundary error", "other error",
               "parse failure rate"]
    body = []
    for model in MODELS:
        labels = []
        for r in test_rows or []:
            if r.get("task") != "extraction" or r.get("model") != model:
                continue
            label = r.get("run")
            if not label:
                continue
            if os.path.isfile(os.path.join(
                    phase3_dir, f"{label}_task_eval_results.json")):
                labels.append(label)
        labels = sorted(set(labels))
        counts = {"exact": 0, "json_parse_failure": 0, "type_error": 0,
                  "span_boundary_error": 0, "other_error": 0}
        total = 0
        for label in labels:
            recs = _load(os.path.join(
                phase3_dir, f"{label}_task_eval_results.json")) or []
            for rec in recs:
                total += 1
                counts[classify_extraction_failure(rec)] += 1
        n = len(labels)
        rate = (counts["json_parse_failure"] / total
                if total else None)
        body.append([
            model, n if n else PENDING, total if total else PENDING,
            counts["exact"], counts["json_parse_failure"],
            counts["type_error"], counts["span_boundary_error"],
            counts["other_error"], _pct(rate) if rate is not None else PENDING,
        ])
    table = _table(headers, body)
    return table + (
        "\n\n_Failure categories are assigned per example in priority order: "
        "JSON parse failure (no parseable entity list) > same surface text "
        "with wrong entity type > overlapping span boundary (substring or "
        "shared leading/trailing token) > other error. A perfect prediction "
        "is counted as exact. Counts aggregate the val-selected winner "
        "configs across all available seeds._")


def build(results_dir):
    p3 = os.path.join(results_dir, "phase3")
    val = _load(os.path.join(p3, "phase3_val_metrics.json")) or []
    test = _load(os.path.join(p3, "phase3_metrics.json")) or []
    zero = _load(os.path.join(p3, "phase3_zero_shot.json")) or []
    return {
        "table10_multitask.md": (
            "## Table 10 — Multi-task transfer (CoNLL-2003-as-JSON and "
            "Banking77)\n\n" + table_multitask(val, test, zero)),
        "table11_extraction_failures.md": (
            "## Table 11 — Extraction failure modes (winner configs, "
            "seed 42/123/456)\n\n" + table_extraction_failures(p3, test)),
    }


def main():
    ap = argparse.ArgumentParser(description="Emit Phase-3 tables")
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--out_dir", default="docs/tables")
    args = ap.parse_args()
    tables = build(args.results_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, content in tables.items():
        with open(os.path.join(args.out_dir, name), "w",
                  encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")
    n_pending = sum(1 for c in tables.values() if PENDING in c)
    print(f"wrote {len(tables)} files to {args.out_dir} "
          f"({n_pending} still contain {PENDING})")


if __name__ == "__main__":
    main()
