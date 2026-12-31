#!/usr/bin/env python3
"""Per-example analyses from Stage E + zero-shot full-dev results (P1-1/P1-2).

Reads results/v2/b2/<label>/eval_results_dev.json for finalists that exist
and the zero-shot baselines, writes results/v2/b2/analysis_summary.json and
docs/tables/analysis_summary.md. Pure CPU, no GPU.
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

PAIRS = [
    ("bitnet_r32_all_lr1e4", "bitnet", 42, "zero_shot_bitnet"),
    ("bitnet_best_all_r32_1e-4_seed123", "bitnet", 123, "zero_shot_bitnet"),
    ("bitnet_best_all_r32_1e-4_seed456", "bitnet", 456, "zero_shot_bitnet"),
    ("qwen_4bit_seed42", "qwen_4bit", 42, "zero_shot_qwen_4bit"),
    ("qwen_4bit_seed123", "qwen_4bit", 123, "zero_shot_qwen_4bit"),
    ("qwen_4bit_seed456", "qwen_4bit", 456, "zero_shot_qwen_4bit"),
]

STRATA = {
    "join": r"\bJOIN\b",
    "group_by": r"\bGROUP\s+BY\b",
    "order_by": r"\bORDER\s+BY\b",
    "having": r"\bHAVING\b",
    "set_op": r"\b(UNION|INTERSECT|EXCEPT)\b",
    "subquery": r"\([^)]*SELECT",
}


def load_rows(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def strata_of(gold_sql):
    return [name for name, pat in STRATA.items()
            if re.search(pat, str(gold_sql or ""), re.IGNORECASE)]


def gain_over_base(finalist, base):
    by_idx = {int(r["idx"]): r for r in finalist}
    b_by = {int(r["idx"]): r for r in base}
    common = sorted(set(by_idx) & set(b_by))
    both = f_only = b_only = neither = 0
    for i in common:
        f = bool(by_idx[i].get("execution_match"))
        b = bool(b_by[i].get("execution_match"))
        if f and b:
            both += 1
        elif f:
            f_only += 1
        elif b:
            b_only += 1
        else:
            neither += 1
    n = len(common)
    return {
        "n": n, "both_correct": both, "finalist_only": f_only,
        "base_only": b_only, "neither": neither,
        "base_ex": round((both + b_only) / n * 100, 2) if n else 0.0,
        "finalist_ex": round((both + f_only) / n * 100, 2) if n else 0.0,
        "gain_pp": round((f_only - b_only) / n * 100, 2) if n else 0.0,
    }


def analyze_model(rows_by_seed, zero_shot):
    """rows_by_seed: {seed: rows}; zero_shot: rows or None."""
    out = {"seeds": {}, "stability": {}, "strata": {}, "difficulty": {}}
    idx_sets = {}
    for seed, rows in sorted(rows_by_seed.items()):
        ex = sum(1 for r in rows if r.get("execution_match"))
        em = sum(1 for r in rows if r.get("exact_match"))
        n = len(rows)
        rec = {
            "n": n, "ex_correct": ex,
            "ex": round(ex / n * 100, 2) if n else 0.0,
            "em": round(em / n * 100, 2) if n else 0.0,
            "empty_pred": sum(1 for r in rows if not str(r.get("pred_sql", "")).strip()),
            "max_gen_chars": max((len(str(r.get("generated_raw", ""))) for r in rows), default=0),
        }
        if zero_shot is not None:
            rec["gain_vs_zero_shot"] = gain_over_base(rows, zero_shot)
        out["seeds"][str(seed)] = rec
        idx_sets[seed] = {int(r["idx"]) for r in rows if r.get("execution_match")}
        # strata
        st = {}
        for name in STRATA:
            sub = [r for r in rows if name in strata_of(r.get("gold_sql"))]
            if sub:
                c = sum(1 for r in sub if r.get("execution_match"))
                st[name] = {"n": len(sub), "ex_correct": c,
                            "ex": round(c / len(sub) * 100, 2)}
        out["strata"][str(seed)] = st
        diff = defaultdict(lambda: [0, 0])
        for r in rows:
            d = r.get("difficulty", "unknown")
            diff[d][1] += 1
            diff[d][0] += int(bool(r.get("execution_match")))
        out["difficulty"][str(seed)] = {
            d: {"n": n, "ex": round(c / n * 100, 2)}
            for d, (c, n) in sorted(diff.items())}
    if idx_sets:
        seeds = sorted(idx_sets)
        all_idx = set().union(*idx_sets.values())
        dist = Counter(sum(1 for s in seeds if i in idx_sets[s]) for i in all_idx)
        out["stability"] = {
            "seeds": seeds,
            "solved_by_k_seeds": {str(k): dist.get(k, 0) for k in range(1, len(seeds) + 1)},
            "oracle_any_seed_ex": round(len(all_idx) / len(rows_by_seed[seeds[0]]) * 100, 2)
            if rows_by_seed[seeds[0]] else 0.0,
        }
    return out


def build_analysis(results_dir):
    b2 = os.path.join(results_dir, "b2")
    by_model = {"bitnet": {}, "qwen_4bit": {}}
    base_rows = {
        "bitnet": load_rows(os.path.join(b2, "zero_shot_bitnet", "eval_results_dev.json")),
        "qwen_4bit": load_rows(os.path.join(b2, "zero_shot_qwen_4bit", "eval_results_dev.json")),
    }
    availability = {}
    for label, model, seed, _base in PAIRS:
        rows = load_rows(os.path.join(b2, label, "eval_results_dev.json"))
        availability[label] = rows is not None
        if rows is not None:
            by_model[model][seed] = rows
    out = {"availability": availability, "models": {}}
    for model, rows_by_seed in by_model.items():
        if rows_by_seed:
            out["models"][model] = analyze_model(rows_by_seed, base_rows[model])
    return out


def to_markdown(an):
    lines = ["## Per-example analysis (auto-generated from full-dev results)", "",
             "_Gain vs zero-shot uses the strict 20.60% BitNet baseline; "
             "fence-aware zero-shot is 23.89% (fine-tuned outputs have 0 "
             "fences and are unchanged by fence-aware rescoring)._", ""]
    for model, data in an.get("models", {}).items():
        lines.append(f"### {model}")
        lines.append("")
        lines.append("| seed | n | EX | EM | empty preds | gain vs zero-shot (strict) | finalist-only / base-only |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for seed, rec in sorted(data["seeds"].items(), key=lambda kv: int(kv[0])):
            g = rec.get("gain_vs_zero_shot") or {}
            lines.append(
                f"| {seed} | {rec['n']} | {rec['ex']:.2f}% | {rec['em']:.2f}% | "
                f"{rec['empty_pred']} | "
                f"{g.get('gain_pp', 'n/a')} pp | "
                f"{g.get('finalist_only', '-')} / {g.get('base_only', '-')} |")
        stab = data.get("stability") or {}
        if stab:
            lines.append("")
            lines.append(f"Seed stability: solved by k seeds {stab.get('solved_by_k_seeds')}; "
                         f"oracle any-seed EX {stab.get('oracle_any_seed_ex')}%")
        lines.append("")
        # strata for first seed
        first = sorted(data.get("strata", {}).keys(), key=int)[:1]
        if first:
            lines.append(f"Structural strata (seed {first[0]}): " + ", ".join(
                f"{k} n={v['n']} EX={v['ex']:.1f}%"
                for k, v in data["strata"][first[0]].items()))
            lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--out", default="results/v2/b2/analysis_summary.json")
    ap.add_argument("--md", default="docs/tables/analysis_summary.md")
    a = ap.parse_args()
    an = build_analysis(a.results_dir)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(an, f, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
    with open(a.md, "w", encoding="utf-8") as f:
        f.write(to_markdown(an))
    print("wrote", a.out, "and", a.md)


if __name__ == "__main__":
    main()
