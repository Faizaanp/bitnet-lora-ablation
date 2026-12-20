#!/usr/bin/env python3
"""All-seed paired statistics from Stage E full-dev per-example results.

Writes results/v2/b2/stats_pairs_all.json: seed-matched pairs (same seed for
BitNet and Qwen), per-seed paired bootstrap + approximate randomization with
95% CI, discordant-pair counts, and a hierarchical all-seed bootstrap.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
import stats as st  # noqa: E402

PAIRS = [
    (42, "bitnet_r32_all_lr1e4", "qwen_4bit_seed42"),
    (123, "bitnet_best_all_r32_1e-4_seed123", "qwen_4bit_seed123"),
    (456, "bitnet_best_all_r32_1e-4_seed456", "qwen_4bit_seed456"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--out", default="results/v2/b2/stats_pairs_all.json")
    ap.add_argument("--n_resamples", type=int, default=10000)
    a = ap.parse_args()

    pairs = []
    labels = []
    paths = {}
    for seed, bitnet_label, qwen_label in PAIRS:
        pa = os.path.join(a.results_dir, "b2", bitnet_label,
                          "eval_results_dev.json")
        pb = os.path.join(a.results_dir, "b2", qwen_label,
                          "eval_results_dev.json")
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            raise SystemExit(f"missing full-dev results for seed {seed}: "
                             f"{pa} / {pb}")
        st.assert_pairable(pa, pb)
        pairs.append((st.load_correctness(pa), st.load_correctness(pb)))
        labels.append(seed)
        paths[str(seed)] = {"a": pa, "b": pb}

    out = st.all_seed_stats(pairs, seed_labels=labels,
                            n_resamples=a.n_resamples)
    out["paths"] = paths
    out["a"] = "bitnet_r32_all_lr1e4 + seed123/456 finalists"
    out["b"] = "qwen_4bit_seed42/123/456"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["hierarchical"], indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
