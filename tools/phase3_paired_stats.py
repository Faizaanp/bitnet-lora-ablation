#!/usr/bin/env python3
"""Paired task-level statistics for Phase-3 from saved per-example records.

Computes paired bootstrap CIs and approximate-randomization p-values for:
  - BitNet vs Qwen on the 200-example task test subsets (per seed);
  - each model/seed vs the zero-shot base baseline.
Classification: paired difference in accuracy over aligned example rows.
Extraction: paired difference in micro entity F1 (example-resampling bootstrap
and per-example model-swap randomization over additive TP/FP/FN counts).

Writes results/v2/phase3/phase3_paired_stats.json. CPU-only, no model rerun.
"""
import argparse
import json
import os

import numpy as np


def _norm_ents(ents):
    out = set()
    for e in ents or []:
        if isinstance(e, dict) and "type" in e and "text" in e:
            out.add((str(e["type"]).strip().upper(),
                     " ".join(str(e["text"]).split())))
    return out


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _pair_binary(a, b, n_resamples=10000, seed=42):
    """Paired bootstrap + sign-flip randomization for two 0/1 vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert len(a) == len(b)
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
    perm = (diff * signs).mean(axis=1)
    p_rand = float((np.abs(perm) >= abs(obs)).mean()) if obs != 0 else 1.0
    p_boot = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
    return {
        "a_correct": int(a.sum()), "b_correct": int(b.sum()), "n": n,
        "delta": round(obs, 6),
        "bootstrap_ci95": [round(float(lo), 6), round(float(hi), 6)],
        "bootstrap_p": round(p_boot, 6),
        "randomization_p": round(p_rand, 6),
        "method": "paired_bootstrap_and_sign_flip_randomization",
    }


def _extraction_counts(records):
    tp, fp, fn = [], [], []
    for r in records:
        g = _norm_ents(r.get("gold"))
        p = _norm_ents(r.get("pred"))
        tp.append(len(g & p))
        fp.append(len(p - g))
        fn.append(len(g - p))
    return np.array(tp, float), np.array(fp, float), np.array(fn, float)


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / denom, 0.0)


def _pair_micro_f1(a_counts, b_counts, n_resamples=10000, seed=42):
    atp, afp, afn = a_counts
    btp, bfp, bfn = b_counts
    n = len(atp)
    assert all(len(x) == n for x in (afp, afn, btp, bfp, bfn))
    f1a = _f1(atp.sum(), afp.sum(), afn.sum())
    f1b = _f1(btp.sum(), bfp.sum(), bfn.sum())
    obs = float(f1a - f1b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    atp_b = atp[idx].sum(axis=1)
    afp_b = afp[idx].sum(axis=1)
    afn_b = afn[idx].sum(axis=1)
    btp_b = btp[idx].sum(axis=1)
    bfp_b = bfp[idx].sum(axis=1)
    bfn_b = bfn[idx].sum(axis=1)
    boot = _f1(atp_b, afp_b, afn_b) - _f1(btp_b, bfp_b, bfn_b)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # paired randomization: swap model outputs per example
    swap = rng.random((n_resamples, n)) < 0.5
    atp_p = np.where(swap, btp, atp)
    afp_p = np.where(swap, bfp, afp)
    afn_p = np.where(swap, bfn, afn)
    btp_p = np.where(swap, atp, btp)
    bfp_p = np.where(swap, afp, bfp)
    bfn_p = np.where(swap, afn, bfn)
    perm = (_f1(atp_p.sum(axis=1), afp_p.sum(axis=1), afn_p.sum(axis=1))
            - _f1(btp_p.sum(axis=1), bfp_p.sum(axis=1), bfn_p.sum(axis=1)))
    p_rand = float((np.abs(perm) >= abs(obs)).mean()) if obs != 0 else 1.0
    p_boot = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
    return {
        "a_tp": int(atp.sum()), "a_fp": int(afp.sum()), "a_fn": int(afn.sum()),
        "b_tp": int(btp.sum()), "b_fp": int(bfp.sum()), "b_fn": int(bfn.sum()),
        "n": n,
        "a_micro_f1": round(float(f1a), 6),
        "b_micro_f1": round(float(f1b), 6),
        "delta": round(obs, 6),
        "bootstrap_ci95": [round(float(lo), 6), round(float(hi), 6)],
        "bootstrap_p": round(p_boot, 6),
        "randomization_p": round(p_rand, 6),
        "method": "paired_bootstrap_and_example_swap_randomization_micro_f1",
    }


def _classification_vectors(records):
    return [1 if r.get("pred") == r.get("gold") else 0 for r in records]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    args = ap.parse_args()
    p3 = os.path.join(args.results_dir, "phase3")
    test = _load(os.path.join(p3, "phase3_metrics.json"))
    configs = {
        "classification": {"bitnet": "classification_bitnet_r16_all",
                           "qwen_4bit": "classification_qwen_4bit_r16_attn"},
        "extraction": {"bitnet": "extraction_bitnet_r16_all",
                       "qwen_4bit": "extraction_qwen_4bit_r16_all"},
    }
    out = {"tasks": {}, "n_examples": 200, "n_resamples": 10000}
    for task in ("classification", "extraction"):
        t_out = {}
        zero_recs = {
            m: _load(os.path.join(
                p3, f"phase3_zero_shot_{task}_{m}_results.json"))
            for m in ("bitnet", "qwen_4bit")
        }
        for seed in (42, 123, 456):
            key = f"seed{seed}"
            recs = {}
            for m in ("bitnet", "qwen_4bit"):
                label = f"{configs[task][m]}_seed{seed}"
                recs[m] = _load(os.path.join(
                    p3, f"{label}_task_eval_results.json"))
            # verify alignment by idx/gold
            for m in ("bitnet", "qwen_4bit"):
                assert [r["idx"] for r in recs[m]] == list(range(200))
                assert [r["gold"] for r in recs[m]] == [
                    r["gold"] for r in zero_recs[m]]
            if task == "classification":
                vec = {m: _classification_vectors(recs[m])
                       for m in recs}
                z = {m: _classification_vectors(zero_recs[m])
                     for m in zero_recs}
                # sanity: accuracy matches phase3_metrics summary
                for m in ("bitnet", "qwen_4bit"):
                    assert abs(sum(vec[m]) / 200 - next(
                        r["accuracy"] for r in test
                        if r["run"] == f"{configs[task][m]}_seed{seed}")) < 1e-9
                t_out[key] = {
                    "bitnet_vs_qwen": _pair_binary(vec["bitnet"], vec["qwen_4bit"]),
                    "bitnet_vs_zero_shot": _pair_binary(vec["bitnet"], z["bitnet"]),
                    "qwen_vs_zero_shot": _pair_binary(vec["qwen_4bit"], z["qwen_4bit"]),
                }
            else:
                counts = {m: _extraction_counts(recs[m]) for m in recs}
                zc = {m: _extraction_counts(zero_recs[m]) for m in zero_recs}
                for m in ("bitnet", "qwen_4bit"):
                    tp, fp, fn = (float(x.sum()) for x in counts[m])
                    row = next(r for r in test
                               if r["run"] == f"{configs[task][m]}_seed{seed}")
                    assert (int(tp), int(fp), int(fn)) == (
                        row["tp"], row["fp"], row["fn"])
                t_out[key] = {
                    "bitnet_vs_qwen": _pair_micro_f1(counts["bitnet"],
                                                     counts["qwen_4bit"]),
                    "bitnet_vs_zero_shot": _pair_micro_f1(counts["bitnet"],
                                                          zc["bitnet"]),
                    "qwen_vs_zero_shot": _pair_micro_f1(counts["qwen_4bit"],
                                                        zc["qwen_4bit"]),
                }
        out["tasks"][task] = t_out
    dest = os.path.join(p3, "phase3_paired_stats.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", dest)
    for task, by_seed in out["tasks"].items():
        for comp in ("bitnet_vs_qwen", "bitnet_vs_zero_shot", "qwen_vs_zero_shot"):
            for seed, d in by_seed.items():
                r = d[comp]
                print(task, seed, comp, r["delta"], r["bootstrap_ci95"],
                      r["bootstrap_p"], r["randomization_p"])


if __name__ == "__main__":
    main()
