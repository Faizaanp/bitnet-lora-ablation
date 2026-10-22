"""Significance testing + seed aggregation for v2 (spec §5.3).

Pure Python + stdlib random only — no numpy/scipy (CPU-light, import-safe).
All tests operate on paired per-example correctness vectors (1/0).
"""
import math
import random


def _check_paired(a, b):
    if len(a) != len(b):
        raise ValueError(f"paired vectors must match: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("empty vectors")


def paired_bootstrap(a, b, n_resamples=10000, seed=42, alpha=0.05):
    """Paired bootstrap: resample examples with replacement, compare means.

    p_value = fraction of resamples where the resampled delta crosses zero
    (two-sided: min(2*P(delta<=0), 2*P(delta>=0)) clamped to 1).
    """
    _check_paired(a, b)
    n = len(a)
    diff = [x - y for x, y in zip(a, b)]
    delta = sum(diff) / n
    rng = random.Random(seed)
    count_nonpos = 0
    count_nonneg = 0
    for _ in range(n_resamples):
        s = sum(diff[rng.randrange(n)] for _ in range(n)) / n
        if s <= 0:
            count_nonpos += 1
        if s >= 0:
            count_nonneg += 1
    p_le = count_nonpos / n_resamples
    p_ge = count_nonneg / n_resamples
    p = min(1.0, 2 * min(p_le, p_ge))
    return {
        "delta": round(delta, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "n_examples": n,
        "n_resamples": n_resamples,
        "method": "paired_bootstrap",
    }


def approximate_randomization(a, b, n_permutations=10000, seed=42, alpha=0.05):
    """Approximate randomization (Riezler & Maxwell 2005 style):
    permute the sign of paired differences; p = fraction of permutations
    with |permuted delta| >= |observed delta|."""
    _check_paired(a, b)
    n = len(a)
    diff = [x - y for x, y in zip(a, b)]
    delta = abs(sum(diff) / n)
    rng = random.Random(seed)
    count = 0
    for _ in range(n_permutations):
        s = sum(d if rng.random() < 0.5 else -d for d in diff) / n
        if abs(s) >= delta - 1e-12:
            count += 1
    p = count / n_permutations
    return {
        "delta": round(sum(diff) / n, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "n_examples": n,
        "n_permutations": n_permutations,
        "method": "approximate_randomization",
    }


def aggregate_seeds(summaries: list, fields: list) -> dict:
    """mean/std/n for each field across seed-level eval summaries."""
    out = {"n_seeds": len(summaries)}
    for field in fields:
        vals = [s[field] for s in summaries if field in s]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            std = math.sqrt(var)
        else:
            std = 0.0
        out[field] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "values": vals,
        }
    return out


def load_correctness(results_path: str) -> list:
    """Extract the per-example EX correctness vector from an eval_results
    JSON (order-stable — pairs across models via identical eval files)."""
    import json
    with open(results_path, encoding="utf-8") as f:
        rows = json.load(f)
    return [1 if r["execution_match"] else 0 for r in rows]
