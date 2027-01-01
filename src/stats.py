"""Significance testing + seed aggregation for v2 (spec §5.3).

Pure Python + stdlib random only — no numpy/scipy (CPU-light, import-safe).
All tests operate on paired per-example correctness vectors (1/0).
"""
import math
import os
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
    samples = []
    for _ in range(n_resamples):
        s = sum(diff[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
        if s <= 0:
            count_nonpos += 1
        if s >= 0:
            count_nonneg += 1
    p_le = count_nonpos / n_resamples
    p_ge = count_nonneg / n_resamples
    p = min(1.0, 2 * min(p_le, p_ge))
    samples.sort()

    def _pct(q):
        if not samples:
            return 0.0
        i = min(len(samples) - 1, max(0, int(round(q * (len(samples) - 1)))))
        return samples[i]

    return {
        "delta": round(delta, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "ci_low": round(_pct(alpha / 2), 6),
        "ci_high": round(_pct(1 - alpha / 2), 6),
        "ci_level": round(1 - alpha, 4),
        "n_examples": n,
        "n_resamples": n_resamples,
        "method": "paired_bootstrap",
    }


def hierarchical_paired_bootstrap(pairs, n_resamples=10000, seed=42, alpha=0.05):
    """All-seed paired bootstrap: resample examples, average delta over seeds.

    `pairs` is a list of (a_vec, b_vec) seed-matched pairs over the same
    examples. Examples are resampled once per replicate (shared across seeds)
    and the mean of per-seed deltas is recorded; the CI is the percentile
    interval of that distribution and the two-sided p is the fraction of
    resamples crossing zero. Seeds are treated as fixed (their per-seed deltas
    are averaged in each replicate); seed-to-seed spread is reported separately
    via s.d. rather than entering this example-resampling interval.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    n = len(pairs[0][0])
    for a, b in pairs:
        _check_paired(a, b)
        if len(a) != n:
            raise ValueError("all seed pairs must share the same example count")
    diffs = [[x - y for x, y in zip(a, b)] for a, b in pairs]
    k = len(diffs)
    per_seed_delta = [sum(d) / n for d in diffs]
    delta = sum(per_seed_delta) / k
    rng = random.Random(seed)
    samples = []
    count_nonpos = 0
    count_nonneg = 0
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        s = sum(sum(d[i] for i in idxs) / n for d in diffs) / k
        samples.append(s)
        if s <= 0:
            count_nonpos += 1
        if s >= 0:
            count_nonneg += 1
    p = min(1.0, 2 * min(count_nonpos / n_resamples,
                         count_nonneg / n_resamples))
    samples.sort()

    def _pct(q):
        i = min(len(samples) - 1, max(0, int(round(q * (len(samples) - 1)))))
        return samples[i]

    return {
        "delta": round(delta, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "ci_low": round(_pct(alpha / 2), 6),
        "ci_high": round(_pct(1 - alpha / 2), 6),
        "ci_level": round(1 - alpha, 4),
        "n_examples": n,
        "n_seeds": k,
        "per_seed_delta": [round(x, 6) for x in per_seed_delta],
        "n_resamples": n_resamples,
        "method": "hierarchical_paired_bootstrap",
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


def all_seed_stats(pairs, seed_labels=None, n_resamples=10000, seed=42,
                   n_permutations=10000):
    """Per-seed paired tests + all-seed hierarchical bootstrap.

    Reports discordant-pair counts (A-only / B-only) alongside p-values and
    CIs so a reader can see whether a gap is broad or driven by a few rows.
    """
    per_seed = []
    for i, (a, b) in enumerate(pairs):
        pb = paired_bootstrap(a, b, n_resamples=n_resamples, seed=seed)
        ar = approximate_randomization(a, b, n_permutations=n_permutations,
                                       seed=seed)
        per_seed.append({
            "seed": seed_labels[i] if seed_labels else i,
            "bootstrap": pb,
            "randomization": ar,
            "a_only": sum(1 for x, y in zip(a, b) if x == 1 and y == 0),
            "b_only": sum(1 for x, y in zip(a, b) if x == 0 and y == 1),
        })
    hier = hierarchical_paired_bootstrap(pairs, n_resamples=n_resamples,
                                         seed=seed)
    return {
        "n_seeds": len(pairs),
        "per_seed": per_seed,
        "hierarchical": hier,
        "method": "all_seed_stats",
    }


def aggregate_seeds(summaries: list, fields: list) -> dict:
    """mean/std/n for each field across seed-level eval summaries.

    E17 B#9: per-field n is reported and a mismatch against len(summaries)
    is warned about — a field missing from one summary must not silently
    halve the seed set while `n_seeds` still claims the full count.
    """
    out = {"n_seeds": len(summaries)}
    for field in fields:
        vals = [s[field] for s in summaries if field in s]
        if not vals:
            continue
        if len(vals) != len(summaries):
            print(f"[stats][WARN] field '{field}': {len(vals)}/{len(summaries)} "
                  f"summaries carry it — mean±std computed over {len(vals)}")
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
            "n": len(vals),
        }
    return out


def load_correctness(results_path: str) -> list:
    """Extract the per-example EX correctness vector from an eval_results
    JSON. E17 B#10: EX timeouts score 0 (never silently dropped) and the
    vector is anchored on the row identity used for pairing."""
    import json
    with open(results_path, encoding="utf-8") as f:
        rows = json.load(f)
    vec = []
    for r in rows:
        if r.get("ex_timeout"):
            vec.append(0)     # timeout is its own category, not a match
        else:
            vec.append(1 if r["execution_match"] else 0)
    return vec


def load_row_keys(results_path: str) -> list:
    """Row identity keys used to verify two eval files describe the same
    examples in the same order before pairing (E17 B#10).

    E59: prefer the evaluator's ``idx`` when present. Keying on
    ``(question, db_id)`` raised on any repeated question, which aborted the
    paired test for the whole study even though the rows were perfectly
    alignable: idx is unique by construction and identical across files
    produced from the same split. The text key remains the fallback for older
    artifacts that predate the idx field.
    """
    import json
    with open(results_path, encoding="utf-8") as f:
        rows = json.load(f)
    if rows and all("idx" in r for r in rows):
        keys = [(r["idx"], r.get("db_id", "")) for r in rows]
    else:
        keys = [(r.get("question", ""), r.get("db_id", "")) for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError(
            f"{results_path}: row keys are not unique — pairing unsafe"
        )
    return keys


def assert_pairable(path_a: str, path_b: str) -> None:
    keys_a, keys_b = load_row_keys(path_a), load_row_keys(path_b)
    if len(keys_a) != len(keys_b):
        raise RuntimeError(
            f"cannot pair {path_a} ({len(keys_a)} rows) with {path_b} "
            f"({len(keys_b)} rows) — different example sets"
        )
    if keys_a != keys_b:
        for i, (ka, kb) in enumerate(zip(keys_a, keys_b)):
            if ka != kb:
                raise RuntimeError(
                    f"row {i} differs: {ka} vs {kb} — eval files describe "
                    f"different orders/sets; paired tests would be invalid"
                )


def main():
    import argparse
    import glob
    import json

    ap = argparse.ArgumentParser(
        description="v2 significance stats (spec §5.3 / B3 runbook)"
    )
    ap.add_argument("--results_dir", required=True,
                    help="directory containing eval_results_*.json files "
                         "(searched recursively)")
    ap.add_argument("--pair", required=True, metavar="NAME",
                    help="label for this pair's output file")
    ap.add_argument("--a_glob", required=True,
                    help="glob (relative to results_dir) for model A's "
                         "eval_results_*.json")
    ap.add_argument("--b_glob", required=True,
                    help="glob (relative to results_dir) for model B")
    ap.add_argument("--n_resamples", type=int, default=10000)
    ap.add_argument("--n_permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    def resolve(g):
        hits = sorted(glob.glob(os.path.join(args.results_dir, g)))
        if len(hits) != 1:
            raise SystemExit(
                f"--{g[1:] if g.startswith('*') else g} matched "
                f"{len(hits)} files (want 1): {hits}"
            )
        return hits[0]

    path_a, path_b = resolve(args.a_glob), resolve(args.b_glob)
    print(f"A: {path_a}\nB: {path_b}")
    assert_pairable(path_a, path_b)

    a, b = load_correctness(path_a), load_correctness(path_b)
    result = {
        "pair": args.pair,
        "a": path_a,
        "b": path_b,
        "bootstrap": paired_bootstrap(a, b, n_resamples=args.n_resamples,
                                      seed=args.seed),
        "randomization": approximate_randomization(
            a, b, n_permutations=args.n_permutations, seed=args.seed),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
