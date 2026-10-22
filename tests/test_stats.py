"""Paired bootstrap + approximate randomization on synthetic vectors
with KNOWN outcomes (spec §5.3)."""
import random

from stats import (
    paired_bootstrap, approximate_randomization, aggregate_seeds,
)


def test_identical_vectors_not_significant():
    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 10
    b = a[:]
    r = paired_bootstrap(a, b, n_resamples=2000, seed=42)
    assert r["p_value"] > 0.9          # no difference anywhere
    assert r["delta"] == 0.0


def test_disjoint_vectors_highly_significant():
    a = [1] * 30 + [0] * 10
    b = [0] * 30 + [1] * 10
    r = paired_bootstrap(a, b, n_resamples=2000, seed=42)
    assert r["p_value"] < 0.01        # a clearly beats b; true p ≈ 0.0011
    assert abs(r["delta"] - 0.5) < 1e-9


def test_p_value_stable_across_seeds():
    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    b = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
    p1 = paired_bootstrap(a, b, n_resamples=2000, seed=1)["p_value"]
    p2 = paired_bootstrap(a, b, n_resamples=2000, seed=999)["p_value"]
    assert abs(p1 - p2) < 0.1         # coarse stability


def test_randomization_agrees_on_extremes():
    a = [1] * 30
    b = [0] * 30
    r = approximate_randomization(a, b, n_permutations=1000, seed=42)
    assert r["p_value"] < 0.01


def test_lengths_must_match():
    try:
        paired_bootstrap([1, 0], [1])
        assert False, "should raise"
    except ValueError:
        pass


def test_aggregate_seeds():
    summaries = [
        {"execution_accuracy": 33.0, "exact_match": 13.0},
        {"execution_accuracy": 31.0, "exact_match": 11.0},
        {"execution_accuracy": 35.0, "exact_match": 15.0},
    ]
    agg = aggregate_seeds(summaries, fields=["execution_accuracy", "exact_match"])
    assert agg["execution_accuracy"]["mean"] == 33.0
    assert agg["execution_accuracy"]["std"] > 1.6  # sample std of (33,31,35)
    assert agg["exact_match"]["mean"] == 13.0
    assert agg["n_seeds"] == 3
