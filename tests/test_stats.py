"""Paired bootstrap + approximate randomization on synthetic vectors
with KNOWN outcomes (spec §5.3)."""
import random

import json

from stats import (
    paired_bootstrap, approximate_randomization, aggregate_seeds,
    load_row_keys, assert_pairable,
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


# ---------------------------------------------------------------------------
# E59: pairing must survive duplicate questions when idx is available
# ---------------------------------------------------------------------------

def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text(json.dumps(rows))
    return str(p)


def test_duplicate_questions_are_pairable_via_idx(tmp_path):
    """Two identical questions are fine when idx identifies the row."""
    rows = [{"idx": i, "question": "same", "db_id": "d",
             "execution_match": i % 2 == 0} for i in range(4)]
    a = _write(tmp_path, "a.json", rows)
    b = _write(tmp_path, "b.json", rows)
    assert assert_pairable(a, b) is None
    assert load_row_keys(a) == [(0, "d"), (1, "d"), (2, "d"), (3, "d")]


def test_idx_order_mismatch_still_rejected(tmp_path):
    rows = [{"idx": i, "question": "q", "db_id": "d"} for i in range(3)]
    shuffled = [rows[1], rows[0], rows[2]]
    a = _write(tmp_path, "a.json", rows)
    b = _write(tmp_path, "b.json", shuffled)
    try:
        assert_pairable(a, b)
    except RuntimeError as exc:
        assert "row 0 differs" in str(exc)
    else:
        raise AssertionError("misordered idx rows must be rejected")


def test_duplicate_questions_without_idx_still_refused(tmp_path):
    """Legacy artifacts have no idx; duplicates there remain unsafe."""
    rows = [{"question": "same", "db_id": "d"} for _ in range(2)]
    a = _write(tmp_path, "a.json", rows)
    try:
        load_row_keys(a)
    except RuntimeError as exc:
        assert "not unique" in str(exc)
    else:
        raise AssertionError("duplicate text keys without idx must be refused")


def test_paired_bootstrap_ci_contains_delta_and_orders():
    a = [1] * 30 + [0] * 10
    b = [0] * 30 + [1] * 10
    r = paired_bootstrap(a, b, n_resamples=2000, seed=42)
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]
    assert r["ci_level"] == 0.95
    assert r["ci_low"] > 0.2


def test_hierarchical_all_seed_bootstrap_uses_seed_variance():
    from stats import hierarchical_paired_bootstrap
    a = [1] * 30 + [0] * 10
    b = [0] * 30 + [1] * 10
    r = hierarchical_paired_bootstrap([(a, b), (a, b), (a, b)],
                                      n_resamples=1000, seed=42)
    assert r["n_seeds"] == 3 and r["n_examples"] == 40
    assert abs(r["delta"] - 0.5) < 1e-9
    assert r["p_value"] < 0.01
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]
    assert len(r["per_seed_delta"]) == 3


def test_all_seed_stats_reports_discordant_and_ci():
    from stats import all_seed_stats
    a = [1, 1, 0, 1] * 10
    b = [0, 1, 1, 0] * 10
    r = all_seed_stats([(a, b), (a, b)], seed_labels=[42, 123],
                       n_resamples=500, n_permutations=500)
    assert r["n_seeds"] == 2
    assert r["per_seed"][0]["seed"] == 42
    assert r["per_seed"][0]["a_only"] == 20
    assert r["per_seed"][0]["b_only"] == 10
    assert "ci_low" in r["per_seed"][0]["bootstrap"]
    assert "ci_low" in r["hierarchical"]
