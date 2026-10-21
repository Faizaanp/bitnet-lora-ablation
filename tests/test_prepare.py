"""Determinism of the fixed 100-example selection (spec §5.1)."""
import json
import random

from prepare_spider import stratified_sample_indices


def _fake_examples(n=400):
    exs = []
    for i in range(n):
        diff = ["easy", "medium", "hard", "extra"][i % 4]
        exs.append({"idx": i, "difficulty": diff})
    return exs


def test_sample_is_deterministic():
    exs = _fake_examples()
    a = stratified_sample_indices(exs, 100, seed=42)
    b = stratified_sample_indices(exs, 100, seed=42)
    assert a == b


def test_sample_respects_quota():
    exs = _fake_examples()
    picked = stratified_sample_indices(exs, 100, seed=42)
    assert len(picked) == 100
    diffs = [exs[i]["difficulty"] for i in picked]
    counts = {d: diffs.count(d) for d in set(diffs)}
    # proportional to source strata (100 each in a 400-example fake)
    for d, c in counts.items():
        assert abs(c - 25) <= 2, f"stratum {d} off quota: {c}"


def test_manifest_records_indices():
    exs = _fake_examples()
    picked = stratified_sample_indices(exs, 100, seed=42)
    manifest = {
        "source_split": "val",
        "size": len(picked),
        "seed": 42,
        "indices": sorted(picked),
    }
    assert len(manifest["indices"]) == 100
    assert len(set(manifest["indices"])) == 100  # no duplicates
    json.dumps(manifest)  # serializable
