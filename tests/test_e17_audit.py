"""Tests for the E17 audit fixes: stats.py CLI, pairing safety, aggregate
per-field n, prepare_spider quota exactness + single-tier reality."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from stats import aggregate_seeds, load_correctness, assert_pairable  # noqa: E402
from prepare_spider import stratified_sample_indices  # noqa: E402


# ---------------------------------------------------------------------------
# stats: aggregation + pairing
# ---------------------------------------------------------------------------

class TestAggregateSeeds:
    def test_missing_field_warns_and_reports_n(self, capsys):
        summaries = [
            {"execution_accuracy": 33.0, "exact_match": 13.0},
            {"execution_accuracy": 31.0},          # exact_match missing
            {"execution_accuracy": 35.0, "exact_match": 15.0},
        ]
        agg = aggregate_seeds(summaries, ["execution_accuracy", "exact_match"])
        assert agg["execution_accuracy"]["n"] == 3
        assert agg["exact_match"]["n"] == 2       # not silently 3
        out = capsys.readouterr().out
        assert "2/3" in out                        # the warning names it

    def test_n_seeds_still_full_count(self):
        summaries = [{"execution_accuracy": v} for v in (10.0, 12.0, 14.0)]
        agg = aggregate_seeds(summaries, ["execution_accuracy"])
        assert agg["n_seeds"] == 3
        assert agg["execution_accuracy"]["mean"] == 12.0


class TestLoadCorrectness:
    def test_ex_timeout_scores_zero(self, tmp_path):
        p = tmp_path / "eval_results_dev.json"
        p.write_text(json.dumps([
            {"question": "q1", "db_id": "d", "execution_match": True,
             "ex_timeout": False},
            {"question": "q2", "db_id": "d", "execution_match": False,
             "ex_timeout": True},
            {"question": "q3", "db_id": "d", "execution_match": False,
             "ex_timeout": False},
        ]))
        assert load_correctness(str(p)) == [1, 0, 0]

    def test_pairable_accepts_aligned_files(self, tmp_path):
        rows = [
            {"question": f"q{i}", "db_id": "d",
             "execution_match": i % 2 == 0} for i in range(4)
        ]
        a = tmp_path / "a.json"
        b = tmp_path / "b.json"
        a.write_text(json.dumps(rows))
        shuffled = [rows[1], rows[0], rows[2], rows[3]]
        b.write_text(json.dumps(shuffled))
        with pytest.raises(RuntimeError, match="row 0 differs"):
            assert_pairable(str(a), str(b))

    def test_pairable_rejects_length_mismatch(self, tmp_path):
        a = tmp_path / "a.json"
        b = tmp_path / "b.json"
        a.write_text(json.dumps([{"question": "q", "db_id": "d"}]))
        b.write_text(json.dumps([{"question": "q", "db_id": "d"},
                                 {"question": "r", "db_id": "d"}]))
        with pytest.raises(RuntimeError, match="different example sets"):
            assert_pairable(str(a), str(b))


class TestStatsCli:
    """E17 B#5: the B3 runbook invokes `python src/stats.py ...` — it must
    exist, require aligned inputs, and write the output JSON."""

    def _write(self, path, rows):
        path.write_text(json.dumps(rows))

    def test_cli_runs_and_writes_output(self, tmp_path):
        base = [{"question": f"q{i}", "db_id": "d",
                 "execution_match": i % 2 == 0, "ex_timeout": False}
                for i in range(20)]
        other = [{"question": f"q{i}", "db_id": "d",
                  "execution_match": i % 3 == 0, "ex_timeout": False}
                 for i in range(20)]
        os.makedirs(tmp_path / "best", exist_ok=True)
        os.makedirs(tmp_path / "qwen", exist_ok=True)
        self._write(tmp_path / "best" / "eval_results_dev.json", base)
        self._write(tmp_path / "qwen" / "eval_results_dev.json", other)
        out = tmp_path / "stats.json"
        r = subprocess.run(
            [sys.executable, str(REPO / "src" / "stats.py"),
             "--results_dir", str(tmp_path),
             "--pair", "best_vs_qwen",
             "--a_glob", "*best*/eval_results_dev.json",
             "--b_glob", "*qwen*/eval_results_dev.json",
             "--n_resamples", "500", "--n_permutations", "500",
             "--out", str(out)],
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, r.stderr
        payload = json.loads(out.read_text())
        assert payload["pair"] == "best_vs_qwen"
        assert "bootstrap" in payload and "randomization" in payload

    def test_cli_fails_on_misaligned_inputs(self, tmp_path):
        rows_a = [{"question": f"q{i}", "db_id": "d",
                   "execution_match": True} for i in range(5)]
        rows_b = [{"question": f"r{i}", "db_id": "d",
                   "execution_match": True} for i in range(5)]
        os.makedirs(tmp_path / "a", exist_ok=True)
        os.makedirs(tmp_path / "b", exist_ok=True)
        self._write(tmp_path / "a" / "eval_results_dev.json", rows_a)
        self._write(tmp_path / "b" / "eval_results_dev.json", rows_b)
        r = subprocess.run(
            [sys.executable, str(REPO / "src" / "stats.py"),
             "--results_dir", str(tmp_path),
             "--pair", "x", "--a_glob", "*a/*.json",
             "--b_glob", "*b/*.json", "--out", str(tmp_path / "o.json")],
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode != 0
        assert "row 0 differs" in (r.stderr + r.stdout)


# ---------------------------------------------------------------------------
# prepare: quota exactness + single-tier reality
# ---------------------------------------------------------------------------

class TestStratifiedSampleIndices:
    def test_exact_k_with_awkward_tiers(self):
        """E17 B#13: the rounding-drift counterexample that used to return
        k+1 indices (tiers easy:1, medium:1, hard:2, k=3)."""
        exs = ([{"difficulty": "easy"}] + [{"difficulty": "medium"}]
               + [{"difficulty": "hard"}] * 2)
        picked = stratified_sample_indices(exs, 3, seed=42)
        assert len(picked) == 3
        assert len(set(picked)) == 3

    def test_normal_case_exact(self):
        exs = [{"difficulty": ["easy", "medium", "hard", "extra"][i % 4]}
               for i in range(400)]
        picked = stratified_sample_indices(exs, 100, seed=42)
        assert len(picked) == 100

    def test_single_tier_is_seeded_sample(self):
        """E17 B#3 reality: unlabeled data -> one tier -> seeded sample."""
        exs = [{"difficulty": ""} for _ in range(500)]
        picked = stratified_sample_indices(exs, 100, seed=42)
        assert len(picked) == 100
        again = stratified_sample_indices(exs, 100, seed=42)
        assert picked == again                      # deterministic
