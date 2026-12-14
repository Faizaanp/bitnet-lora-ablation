"""Every recorded B1 curve must trace to a tracked per-run artifact.

The review flagged that attn/mlp numbers lived only in a gitignored mirror, so
curves could drift from evidence. results/v2/b1_histories/<run>/eval_history.json
is the tracked copy; this test keeps b1_running_curves.json honest against it.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CURVES = ROOT / "results" / "v2" / "b1_running_curves.json"
HISTS = ROOT / "results" / "v2" / "b1_histories"


def test_every_run_with_history_matches_its_tracked_artifact():
    curves = json.loads(CURVES.read_text(encoding="utf-8"))["runs"]
    checked = 0
    for label, rec in curves.items():
        hist_path = HISTS / label / "eval_history.json"
        if not hist_path.is_file():
            continue
        hist = {int(h["epoch"]): h["val_ex"]
                for h in json.loads(hist_path.read_text(encoding="utf-8"))}
        curve = {i + 1: v for i, v in enumerate(rec.get("val_ex") or [])
                 if v is not None}
        assert curve == hist, (label, curve, hist)
        if rec.get("best_val_ex") is not None:
            assert rec["best_val_ex"] == max(hist.values()), label
        checked += 1
    assert checked >= 5, f"expected histories for the completed runs, got {checked}"


def test_declared_winner_epoch_matches_best_value():
    curves = json.loads(CURVES.read_text(encoding="utf-8"))["runs"]
    for label, rec in curves.items():
        if rec.get("best_epoch") is not None and rec.get("best_val_ex") is not None:
            curve = rec.get("val_ex") or []
            idx = int(rec["best_epoch"]) - 1
            if 0 <= idx < len(curve):
                assert curve[idx] == rec["best_val_ex"], label


def test_completed_runs_have_tracked_metrics_too():
    curves = json.loads(CURVES.read_text(encoding="utf-8"))["runs"]
    for label, rec in curves.items():
        if rec.get("status") == "COMPLETE":
            assert (HISTS / label / "eval_history.json").is_file(), label
            assert (HISTS / label / "metrics.json").is_file(), label
