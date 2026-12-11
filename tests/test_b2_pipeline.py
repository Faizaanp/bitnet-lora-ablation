"""Tests for the B2 pipeline's pure selection logic (no GPU, no training).

Covers the spec §5.2 protocol: the finalist checkpoint is the epoch with the
highest val-EX from eval_history.json (not blindly `final/`), and the
finalist roster is composed correctly from the measured winner.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def load_pipeline():
    """Import notebooks/b2_pipeline.py without executing main()."""
    path = REPO / "notebooks" / "b2_pipeline.py"
    spec = importlib.util.spec_from_file_location("b2_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bp = load_pipeline()


def test_best_epoch_checkpoint_wins_over_final(tmp_path, monkeypatch):
    run_dir = tmp_path / "bitnet_r4_attn_lr1e4"
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "checkpoint_epoch1").mkdir()
    (run_dir / "checkpoint_epoch2").mkdir()
    (run_dir / "checkpoint_epoch3").mkdir()
    (run_dir / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "val_ex": 28.0},
        {"epoch": 2, "val_ex": 33.0},   # winner
        {"epoch": 3, "val_ex": 31.0},
    ]))
    monkeypatch.setattr(bp, "RUNS", str(tmp_path))
    ckpt, epoch, ex = bp.model_ckpt_dir("bitnet_r4_attn_lr1e4")
    assert epoch == 2
    assert ex == 33.0
    assert os.path.basename(ckpt) == "checkpoint_epoch2"


def test_falls_back_to_final_without_history(tmp_path, monkeypatch):
    run_dir = tmp_path / "x"
    (run_dir / "final").mkdir(parents=True)
    monkeypatch.setattr(bp, "RUNS", str(tmp_path))
    ckpt, epoch, ex = bp.model_ckpt_dir("x")
    assert os.path.basename(ckpt) == "final"
    assert epoch is None


def test_missing_epoch_dir_falls_back(tmp_path, monkeypatch):
    """eval_history names an epoch whose dir was pruned -> use final/."""
    run_dir = tmp_path / "y"
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "eval_history.json").write_text(
        json.dumps([{"epoch": 3, "val_ex": 40.0}]))
    monkeypatch.setattr(bp, "RUNS", str(tmp_path))
    ckpt, epoch, ex = bp.model_ckpt_dir("y")
    assert os.path.basename(ckpt) == "final"
    assert ex == 40.0


def test_finalist_runs_roster():
    best = {"run": "bitnet_r4_attn_lr1e4", "rank": 4, "modules": "attn", "lr": "1e-4"}
    roster = bp.finalist_runs(best)
    labels = [r[0] for r in roster]
    models = [r[1] for r in roster]
    # best run (seed 42) + 2 extra BitNet seeds + 3 Qwen seeds
    assert labels[0] == "bitnet_r4_attn_lr1e4"
    assert sum(1 for m in models if m == "bitnet") == 3
    assert sum(1 for m in models if m == "qwen_4bit") == 3
    assert len(roster) == 6
    assert "bitnet_best_attn_r4_1e-4_seed123" in labels
    assert "qwen_4bit_seed42" in labels


def test_roster_uses_measured_winner_not_hardcoded():
    """If B1 selects an all-modules r32 config, finalists must follow it."""
    best = {"run": "bitnet_r32_all_lr1e4", "rank": 32, "modules": "all", "lr": "1e-4"}
    labels = [r[0] for r in bp.finalist_runs(best)]
    assert "bitnet_best_all_r32_1e-4_seed456" in labels


def test_sweep_table_matches_b1_runner():
    """B2 must evaluate exactly the configs B1 trained."""
    b1 = (REPO / "notebooks" / "b1_local_runner.py").read_text()
    for label in bp.SWEEP:
        assert label in b1, f"{label} missing from b1_local_runner"
