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


def _adapter(d):
    """E55: selection requires a loadable adapter, not just a directory."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"w")
    (d / "adapter_config.json").write_text("{}")
    return d


def test_best_epoch_checkpoint_wins_over_final(tmp_path, monkeypatch):
    run_dir = tmp_path / "bitnet_r4_attn_lr1e4"
    _adapter(run_dir / "final")
    _adapter(run_dir / "checkpoint_epoch1")
    _adapter(run_dir / "checkpoint_epoch2")
    _adapter(run_dir / "checkpoint_epoch3")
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
    _adapter(run_dir / "final")
    monkeypatch.setattr(bp, "RUNS", str(tmp_path))
    ckpt, epoch, ex = bp.model_ckpt_dir("x")
    assert os.path.basename(ckpt) == "final"
    assert epoch is None


def test_missing_epoch_dir_falls_back(tmp_path, monkeypatch):
    """eval_history names an epoch whose dir was pruned -> use final/."""
    run_dir = tmp_path / "y"
    _adapter(run_dir / "final")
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


# ---------------------------------------------------------------------------
# E44: a failed selection must stop the pipeline, not silently reuse an old one
# ---------------------------------------------------------------------------

def test_all_stage_aborts_when_selection_is_missing(tmp_path, monkeypatch):
    """No stale selection.json fallback in `all` mode; C/D/E/F never run."""
    called = []

    monkeypatch.setattr(bp, "ensure_dirs", lambda: None)
    monkeypatch.setattr(bp, "RES", str(tmp_path))
    monkeypatch.setattr(bp, "FAILED", [])
    monkeypatch.setattr(bp, "stage_a", lambda: called.append("A"))
    monkeypatch.setattr(bp, "stage_b", lambda allow_partial=False:
                        called.append(("B", allow_partial)) or None)
    monkeypatch.setattr(bp, "stage_c", lambda: called.append("C"))
    monkeypatch.setattr(bp, "stage_d", lambda best: called.append("D"))
    monkeypatch.setattr(bp, "stage_e", lambda best: called.append("E"))
    monkeypatch.setattr(bp, "stage_f", lambda best: called.append("F"))
    # a leftover winner from a previous session that must NOT be trusted
    (tmp_path / "selection.json").write_text(
        json.dumps({"best": {"run": "bitnet_r4_attn_lr1e4", "rank": 4,
                             "modules": "attn", "lr": "1e-4"}}))
    monkeypatch.setattr(sys, "argv", ["b2", "--stage", "all"])

    assert bp.main() == 1
    assert called == ["A", ("B", False)], called


def test_explicit_stage_may_reuse_selection_json(tmp_path, monkeypatch):
    """--stage E on its own is a resume, so the stored winner is legitimate."""
    monkeypatch.setattr(bp, "ensure_dirs", lambda: None)
    monkeypatch.setattr(bp, "RES", str(tmp_path))
    monkeypatch.setattr(bp, "FAILED", [])
    monkeypatch.setattr(bp, "stage_e", lambda best: None)
    (tmp_path / "selection.json").write_text(
        json.dumps({"best": {"run": "bitnet_r4_attn_lr1e4", "rank": 4,
                             "modules": "attn", "lr": "1e-4"}}))
    monkeypatch.setattr(sys, "argv", ["b2", "--stage", "E"])

    assert bp.main() == 0


def test_stage_b_refuses_partial_evidence(tmp_path, monkeypatch):
    """8 of 9 finished runs evaluated is not a selection over 9 configs."""
    monkeypatch.setattr(bp, "RES", str(tmp_path))
    monkeypatch.setattr(bp, "RUNS", str(tmp_path / "runs"))
    labels = list(bp.SWEEP)
    for label in labels:
        d = tmp_path / "runs" / label
        d.mkdir(parents=True)
        (d / "metrics.json").write_text("{}")
    # only the first eight have a selection eval
    for label in labels[:-1]:
        d = tmp_path / "b1" / label
        d.mkdir(parents=True)
        (d / "eval_summary_val.json").write_text(json.dumps(
            {"execution_accuracy": 30.0, "exact_match": 25.0,
             "total_examples": 100}))

    assert bp.stage_b() is None
    assert bp.stage_b(allow_partial=True) is not None


# ---------------------------------------------------------------------------
# E63: preflight must say "not ready" rather than let B2 discover it at hour 3
# ---------------------------------------------------------------------------

def _trained_run(root, label, val_ex=(30.0, 40.0, 35.0), with_ckpt=True):
    d = root / "runs" / label
    d.mkdir(parents=True)
    (d / "metrics.json").write_text("{}")
    (d / "eval_history.json").write_text(json.dumps(
        [{"epoch": i + 1, "step": (i + 1) * 700, "val_ex": v}
         for i, v in enumerate(val_ex)]))
    if with_ckpt:
        ck = d / "checkpoint-1400"
        ck.mkdir()
        (ck / "adapter_model.safetensors").write_bytes(b"w")
        (ck / "adapter_config.json").write_text("{}")
    return d


def _data(root):
    d = root / "data"
    d.mkdir(exist_ok=True)
    for n in ("val_sample_100.jsonl", "spider_dev.jsonl"):
        (d / n).write_text("{}")
    (root / "db").mkdir(exist_ok=True)
    return d


def test_preflight_ready_when_all_nine_trained(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(bp, "RES", str(tmp_path / "res"))
    monkeypatch.setattr(bp, "DATA", str(_data(tmp_path)))
    monkeypatch.setattr(bp, "DB", str(tmp_path / "db"))
    for label in bp.SWEEP:
        _trained_run(tmp_path, label)
    report, ok = bp.preflight()
    assert ok is True
    assert report["b1_trained"] == len(bp.SWEEP) == 9
    assert report["selection_evals_pending"] == list(bp.SWEEP)
    assert all(r["checkpoint"] == "checkpoint-1400" for r in report["runs"])


def test_preflight_not_ready_when_a_run_has_no_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(bp, "RES", str(tmp_path / "res"))
    monkeypatch.setattr(bp, "DATA", str(_data(tmp_path)))
    monkeypatch.setattr(bp, "DB", str(tmp_path / "db"))
    for label in bp.SWEEP:
        _trained_run(tmp_path, label, with_ckpt=(label != "bitnet_r32_all_lr1e4"))
    report, ok = bp.preflight()
    assert ok is False
    bad = [r for r in report["runs"] if r["checkpoint"] is None]
    assert [r["run"] for r in bad] == ["bitnet_r32_all_lr1e4"]


def test_preflight_not_ready_without_sample_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(bp, "RES", str(tmp_path / "res"))
    monkeypatch.setattr(bp, "DATA", str(tmp_path / "data_missing"))
    monkeypatch.setattr(bp, "DB", str(tmp_path / "db"))
    for label in bp.SWEEP:
        _trained_run(tmp_path, label)
    _report, ok = bp.preflight()
    assert ok is False


def test_plan_stage_is_read_only_and_exits_by_readiness(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "preflight", lambda: ({"runs": []}, False))
    monkeypatch.setattr(sys, "argv", ["b2", "--stage", "plan"])
    assert bp.main() == 2
    monkeypatch.setattr(bp, "preflight", lambda: ({"runs": []}, True))
    assert bp.main() == 0


def test_preflight_warns_when_best_epoch_adapter_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(bp, "RES", str(tmp_path / "res"))
    monkeypatch.setattr(bp, "DATA", str(_data(tmp_path)))
    monkeypatch.setattr(bp, "DB", str(tmp_path / "db"))
    for label in bp.SWEEP:
        d = _trained_run(tmp_path, label)
        # keep only step 1300 while history's best epoch is step 1400
        (d / "checkpoint-1400").rename(d / "checkpoint-1300")
    report, ok = bp.preflight()
    assert ok is True, "a mismatch is a warning, not a missing artifact"
    assert report["checkpoint_warnings"], report
    assert all(r["matches_best_epoch"] is False
               for r in report["runs"] if r["trained"])
