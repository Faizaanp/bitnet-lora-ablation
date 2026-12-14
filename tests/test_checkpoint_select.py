"""E55: evaluation checkpoint selection must match what the trainer writes.

The runs on disk contain Trainer's ``checkpoint-N`` directories only; nothing
writes ``checkpoint_epoch{N}`` or ``final``. Every consumer previously assumed
those names, so Phase-2 planned zero runnable paths and B2 pointed at a
nonexistent ``final/``.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from checkpoint_select import (  # noqa: E402
    best_epoch_from_history, has_usable_adapter, numeric_checkpoints,
    select_eval_checkpoint)


def adapter(d, size=2):
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"w" * size)
    (d / "adapter_config.json").write_text("{}")
    return d


def test_has_usable_adapter_rejects_missing_or_empty(tmp_path):
    assert has_usable_adapter(str(tmp_path)) is False
    empty = tmp_path / "e"
    empty.mkdir()
    (empty / "adapter_model.safetensors").write_bytes(b"")
    (empty / "adapter_config.json").write_text("{}")
    assert has_usable_adapter(str(empty)) is False
    assert has_usable_adapter(str(adapter(tmp_path / "ok"))) is True


def test_selects_checkpoint_step_from_history(tmp_path):
    """The real layout: only checkpoint-2100 exists, history names step 1400."""
    adapter(tmp_path / "checkpoint-1400")
    adapter(tmp_path / "checkpoint-2100")
    (tmp_path / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "step": 700, "val_ex": 30.0},
        {"epoch": 2, "step": 1400, "val_ex": 48.0},
        {"epoch": 3, "step": 2100, "val_ex": 44.0},
    ]))
    path, epoch, ex = select_eval_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint-1400"
    assert (epoch, ex) == (2, 48.0)


def test_prefers_epoch_dir_when_the_callback_made_one(tmp_path):
    adapter(tmp_path / "checkpoint_epoch2")
    adapter(tmp_path / "checkpoint-1400")
    (tmp_path / "eval_history.json").write_text(json.dumps(
        [{"epoch": 2, "step": 1400, "val_ex": 48.0}]))
    path, _, _ = select_eval_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint_epoch2"


def test_falls_back_to_highest_numeric_checkpoint_without_history(tmp_path):
    adapter(tmp_path / "checkpoint-200")
    adapter(tmp_path / "checkpoint-1000")
    path, epoch, _ = select_eval_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint-1000"
    assert epoch is None


def test_skips_incomplete_highest_checkpoint(tmp_path):
    adapter(tmp_path / "checkpoint-900")
    partial = tmp_path / "checkpoint-1000"
    partial.mkdir()
    (partial / "adapter_model.safetensors").write_bytes(b"")   # truncated
    (partial / "adapter_config.json").write_text("{}")
    path, _, _ = select_eval_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint-900"


def test_uses_run_root_when_adapter_saved_in_place(tmp_path):
    adapter(tmp_path)
    path, _, _ = select_eval_checkpoint(str(tmp_path))
    assert path == str(tmp_path)


def test_none_when_nothing_loadable(tmp_path):
    path, epoch, _ = select_eval_checkpoint(str(tmp_path / "absent"))
    assert path is None and epoch is None


def test_numeric_order_not_lexicographic(tmp_path):
    for n in (90, 1000, 200):
        (tmp_path / f"checkpoint-{n}").mkdir()
    names = [os.path.basename(p) for p in numeric_checkpoints(str(tmp_path))]
    assert names == ["checkpoint-1000", "checkpoint-200", "checkpoint-90"]


def test_truncated_history_does_not_raise(tmp_path):
    adapter(tmp_path / "checkpoint-700")
    (tmp_path / "eval_history.json").write_text("[{\"epoch\": 1,")
    epoch, ex, step = best_epoch_from_history(str(tmp_path))
    assert (epoch, ex, step) == (None, -1.0, None)
    assert select_eval_checkpoint(str(tmp_path))[0] is not None


# ---------------------------------------------------------------------------
# E64: a run whose best epoch was pruned must not be silently relabelled
# ---------------------------------------------------------------------------

def test_step_from_path():
    from checkpoint_select import step_from_path
    assert step_from_path("/runs/x/checkpoint-1400") == 1400
    assert step_from_path("/runs/x/checkpoint_epoch2") is None
    assert step_from_path("/runs/x/final") is None
    assert step_from_path(None) is None


def test_report_flags_missing_best_epoch_checkpoint(tmp_path):
    """History says epoch 2 = step 1400, but only step 1300 survived."""
    from checkpoint_select import selection_report
    adapter(tmp_path / "checkpoint-1300")
    (tmp_path / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "step": 700, "val_ex": 36.0},
        {"epoch": 2, "step": 1400, "val_ex": 48.0},
        {"epoch": 3, "step": 2100, "val_ex": 44.0},
    ]))
    rep = selection_report(str(tmp_path))
    assert rep["expected_step"] == 1400
    assert rep["actual_step"] == 1300
    assert rep["matches_best_epoch"] is False


def test_report_accepts_epoch_level_save(tmp_path):
    from checkpoint_select import selection_report
    adapter(tmp_path / "checkpoint_epoch2")
    (tmp_path / "eval_history.json").write_text(json.dumps(
        [{"epoch": 2, "step": 1400, "val_ex": 48.0}]))
    rep = selection_report(str(tmp_path))
    assert rep["actual_step"] is None
    assert rep["matches_best_epoch"] is True


def test_final_does_not_match_an_earlier_best_epoch(tmp_path):
    """E76: final/ is the last epoch; it cannot stand in for epoch 2."""
    from checkpoint_select import selection_report
    adapter(tmp_path / "final")
    (tmp_path / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "step": 700, "val_ex": 36.0},
        {"epoch": 2, "step": 1400, "val_ex": 48.0},
        {"epoch": 3, "step": 2100, "val_ex": 44.0},
    ]))
    rep = selection_report(str(tmp_path))
    assert rep["epoch"] == 2
    assert rep["matches_best_epoch"] is False


def test_final_matches_when_best_epoch_is_the_last(tmp_path):
    from checkpoint_select import selection_report
    adapter(tmp_path / "final")
    (tmp_path / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "step": 700, "val_ex": 36.0},
        {"epoch": 3, "step": 2100, "val_ex": 50.0},
    ]))
    assert selection_report(str(tmp_path))["matches_best_epoch"] is True


def test_in_place_run_root_adapter_only_matches_last_epoch(tmp_path):
    """E81: adapters saved at the run root are final-state, like final/."""
    from checkpoint_select import selection_report
    run = tmp_path / "bitnet_r4_attn_lr1e4"
    adapter(run)
    (run / "eval_history.json").write_text(json.dumps([
        {"epoch": 1, "step": 700, "val_ex": 36.0},
        {"epoch": 2, "step": 1400, "val_ex": 48.0},
        {"epoch": 3, "step": 2100, "val_ex": 44.0},
    ]))
    rep = selection_report(str(run))
    assert rep["matches_best_epoch"] is False


def test_malformed_epoch_suffix_is_not_a_match(tmp_path):
    from checkpoint_select import selection_report
    d = tmp_path / "checkpoint_epochX"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"w")
    (d / "adapter_config.json").write_text("{}")
    (tmp_path / "eval_history.json").write_text(json.dumps(
        [{"epoch": 2, "step": 1400, "val_ex": 48.0}]))
    assert selection_report(str(tmp_path))["matches_best_epoch"] is False
