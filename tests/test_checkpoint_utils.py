"""E43: resume must never target a half-written checkpoint.

Checkpoints are saved every 100 steps, so a reclaim lands mid-save often. A
directory with adapter weights but no trainer_state.json makes
``Trainer.train(resume_from_checkpoint=...)`` raise, and metrics.json is never
written, so an unattended supervisor retries the same directory forever.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from checkpoint_utils import is_resumable, latest_resumable_checkpoint  # noqa: E402


def make_ckpt(root, name, complete=True):
    d = root / name
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"w")
    if complete:
        (d / "trainer_state.json").write_text('{"global_step": 1}')
        (d / "optimizer.pt").write_bytes(b"x")
    return d


def test_is_resumable_requires_both_state_and_optimizer(tmp_path):
    full = make_ckpt(tmp_path, "checkpoint-100")
    assert is_resumable(str(full)) is True

    no_state = make_ckpt(tmp_path, "checkpoint-200", complete=False)
    assert is_resumable(str(no_state)) is False

    only_state = make_ckpt(tmp_path, "checkpoint-300", complete=False)
    (only_state / "trainer_state.json").write_text("{}")
    assert is_resumable(str(only_state)) is False


def test_picks_newest_resumable_and_reports_skipped(tmp_path):
    make_ckpt(tmp_path, "checkpoint-100")
    make_ckpt(tmp_path, "checkpoint-200", complete=False)   # half-written
    path, skipped = latest_resumable_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint-100"
    assert skipped == ["checkpoint-200"]


def test_none_when_no_resumable_checkpoint(tmp_path):
    make_ckpt(tmp_path, "checkpoint-700", complete=False)
    path, skipped = latest_resumable_checkpoint(str(tmp_path))
    assert path is None
    assert skipped == ["checkpoint-700"]


def test_numeric_ordering_not_lexicographic(tmp_path):
    make_ckpt(tmp_path, "checkpoint-900")
    make_ckpt(tmp_path, "checkpoint-1000")
    path, _ = latest_resumable_checkpoint(str(tmp_path))
    assert os.path.basename(path) == "checkpoint-1000"


def test_ignores_non_numeric_and_missing_dir(tmp_path):
    make_ckpt(tmp_path, "checkpoint_epoch3")
    path, skipped = latest_resumable_checkpoint(str(tmp_path))
    assert path is None and skipped == []
    assert latest_resumable_checkpoint(str(tmp_path / "absent")) == (None, [])
