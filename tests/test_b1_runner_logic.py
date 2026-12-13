"""Tests for the B1 sweep runner's advance/resume decision (E26).

The single most expensive failure mode in this project is a finished run that
the runner does not move past, or an interrupted run that restarts from
scratch. Both are decided by `pending_configs` + `latest_numeric_ckpt`, so
they are pinned here rather than discovered on the GPU.
"""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_runner():
    spec = importlib.util.spec_from_file_location(
        "b1_runner", REPO / "notebooks" / "b1_local_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = load_runner()


def mk_run(root, label, metrics=False, ckpts=(), epoch_ckpts=()):
    d = Path(root) / label
    d.mkdir(parents=True, exist_ok=True)
    if metrics:
        (d / "metrics.json").write_text(json.dumps({"run": label}))
    for c in ckpts:
        (d / c).mkdir()
    for c in epoch_ckpts:
        (d / c).mkdir()
    return d


class TestPendingConfigs:
    def test_all_nine_pending_on_a_clean_volume(self, tmp_path):
        pending = runner.pending_configs(runner.SWEEP, str(tmp_path))
        assert len(pending) == 9
        assert pending[0][0] == runner.SWEEP[0][0]

    def test_advances_past_a_finished_run(self, tmp_path):
        """The exact milestone we are waiting for: run 1 writes metrics.json,
        runner must now start config 2 and not repeat config 1."""
        first = runner.SWEEP[0][0]
        mk_run(tmp_path, first, metrics=True, ckpts=["checkpoint-100"])
        pending = runner.pending_configs(runner.SWEEP, str(tmp_path))
        assert len(pending) == 8
        assert pending[0][0] == runner.SWEEP[1][0]
        assert first not in [p[0] for p in pending]

    def test_interrupted_run_resumes_from_latest_numeric_checkpoint(self, tmp_path):
        first = runner.SWEEP[0][0]
        mk_run(tmp_path, first, ckpts=["checkpoint-100", "checkpoint-200",
                                       "checkpoint-1000"])
        pending = runner.pending_configs(runner.SWEEP, str(tmp_path))
        label, _cfg, ckpt = pending[0]
        assert label == first
        assert Path(ckpt).name == "checkpoint-1000", "highest numeric wins"

    def test_epoch_checkpoints_are_never_chosen_for_resume(self, tmp_path):
        """E17 B4: checkpoint_epochN lives in the same dir; resuming from it
        would skip optimizer state shaped like an HF checkpoint-N."""
        first = runner.SWEEP[0][0]
        mk_run(tmp_path, first, epoch_ckpts=["checkpoint_epoch1"],
               ckpts=["checkpoint-100"])
        _label, _cfg, ckpt = runner.pending_configs(runner.SWEEP, str(tmp_path))[0]
        assert Path(ckpt).name == "checkpoint-100"

    def test_no_resume_when_only_epoch_dirs_exist(self, tmp_path):
        first = runner.SWEEP[0][0]
        mk_run(tmp_path, first, epoch_ckpts=["checkpoint_epoch1"])
        _label, _cfg, ckpt = runner.pending_configs(runner.SWEEP, str(tmp_path))[0]
        assert ckpt is None, "must start fresh rather than resume a non-HF dir"

    def test_nothing_pending_when_all_done(self, tmp_path):
        for label, _ in runner.SWEEP:
            mk_run(tmp_path, label, metrics=True)
        assert runner.pending_configs(runner.SWEEP, str(tmp_path)) == []

    def test_sweep_order_is_preserved(self, tmp_path):
        mk_run(tmp_path, runner.SWEEP[0][0], metrics=True)
        mk_run(tmp_path, runner.SWEEP[2][0], metrics=True)
        labels = [p[0] for p in runner.pending_configs(runner.SWEEP, str(tmp_path))]
        assert labels == [runner.SWEEP[1][0]] + [l for l, _ in runner.SWEEP[3:]]


class TestSweepDefinition:
    def test_nine_configs_and_expected_design(self):
        assert len(runner.SWEEP) == 9
        names = [l for l, _ in runner.SWEEP]
        # rank sweep
        for r in (4, 8, 16, 32):
            assert f"bitnet_r{r}_all_lr1e4" in names
        # module sweep
        assert "bitnet_r4_attn_lr1e4" in names and "bitnet_r4_mlp_lr1e4" in names
        # lr sweep (1e-4 covered by the attn run above); labels use the v1
        # convention "lr5e5"/"lr2e4"/"lr5e4" (no hyphen)
        for lr in ("5e5", "2e4", "5e4"):
            assert f"bitnet_r4_attn_lr{lr}" in names

    def test_labels_match_b2_pipeline_keys(self):
        """Cross-file consistency: b2_pipeline must evaluate exactly the dirs
        b1_local_runner produced, or stage A silently evaluates nothing."""
        spec = importlib.util.spec_from_file_location(
            "b2_pipeline", REPO / "notebooks" / "b2_pipeline.py")
        bp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bp)
        assert [l for l, _ in runner.SWEEP] == list(bp.SWEEP.keys())

    def test_learning_rates_match_the_spec(self):
        lrs = sorted({cfg["learning_rate"] for _l, cfg in runner.SWEEP})
        assert lrs == ["1e-4", "2e-4", "5e-4", "5e-5"]
        ranks = sorted({cfg["rank"] for _l, cfg in runner.SWEEP})
        assert ranks == [4, 8, 16, 32]


    def test_sweep_is_exactly_the_approved_nine(self):
        """E62: six of these runs cost ~30 GPU-hours; a silent edit to rank,
        modules or LR would invalidate them one by one rather than fail fast."""
        expected = [
            ("bitnet_r4_all_lr1e4", 4, runner.ALL, "1e-4"),
            ("bitnet_r8_all_lr1e4", 8, runner.ALL, "1e-4"),
            ("bitnet_r16_all_lr1e4", 16, runner.ALL, "1e-4"),
            ("bitnet_r32_all_lr1e4", 32, runner.ALL, "1e-4"),
            ("bitnet_r4_attn_lr1e4", 4, runner.ATTN, "1e-4"),
            ("bitnet_r4_mlp_lr1e4", 4, runner.MLP, "1e-4"),
            ("bitnet_r4_attn_lr5e5", 4, runner.ATTN, "5e-5"),
            ("bitnet_r4_attn_lr2e4", 4, runner.ATTN, "2e-4"),
            ("bitnet_r4_attn_lr5e4", 4, runner.ATTN, "5e-4"),
        ]
        got = [(label, cfg["rank"], list(cfg["target_modules"]),
                cfg["learning_rate"]) for label, cfg in runner.SWEEP]
        assert got == [(l, r, list(m), lr) for l, r, m, lr in expected]
        assert len(runner.SWEEP) == 9

    def test_lr_sweep_varies_one_thing_at_a_time(self):
        """The three LR runs must share rank, modules and only differ in LR."""
        lr_runs = [(l, c) for l, c in runner.SWEEP
                   if c["learning_rate"] != "1e-4"]
        assert len(lr_runs) == 3
        shapes = {(c["rank"], tuple(c["target_modules"])) for _l, c in lr_runs}
        assert shapes == {(4, tuple(runner.ATTN))}
        assert {c["learning_rate"] for _l, c in lr_runs} == {"5e-5", "2e-4", "5e-4"}
