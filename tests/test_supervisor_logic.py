"""Tests for the unattended supervisor's decision logic (tools/supervisor.py).

The B1 -> B2 handoff is the automated transition that must not misfire: a
wrong decision either strands 9 finished runs (no B2) or launches B2 while
B1 still owns the GPU. These pin the policy without touching Colab.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "supervisor", REPO / "tools" / "supervisor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = load()


class TestB2Handoff:
    def test_launches_only_at_9_of_9(self):
        assert sup.should_launch_b2(9, launched_b2=False, b1_only=False) is True
        for done in (0, 1, 8):
            assert sup.should_launch_b2(done, launched_b2=False,
                                        b1_only=False) is False

    def test_never_launches_twice(self):
        assert sup.should_launch_b2(9, launched_b2=True, b1_only=False) is False

    def test_respects_b1_only(self):
        assert sup.should_launch_b2(9, launched_b2=False, b1_only=True) is False

    def test_over_complete_still_launches(self):
        # defensive: more dirs than expected must not block B2
        assert sup.should_launch_b2(10, launched_b2=False, b1_only=False) is True


class TestB2Completion:
    def test_requires_both_artifacts(self):
        # E73: membership, not a count. selection.json + seed_aggregate.json is
        # 2 files but NOT complete - stage F writes the aggregate before the
        # pair test, so that state is exactly "stats missing".
        assert sup.b2_is_complete(
            ["seed_aggregate.json", "stats_pair_best_qwen.json"]) is True
        assert sup.b2_is_complete(
            ["selection.json", "seed_aggregate.json"]) is False
        assert sup.b2_is_complete(["selection.json"]) is False
        assert sup.b2_is_complete([]) is False

    def test_legacy_int_caller_cannot_claim_completion_with_two(self):
        assert sup.b2_is_complete(2) is False

    def test_artifact_names_are_the_ones_b2_pipeline_writes(self):
        assert set(sup.B2_DONE_FILES) == {
            "seed_aggregate.json", "stats_pair_best_qwen.json"}


class TestRunnerRelaunch:
    def test_relaunch_only_when_dead_and_work_remains(self):
        assert sup.runner_needs_relaunch(3, launched_b2=False, alive=False) is True

    def test_no_duplicate_when_alive(self):
        assert sup.runner_needs_relaunch(3, launched_b2=False, alive=True) is False

    def test_no_relaunch_after_b1_done(self):
        assert sup.runner_needs_relaunch(9, launched_b2=False, alive=False) is False

    def test_no_relaunch_once_b2_owns_the_gpu(self):
        assert sup.runner_needs_relaunch(5, launched_b2=True, alive=False) is False


class TestAcceleratorPolicy:
    def test_l4_only_by_default(self):
        """User decision: L4 only (cheaper than G4)."""
        import inspect
        src = inspect.getsource(sup.main)
        assert 'default="L4"' in src


class TestB1Total:
    def test_matches_the_sweep_definition(self):
        """Supervisor's 9 must equal b1_local_runner's SWEEP length."""
        spec = importlib.util.spec_from_file_location(
            "runner", REPO / "notebooks" / "b1_local_runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        assert sup.B1_TOTAL == len(runner.SWEEP)


class TestRunTimeoutDoesNotWedge:
    """E89: a timed-out helper that leaves a grandchild holding the stdout/stderr
    pipes used to block subprocess.run in communicate() forever (the supervisor
    froze 19:55-20:09 after its ssh fallback launched B2). run() must kill the
    whole tree and raise TimeoutExpired promptly."""

    @pytest.mark.skipif(sys.platform != "win32", reason="pipe-inheritance wedge is Windows-specific")
    def test_grandchild_holding_pipes_does_not_block_timeout(self):
        import time
        t0 = time.monotonic()
        script = ("import subprocess, sys, time\n"
                  "subprocess.run([sys.executable, '-c', "
                  "'import time; time.sleep(120)'])\n")
        with pytest.raises(Exception) as ei:
            sup.run([sys.executable, "-c", script], timeout=2)
        assert ei.type.__name__ == "TimeoutExpired"
        assert time.monotonic() - t0 < 45


class TestCheckpointRestoreRoundTrip:
    """The reclaim path is what protects ~40 h of runs; its local half must be
    proven to round-trip byte-for-byte before it is ever needed (E31)."""

    def test_pack_then_extract_preserves_files(self, tmp_path):
        import tarfile
        ckpt = tmp_path / "bitnet_r4_all_lr1e4" / "checkpoint-2100"
        (ckpt / "nested").mkdir(parents=True)
        (ckpt / "adapter_config.json").write_text('{"r": 4}')
        (ckpt / "adapter_model.safetensors").write_bytes(b"\x00\x01\x02")
        (ckpt / "nested" / "trainer_state.json").write_text('{"step": 2100}')

        tgz = sup.pack_checkpoint(ckpt)
        assert tgz.exists()

        dest = tmp_path / "restored"
        dest.mkdir()
        with tarfile.open(tgz) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:      # Python 3.11
                t.extractall(dest)
        root = dest / "checkpoint-2100"
        assert (root / "adapter_config.json").read_text() == '{"r": 4}'
        assert (root / "adapter_model.safetensors").read_bytes() == b"\x00\x01\x02"
        assert (root / "nested" / "trainer_state.json").read_text() == '{"step": 2100}'

    def test_archive_root_is_the_checkpoint_name(self, tmp_path):
        import tarfile
        ckpt = tmp_path / "run" / "checkpoint-100"
        ckpt.mkdir(parents=True)
        (ckpt / "x.json").write_text("{}")
        tgz = sup.pack_checkpoint(ckpt)
        with tarfile.open(tgz) as t:
            names = t.getnames()
        assert all(n == "checkpoint-100" or n.startswith("checkpoint-100/")
                   for n in names), names

    def test_newest_local_checkpoint_is_numeric(self, tmp_path):
        d = tmp_path / "run"
        for name in ("checkpoint-100", "checkpoint-1000", "checkpoint-200",
                     "checkpoint_epoch3"):
            (d / name).mkdir(parents=True)
            # E37: only complete Trainer checkpoints are candidates
            (d / name / "trainer_state.json").write_text('{"global_step": 1}')
            (d / name / "optimizer.pt").write_bytes(b"x")
        assert sup.newest_local_checkpoint(d).name == "checkpoint-1000"

    def test_newest_local_checkpoint_skips_adapter_only(self, tmp_path):
        """E37: a weights-only checkpoint would crash --resume with
        ValueError on trainer_state.json, so it must not be selected."""
        d = tmp_path / "run"
        old = d / "checkpoint-300"
        old.mkdir(parents=True)
        (old / "trainer_state.json").write_text('{"global_step": 300}')
        (old / "optimizer.pt").write_bytes(b"x")
        newer = d / "checkpoint-600"
        newer.mkdir(parents=True)
        (newer / "adapter_model.safetensors").write_bytes(b"w")
        (newer / "adapter_config.json").write_text("{}")
        assert sup.newest_local_checkpoint(d).name == "checkpoint-300"

    def test_none_when_every_checkpoint_is_adapter_only(self, tmp_path):
        """Restoring nothing is correct: the run restarts cleanly."""
        d = tmp_path / "run"
        ck = d / "checkpoint-600"
        ck.mkdir(parents=True)
        (ck / "adapter_model.safetensors").write_bytes(b"w")
        assert sup.newest_local_checkpoint(d) is None
        assert sup.is_resumable_checkpoint(ck) is False

    def test_newest_local_checkpoint_none_when_empty(self, tmp_path):
        d = tmp_path / "run"
        d.mkdir()
        assert sup.newest_local_checkpoint(d) is None


class TestArtifactRestore:
    """E32: after a reclaim the runtime must know which runs are already done,
    otherwise b1_local_runner repeats them (~5 h each)."""

    def _snap(self, root, name, files):
        d = root / name / "runs"
        for rel, payload in files.items():
            f = d / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(payload))

    def test_pack_contains_metrics_and_status(self, tmp_path, monkeypatch):
        import tarfile
        self._snap(tmp_path, "20260101_000000", {
            "bitnet_r4_all_lr1e4/metrics.json": {"rank": 4},
            "b1_status.json": {"bitnet_r4_all_lr1e4": "OK"},
        })
        monkeypatch.setattr(sup, "LOCAL_RUNS", tmp_path)
        tgz = sup.pack_artifacts(tmp_path / "a.tgz")
        names = tarfile.open(tgz).getnames()
        assert any(n.endswith("bitnet_r4_all_lr1e4/metrics.json") for n in names)
        assert any(n.endswith("b1_status.json") for n in names)

    def test_newest_snapshot_wins(self, tmp_path, monkeypatch):
        import tarfile
        self._snap(tmp_path, "20260101_000000",
                   {"run/metrics.json": {"v": "old"}})
        self._snap(tmp_path, "20260102_000000",
                   {"run/metrics.json": {"v": "new"}})
        monkeypatch.setattr(sup, "LOCAL_RUNS", tmp_path)
        tgz = sup.pack_artifacts(tmp_path / "a.tgz")
        with tarfile.open(tgz) as t:
            member = [m for m in t.getmembers()
                      if m.name.endswith("run/metrics.json")][0]
            got = json.loads(t.extractfile(member).read())
        assert got == {"v": "new"}

    def test_no_snapshots_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sup, "LOCAL_RUNS", tmp_path)
        assert sup.pack_artifacts(tmp_path / "a.tgz") is None


class TestB2Relaunch:
    """E57: a dead pipeline must be restarted, but not forever."""

    def test_relaunch_when_dead_and_incomplete(self):
        assert sup.b2_needs_relaunch({"complete": False, "alive": False}, 0)

    def test_no_relaunch_while_alive(self):
        assert not sup.b2_needs_relaunch({"complete": False, "alive": True}, 0)

    def test_no_relaunch_when_complete(self):
        assert not sup.b2_needs_relaunch({"complete": True, "alive": False}, 0)

    def test_budget_is_bounded(self):
        assert not sup.b2_needs_relaunch({"alive": False}, 3)
        assert sup.b2_needs_relaunch({"alive": False}, 2)

    def test_empty_status_is_treated_as_dead(self):
        assert sup.b2_needs_relaunch({}, 0)


class TestEpochSaveMirroring:
    """E65: the best-epoch adapter must survive a runtime death."""

    def _ckpt(self, root, name="checkpoint-100", epoch=None):
        d = root / "run" / name
        d.mkdir(parents=True)
        (d / "trainer_state.json").write_text("{}")
        (d / "optimizer.pt").write_bytes(b"x")
        return d

    def test_pack_includes_epoch_saves(self, tmp_path):
        import tarfile
        ck = self._ckpt(tmp_path)
        ep = tmp_path / "run" / "checkpoint_epoch2"
        ep.mkdir()
        (ep / "adapter_model.safetensors").write_bytes(b"w")
        tgz = sup.pack_checkpoint(ck, extra_dirs=[ep])
        with tarfile.open(tgz) as t:
            names = t.getnames()
        assert any(n.startswith("checkpoint_epoch2") for n in names), names
        assert any(n.startswith("checkpoint-100") for n in names), names

    def test_non_epoch_extras_are_ignored(self, tmp_path):
        import tarfile
        ck = self._ckpt(tmp_path)
        stray = tmp_path / "run" / "final"
        stray.mkdir()
        (stray / "adapter_model.safetensors").write_bytes(b"w")
        tgz = sup.pack_checkpoint(ck, extra_dirs=[stray])
        with tarfile.open(tgz) as t:
            names = t.getnames()
        assert not any(n.startswith("final") for n in names), names


class TestB2PreflightGate:
    """E71: done=9 is necessary but not sufficient to launch B2."""

    def test_not_ready_blocks_launch(self):
        assert sup.should_launch_b2(9, launched_b2=False, b1_only=False,
                                    preflight_ready=False) is False

    def test_ready_launches(self):
        assert sup.should_launch_b2(9, launched_b2=False, b1_only=False,
                                    preflight_ready=True) is True

    def test_default_is_backwards_compatible(self):
        assert sup.should_launch_b2(9, launched_b2=False, b1_only=False) is True


class TestResultsMirroring:
    """E74: B2's artifacts live under results/, not runs/."""

    def test_pack_artifacts_includes_results_tree(self, tmp_path, monkeypatch):
        import tarfile
        snap = tmp_path / "20260101_000000"
        (snap / "runs" / "r1").mkdir(parents=True)
        (snap / "runs" / "r1" / "metrics.json").write_text("{}")
        (snap / "results" / "b2" / "run1").mkdir(parents=True)
        (snap / "results" / "b2" / "run1" / "eval_summary_dev.json").write_text("{}")
        (snap / "results" / "selection.json").write_text("{}")
        monkeypatch.setattr(sup, "LOCAL_RUNS", tmp_path)
        tgz = sup.pack_artifacts(tmp_path / "a.tgz")
        with tarfile.open(tgz) as t:
            names = set(t.getnames())
        assert "runs/r1/metrics.json" in names
        assert "results/b2/run1/eval_summary_dev.json" in names
        assert "results/selection.json" in names


class TestTrackedHistoryFill:
    """E85: a completion the mirror missed must be filled from tracked copies."""

    def test_missing_plan_flags_only_absent_runtime_files(self, tmp_path):
        d = tmp_path / "bitnet_r4_all_lr1e4"
        d.mkdir()
        (d / "metrics.json").write_text("{}")
        (d / "eval_history.json").write_text("[]")
        present = {"/content/runs/bitnet_r4_all_lr1e4/metrics.json"}
        plan = sup.missing_tracked_plan(tmp_path, lambda p: p in present)
        assert {(r, n) for r, n, _ in plan} == {
            ("bitnet_r4_all_lr1e4", "eval_history.json")}

    def test_nothing_missing_when_all_present(self, tmp_path):
        d = tmp_path / "r"
        d.mkdir()
        (d / "metrics.json").write_text("{}")
        assert sup.missing_tracked_plan(tmp_path, lambda p: True) == []

    def test_no_tracked_dir_is_empty(self, tmp_path):
        assert sup.tracked_history_files(tmp_path / "absent") == []


class TestB2Adoption:
    """E86: a running B2 must be adopted, never launched a second time."""

    def test_running_b2_is_adopted_at_done9(self):
        assert sup.adopt_if_running(9, False, False, {"alive": True}) is True

    def test_no_b2_running_is_not_adopted(self):
        assert sup.adopt_if_running(9, False, False, {"alive": False}) is False
        assert sup.adopt_if_running(9, False, False, None) is False

    def test_not_adopted_before_b1_finishes_or_in_b1_only(self):
        assert sup.adopt_if_running(8, False, False, {"alive": True}) is False
        assert sup.adopt_if_running(9, False, True, {"alive": True}) is False

    def test_already_launched_stays_launched(self):
        assert sup.adopt_if_running(9, True, False, {}) is True


class TestE87RelaunchNoop:
    """A refused relaunch (already running) must not consume the budget."""

    def test_refusal_is_noop(self):
        assert sup.relaunch_was_noop(
            {"launched": False, "reason": "b2_pipeline already running"}) is True

    def test_real_launch_not_noop(self):
        assert sup.relaunch_was_noop({"launched": True}) is False
        assert sup.relaunch_was_noop(None) is False
