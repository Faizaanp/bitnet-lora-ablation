"""Tests for the unattended supervisor's decision logic (tools/supervisor.py).

The B1 -> B2 handoff is the automated transition that must not misfire: a
wrong decision either strands 9 finished runs (no B2) or launches B2 while
B1 still owns the GPU. These pin the policy without touching Colab.
"""
import importlib.util
import sys
from pathlib import Path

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
        assert sup.b2_is_complete(2) is True
        assert sup.b2_is_complete(1) is False
        assert sup.b2_is_complete(0) is False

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
