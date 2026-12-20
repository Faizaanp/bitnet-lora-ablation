"""Tests for the Phase-2 orchestrator's planning logic (no GPU, no training).

Phase-2 is the only phase that measures throughput and energy, so it must not
run while training is active (contention would corrupt the numbers) and it
must not silently drop a path it cannot execute. These pin both decisions.
"""
import importlib.util
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "phase2", REPO / "notebooks" / "phase2_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p2 = load()


def mk_run(root, label, epochs=(1, 2, 3), val_ex=(20.0, 33.0, 31.0), final=True):
    d = Path(root) / label
    d.mkdir(parents=True, exist_ok=True)
    for e in epochs:
        ck = d / f"checkpoint_epoch{e}"
        ck.mkdir(exist_ok=True)
        # E55: selection now requires a loadable adapter, not just a directory
        (ck / "adapter_model.safetensors").write_bytes(b"w")
        (ck / "adapter_config.json").write_text("{}")
    if final:
        fc = d / "final"
        fc.mkdir(exist_ok=True)
        (fc / "adapter_model.safetensors").write_bytes(b"w")
        (fc / "adapter_config.json").write_text("{}")
    (d / "eval_history.json").write_text(json.dumps(
        [{"epoch": e, "val_ex": v} for e, v in zip(epochs, val_ex)]))
    return d


class TestBestCheckpoint:
    def test_picks_highest_val_ex_epoch(self, tmp_path, monkeypatch):
        mk_run(tmp_path, "bitnet_r4_attn_lr1e4")
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        got = p2.best_checkpoint("bitnet_r4_attn_lr1e4")
        assert Path(got).name == "checkpoint_epoch2"      # 33.0 is the max

    def test_falls_back_to_final_without_history(self, tmp_path, monkeypatch):
        d = Path(tmp_path) / "x"
        (d / "final").mkdir(parents=True)
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        assert Path(p2.best_checkpoint("x")).name == "final"

    def test_missing_epoch_dir_falls_back(self, tmp_path, monkeypatch):
        d = Path(tmp_path) / "y"
        (d / "final").mkdir(parents=True)
        (d / "eval_history.json").write_text(
            json.dumps([{"epoch": 7, "val_ex": 40.0}]))
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        assert Path(p2.best_checkpoint("y")).name == "final"


class TestPlan:
    def test_only_hf_paths_when_no_gguf(self, tmp_path, monkeypatch):
        mk_run(tmp_path, "bitnet_r4_attn_lr1e4")
        mk_run(tmp_path, "qwen_4bit_seed42")
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        monkeypatch.setattr(p2, "LLAMA_BIN", str(tmp_path / "nope"))
        monkeypatch.setattr(p2, "GGUF_CANDIDATES", [str(tmp_path / "nope.gguf")])
        monkeypatch.setattr(p2, "training_active", lambda: False)
        p = p2.plan()
        assert "hf_eager_bitnet" in p["paths"]
        assert "hf_compile_bitnet" in p["paths"]
        assert "hf_eager_qwen" in p["paths"]
        assert "llamacpp_bitnet" not in p["paths"]
        assert p["llamacpp_binary"] is None and p["gguf"] is None
        assert p["adapter_gap"] is True
        # E41: stage_engines reads this key; plan() only listed the string path
        assert p["llamacpp_bitnet"] is False

    def test_llamacpp_included_when_binary_and_gguf_present(self, tmp_path, monkeypatch):
        mk_run(tmp_path, "bitnet_r4_attn_lr1e4")
        binp = tmp_path / "llama-cli"
        binp.write_text("")
        gguf = tmp_path / "m.gguf"
        gguf.write_text("")
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        monkeypatch.setattr(p2, "LLAMA_BIN", str(binp))
        monkeypatch.setattr(p2, "GGUF_CANDIDATES", [str(gguf)])
        monkeypatch.setattr(p2, "training_active", lambda: False)
        assert "llamacpp_bitnet" in p2.plan()["paths"]
        assert p2.plan()["llamacpp_bitnet"] is True

    def test_nothing_runnable_without_checkpoints(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        monkeypatch.setattr(p2, "LLAMA_BIN", str(tmp_path / "no"))
        monkeypatch.setattr(p2, "GGUF_CANDIDATES", [str(tmp_path / "no.gguf")])
        monkeypatch.setattr(p2, "training_active", lambda: False)
        p = p2.plan()
        assert p["paths"] == []
        assert p["adapter_gap"] is False

    def test_reports_training_active(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p2, "RUNS", str(tmp_path))
        monkeypatch.setattr(p2, "LLAMA_BIN", str(tmp_path / "no"))
        monkeypatch.setattr(p2, "GGUF_CANDIDATES", [str(tmp_path / "no.gguf")])
        monkeypatch.setattr(p2, "training_active", lambda: True)
        assert p2.plan()["blocked_by_training"] is True


class TestMainGuards:
    def test_refuses_to_benchmark_during_training(self, monkeypatch, capsys):
        monkeypatch.setattr(p2, "plan", lambda: {
            "bitnet_checkpoint": "/x", "qwen_checkpoint": None,
            "llamacpp_binary": None, "gguf": None, "paths": ["hf_eager_bitnet"],
            "adapter_gap": True, "blocked_by_training": True})
        monkeypatch.setattr(p2.sys, "argv", ["phase2", "--stage", "engines"])
        rc = p2.main()
        assert rc == 2
        assert "refused" in capsys.readouterr().out.lower()

    def test_plan_stage_is_read_only(self, monkeypatch):
        monkeypatch.setattr(p2, "plan", lambda: {"paths": []})
        monkeypatch.setattr(p2.sys, "argv", ["phase2", "--stage", "plan"])
        assert p2.main() == 0


class TestPgrepPatterns:
    def test_training_detection_uses_bracketed_patterns(self):
        import inspect
        src = inspect.getsource(p2.training_active)
        assert "[b]1_local_runner" in src and "[t]rain_bitnet" in src


class TestStageEngines:
    """E41/E39: the stage that runs after hours of GPU work must not KeyError,
    and each engine result must land in the filename phase2 later looks for.
    """

    def _plan(self, **over):
        p = {"bitnet_checkpoint": "/ckpt", "qwen_checkpoint": "/qwen",
             "llamacpp_binary": "/bin/llama-cli", "gguf": "/m.gguf",
             "paths": ["hf_eager_bitnet"], "adapter_gap": True,
             "llamacpp_bitnet": True, "blocked_by_training": False}
        p.update(over)
        return p

    def test_runs_every_planned_path_without_keyerror(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)

        p2.stage_engines(self._plan())

        names = [c[c.index("--output_file") + 1] for c in calls]
        assert names == ["benchmark_hf_eager_bitnet.json",
                         "benchmark_hf_compile_bitnet.json",
                         "benchmark_hf_eager_qwen_4bit.json",
                         "benchmark_llamacpp_bitnet.json"]

    def test_skips_paths_that_already_produced_their_file(self, tmp_path, monkeypatch):
        calls = []
        (tmp_path / "benchmark_hf_eager_bitnet.json").write_text("{}")
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)

        p2.stage_engines(self._plan(llamacpp_bitnet=False))

        names = [c[c.index("--output_file") + 1] for c in calls]
        assert "benchmark_hf_eager_bitnet.json" not in names
        assert p2.FAILED == []

    def test_records_failed_job(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: 1)

        p2.stage_engines(self._plan(llamacpp_bitnet=False))

        assert p2.FAILED, "a non-zero engine run must not be reported as success"


class TestAdapterGapGamma:
    """E49: the headline needs gamma; derive it from the base weights."""

    def test_passes_gamma_from_model_when_present(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "find_base_model", lambda: str(tmp_path / "bf16"))
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)

        p2.stage_adapter_gap({"bitnet_checkpoint": "/ckpt"})

        cmd = calls[0]
        assert "--gamma_from_model" in cmd
        assert cmd[cmd.index("--gamma_from_model") + 1] == str(tmp_path / "bf16")

    def test_still_records_deltas_without_base_model(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "find_base_model", lambda: None)
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)

        p2.stage_adapter_gap({"bitnet_checkpoint": "/ckpt"})

        assert "--gamma_from_model" not in calls[0]
        assert p2.FAILED == []

    def test_failure_is_recorded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "find_base_model", lambda: None)
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: 3)

        p2.stage_adapter_gap({"bitnet_checkpoint": "/ckpt"})

        assert p2.FAILED == ["adapter_gap: rc=3"]

    def test_finds_hf_cache_snapshot_when_content_copy_absent(self, tmp_path, monkeypatch):
        """E50: a runtime that only trained has the weights in the HF cache."""
        snap = tmp_path / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(b"w")
        monkeypatch.setattr(p2, "BASE_MODEL_CANDIDATES", [str(tmp_path / "nope")])
        monkeypatch.setattr(p2, "BASE_MODEL_GLOBS",
                            [str(tmp_path / "snapshots" / "*")])
        assert p2.find_base_model() == str(snap)

    def test_find_base_model_none_when_nothing_has_weights(self, tmp_path, monkeypatch):
        empty = tmp_path / "empty"
        empty.mkdir()
        monkeypatch.setattr(p2, "BASE_MODEL_CANDIDATES", [str(empty)])
        monkeypatch.setattr(p2, "BASE_MODEL_GLOBS", [str(tmp_path / "no" / "*")])
        assert p2.find_base_model() is None


class TestEscapeStage:
    def test_skips_when_escape_payload_exists(self, tmp_path, monkeypatch):
        (tmp_path / "escape_paths.json").write_text("{}")
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        calls = []
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)
        p2.stage_escape({"bitnet_checkpoint": "/ckpt"})
        assert calls == []

    def test_missing_checkpoint_is_recorded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p2, "RES", str(tmp_path))
        monkeypatch.setattr(p2, "FAILED", [])
        p2.stage_escape({"bitnet_checkpoint": None})
        assert any("escape" in f for f in p2.FAILED)

    def test_builds_subset_and_writes_payload_with_a3_unavailable(self, tmp_path, monkeypatch):
        data = tmp_path / "data"
        data.mkdir()
        (data / "dev_subset_300.jsonl").write_text("{}\n")
        res = tmp_path / "res"
        res.mkdir()
        calls = []
        monkeypatch.setattr(p2, "RES", str(res))
        monkeypatch.setattr(p2, "DATA", str(data))
        monkeypatch.setattr(p2, "DB", str(tmp_path / "db"))
        monkeypatch.setattr(p2, "FAILED", [])
        monkeypatch.setattr(p2, "find_base_model", lambda: None)
        monkeypatch.setattr(p2, "selected_bitnet_label", lambda: None)
        monkeypatch.setattr(p2, "run", lambda cmd, timeout=None: calls.append(cmd) or 0)
        p2.stage_escape({"bitnet_checkpoint": "/ckpt"})
        payload = json.loads((res / "escape_paths.json").read_text())
        assert payload["paths"]["A3_runtime_lora_llamacpp"]["available"] is False
        assert payload["finalist_checkpoint"] == "/ckpt"
        # A1 must not silently pass when no base model is available
        assert any("A1" in f for f in p2.FAILED)
