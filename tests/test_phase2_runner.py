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
        (d / f"checkpoint_epoch{e}").mkdir(exist_ok=True)
    if final:
        (d / "final").mkdir(exist_ok=True)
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
