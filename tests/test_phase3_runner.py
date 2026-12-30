"""Tests for the Phase-3 orchestrator (notebooks/phase3_runner.py).

Phase-3 reuses the Spider trainers unchanged, which imposes a file-layout
contract (E33). These pin that contract and the job naming, so the phase
cannot silently train on the wrong split.
"""
import importlib.util
import json
import sys

import pytest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "phase3", REPO / "notebooks" / "phase3_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p3 = load()


def write_task(tmp_path, task, n=40):
    cfg = p3.TASKS[task]
    rows = [{"prompt": f"p{i}", "text": f"p{i}x", "gold": f"g{i}",
             "input_text": f"i{i}", "task": task} for i in range(n)]
    with open(tmp_path / cfg["train"], "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


class TestBuildTaskSplits:
    def test_writes_trainer_filenames(self, tmp_path):
        write_task(tmp_path, "extraction")
        info = p3.build_task_splits("extraction", str(tmp_path))
        d = Path(info["dir"])
        assert (d / "spider_train.jsonl").is_file()
        assert (d / "spider_val.jsonl").is_file()
        assert info["train"] + info["val"] == 40

    def test_split_is_ten_percent_and_nonempty(self, tmp_path):
        write_task(tmp_path, "classification", n=100)
        info = p3.build_task_splits("classification", str(tmp_path))
        assert info["val"] == 10 and info["train"] == 90

    def test_deterministic_for_same_seed(self, tmp_path):
        write_task(tmp_path, "extraction")
        a = p3.build_task_splits("extraction", str(tmp_path))
        train_a = (Path(a["dir"]) / "spider_train.jsonl").read_text()
        b = p3.build_task_splits("extraction", str(tmp_path))
        train_b = (Path(b["dir"]) / "spider_train.jsonl").read_text()
        assert train_a == train_b

    def test_missing_source_returns_none(self, tmp_path):
        assert p3.build_task_splits("extraction", str(tmp_path)) is None

    def test_no_example_is_lost(self, tmp_path):
        write_task(tmp_path, "extraction", n=33)
        info = p3.build_task_splits("extraction", str(tmp_path))
        d = Path(info["dir"])
        total = sum(1 for n in ("spider_train.jsonl", "spider_val.jsonl")
                    for line in (d / n).read_text().splitlines() if line.strip())
        assert total == 33


class TestPlan:
    def test_sixteen_seed42_jobs(self, monkeypatch):
        monkeypatch.setattr(p3, "training_active", lambda: False)
        p = p3.plan()
        assert p["n_jobs_seed42"] == len(p3.TASKS) * len(p3.MODELS) * len(p3.GRID)

    def test_reports_blocked_when_training_active(self, monkeypatch):
        monkeypatch.setattr(p3, "training_active", lambda: True)
        assert p3.plan()["blocked_by_training"] is True

    def test_job_dir_is_unique_per_configuration(self):
        seen = set()
        for task in p3.TASKS:
            for model in p3.MODELS:
                for rank, mods in p3.GRID:
                    d = p3.job_dir(task, model, rank, mods, 42)
                    assert d not in seen
                    seen.add(d)
        assert len(seen) == 16


class TestGuards:
    def test_refuses_during_training(self, monkeypatch, capsys):
        monkeypatch.setattr(p3, "plan", lambda: {"blocked_by_training": True})
        monkeypatch.setattr(p3.sys, "argv", ["p3", "--stage", "train"])
        assert p3.main() == 2
        assert "refused" in capsys.readouterr().out.lower()

    def test_plan_stage_is_read_only(self, monkeypatch):
        monkeypatch.setattr(p3, "plan", lambda: {"blocked_by_training": False})
        monkeypatch.setattr(p3.sys, "argv", ["p3", "--stage", "plan"])
        assert p3.main() == 0

    def test_task_response_template_differs_from_spider(self):
        import config as cfg
        for task, c in p3.TASKS.items():
            assert c["response_template"] != cfg.RESPONSE_TEMPLATE, task


class TestAuditGuard:
    VALID = {
        "classification": {
            "n_labels": 77, "sampling_seed": 42,
            "train_sampling": "seeded random sample",
            "test_sampling": "full test split",
            "n_train_labels_seen": 77, "n_test_labels_seen": 77,
        }
    }

    def test_valid_audit_passes(self):
        assert p3._valid_phase3_audit(self.VALID) is True

    def test_biased_slice_audit_rejected(self):
        assert p3._valid_phase3_audit(
            {"classification": {"train": 5000, "test": 1000, "n_labels": 77}}
        ) is False
        partial = {"classification": dict(self.VALID["classification"],
                                          n_test_labels_seen=25)}
        assert p3._valid_phase3_audit(partial) is False


class TestDataStageFailsLoudly:
    """E46: a failed data build must stop Phase-3, not yield 'complete'."""

    def test_failed_builder_aborts(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(p3, "DATA", str(tmp_path))
        monkeypatch.setattr(p3, "FAILED", [])
        monkeypatch.setattr(p3, "run", lambda cmd, timeout=None: 1)
        assert p3.stage_data() is False
        assert p3.FAILED

    def test_missing_task_files_aborts_after_builder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p3, "DATA", str(tmp_path))
        monkeypatch.setattr(p3, "FAILED", [])
        # builder "succeeds" but writes only the audit file
        def fake_run(cmd, timeout=None):
            (tmp_path / "tasks_audit.json").write_text("{}")
            return 0
        monkeypatch.setattr(p3, "run", fake_run)
        assert p3.stage_data() is False
        assert any("missing task data" in f for f in p3.FAILED)


class TestEvalCheckpointSelection:
    """E47: score a complete adapter; prefer the best val-EX epoch."""

    def test_best_epoch_from_history(self, tmp_path):
        for e in (1, 2, 3):
            d = tmp_path / f"checkpoint_epoch{e}"
            d.mkdir()
            (d / "adapter_model.safetensors").write_bytes(b"w")
            (d / "adapter_config.json").write_text("{}")
        (tmp_path / "eval_history.json").write_text(json.dumps(
            [{"epoch": 1, "val_ex": 10.0}, {"epoch": 2, "val_ex": 25.0},
             {"epoch": 3, "val_ex": 20.0}]))
        assert p3.best_checkpoint(str(tmp_path)).endswith("checkpoint_epoch2")

    def test_skips_empty_adapter_and_falls_back(self, tmp_path):
        e3 = tmp_path / "checkpoint_epoch3"
        e3.mkdir()
        (e3 / "adapter_model.safetensors").write_bytes(b"")
        (e3 / "adapter_config.json").write_text("{}")
        fin = tmp_path / "final"
        fin.mkdir()
        (fin / "adapter_model.safetensors").write_bytes(b"w")
        (fin / "adapter_config.json").write_text("{}")
        (tmp_path / "eval_history.json").write_text(json.dumps(
            [{"epoch": 3, "val_ex": 30.0}]))
        assert p3.best_checkpoint(str(tmp_path)).endswith("final")

    def test_none_when_nothing_complete(self, tmp_path):
        assert p3.best_checkpoint(str(tmp_path)) is None


class TestGenerationHarness:
    """E47's scoring path has never run; the slicing is where it would go wrong."""

    def test_generate_returns_only_new_tokens(self):
        torch = pytest.importorskip("torch")
        seen = {}

        class Tok:
            pad_token_id = 0
            eos_token_id = 1

            def __call__(self, prompt, return_tensors=None, truncation=None,
                         max_length=None):
                return {"input_ids": torch.tensor([[5, 6, 7]])}

            def decode(self, ids, skip_special_tokens=True):
                seen["ids"] = ids.tolist()
                return '{"entities": []}'

        class Model:
            device = "cpu"

            def generate(self, **kw):
                seen["kw"] = kw
                return torch.tensor([[5, 6, 7, 8, 9]])

        out = p3._generate(Model(), Tok(), "bitnet", "prompt")
        assert out == '{"entities": []}'
        assert seen["ids"] == [8, 9], seen["ids"]
        assert seen["kw"]["do_sample"] is False

    def test_generate_passes_pad_token_for_decoder_only_models(self):
        torch = pytest.importorskip("torch")

        class Tok:
            pad_token_id = 0
            eos_token_id = 1

            def __call__(self, *a, **k):
                return {"input_ids": torch.tensor([[5]])}

            def decode(self, *a, **k):
                return "x"

        class Model:
            device = "cpu"

            def generate(self, **kw):
                assert kw["pad_token_id"] == 0
                return torch.tensor([[5, 9]])

        assert p3._generate(Model(), Tok(), "bitnet", "p") == "x"

    def test_generate_uses_task_budget_and_stop_criteria(self, monkeypatch):
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(p3, "_make_stop_criteria", lambda *a: "STOP")
        seen = {}

        class Tok:
            pad_token_id = 0
            eos_token_id = 1

            def __call__(self, *a, **k):
                return {"input_ids": torch.tensor([[5]])}

            def decode(self, *a, **k):
                return "x"

        class Model:
            device = "cpu"

            def generate(self, **kw):
                seen.update(kw)
                return torch.tensor([[5, 9]])

        p3._generate(Model(), Tok(), "bitnet", "p", task="extraction")
        assert seen["max_new_tokens"] == 320
        assert seen["stopping_criteria"] == "STOP"


class TestTaskScoringAndZeroShot:
    def test_extraction_stop_criteria_waits_for_complete_json(self):
        """E117: nested entity JSON must not stop at the first inner '}'."""
        partial = '{"entities": [{"text": "Mary", "type": "PER"}'
        complete = '{"entities": [{"text": "Mary", "type": "PER"}]}'
        assert p3._json_object_complete(complete)
        assert p3._json_object_complete(complete + "\n###")
        assert not p3._json_object_complete(partial)
        assert not p3._json_object_complete('{"entities": [')
        assert not p3._json_object_complete("")
        # braces inside JSON strings must not count
        assert not p3._json_object_complete(
            '{"entities": [{"text": "}{", "type": "PER"}')
        assert p3._json_object_complete(
            '{"entities": [{"text": "}{", "type": "PER"}]}')
        tok = type("Tok", (), {
            "decode": lambda self, *a, **k: partial})()
        crit = p3._make_stop_criteria(tok, 0, "extraction")
        assert crit is not None
        assert crit[0]([[1]], None) is False
        tok.decode = lambda *a, **k: complete
        crit = p3._make_stop_criteria(tok, 0, "extraction")
        assert crit is not None
        assert crit[0]([[1]], None) is True

    def test_score_examples_extraction_archives_records(self, monkeypatch):
        answers = iter([
            '{"entities": [{"type": "PER", "text": "Alice"}]}',
            '{"entities": []}',
        ])
        monkeypatch.setattr(p3, "_generate", lambda *a, **k: next(answers))
        examples = [
            {"prompt": "p0", "input_text": "Alice ran",
             "gold": json.dumps({"entities": [
                 {"type": "PER", "text": "Alice"}]})},
            {"prompt": "p1", "input_text": "nothing",
             "gold": json.dumps({"entities": []})},
        ]
        metric, records = p3._score_examples(
            "extraction", object(), object(), "bitnet", examples)
        assert metric["entity_f1"] == 1.0 and metric["tp"] == 1
        assert len(records) == 2 and all(r["parse_ok"] for r in records)
        assert records[0]["pred"] == [{"type": "PER", "text": "Alice"}]

    def test_score_examples_classification(self, monkeypatch):
        monkeypatch.setattr(p3, "_generate",
                            lambda *a, **k: "card_arrival\n")
        examples = [{"prompt": "p", "input_text": "q",
                     "gold": "card_arrival"}]
        metric, records = p3._score_examples(
            "classification", object(), object(), "qwen_4bit", examples)
        assert metric["accuracy"] == 1.0
        assert records[0]["pred"] == "card_arrival"

    def test_classification_labels_from_prompt_schema(self):
        examples = [{"prompt": "### Task: x\n\n### Schema:\nOne of: "
                             "card_arrival, lost_card, top_up\n\n### Input:\nq",
                     "gold": "card_arrival"}]
        labels = p3._classification_labels(examples)
        assert labels == ["card_arrival", "lost_card", "top_up"]

    def test_zero_shot_writes_four_summaries_and_records(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(p3, "RES", str(tmp_path))
        monkeypatch.setattr(p3, "FAILED", [])
        monkeypatch.setattr(p3, "_task_examples", lambda t, s, n: [
            {"prompt": "p", "input_text": "q",
             "gold": "{\"entities\": []}" if t == "extraction"
             else "card_arrival"}])
        monkeypatch.setattr(p3, "_load_eval_model",
                            lambda c, m, zero_shot=False: (object(), object()))
        monkeypatch.setattr(p3, "_score_examples", lambda t, m, tok, mt, ex: (
            {"entity_f1": 0.5} if t == "extraction" else {"accuracy": 0.25},
            [{"idx": 0, "generated": "g"}]))
        p3.stage_zero_shot(max_examples=1)
        assert not p3.FAILED
        rows = json.loads((tmp_path / "phase3_zero_shot.json").read_text())
        assert len(rows) == 4
        assert {r["task"] for r in rows} == {"extraction", "classification"}
        assert {r["model"] for r in rows} == {"bitnet", "qwen_4bit"}
        assert all(r["zero_shot"] is True for r in rows)
        for name in ("extraction_bitnet", "extraction_qwen_4bit",
                     "classification_bitnet", "classification_qwen_4bit"):
            assert (tmp_path / f"phase3_zero_shot_{name}.json").is_file()
            assert (tmp_path / f"phase3_zero_shot_{name}_results.json").is_file()


class TestPhase3EvalAndWinners:
    def test_parse_run_label(self):
        assert p3.parse_run_label("extraction_bitnet_r4_attn_seed42") == {
            "task": "extraction", "model": "bitnet", "rank": 4,
            "mods": "attn", "seed": 42}
        assert p3.parse_run_label("not_a_label") is None

    def test_parse_run_label_handles_underscore_model(self):
        assert p3.parse_run_label("extraction_qwen_4bit_r16_all_seed123") == {
            "task": "extraction", "model": "qwen_4bit", "rank": 16,
            "mods": "all", "seed": 123}

    def test_run_matches_winner_parses_qwen_model(self):
        winners = {"extraction/qwen_4bit": {"rank": 16, "mods": "all"}}
        assert p3._run_matches_winner(
            "extraction_qwen_4bit_r16_all_seed42", "extraction", "qwen_4bit",
            winners)
        assert not p3._run_matches_winner(
            "extraction_qwen_4bit_r4_attn_seed42", "extraction", "qwen_4bit",
            winners)

    def test_winner_configs_picks_best_per_task_and_model(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p3, "RES", str(tmp_path))
        (tmp_path / "phase3_val_metrics.json").write_text(json.dumps([
            {"task": "extraction", "model": "bitnet", "seed": 42, "rank": 4,
             "mods": "attn", "run": "a", "entity_f1": 0.5},
            {"task": "extraction", "model": "bitnet", "seed": 42, "rank": 16,
             "mods": "all", "run": "b", "entity_f1": 0.7},
            {"task": "classification", "model": "qwen", "seed": 42, "rank": 4,
             "mods": "attn", "run": "c", "accuracy": 0.9},
            {"task": "extraction", "model": "bitnet", "seed": 123, "rank": 4,
             "mods": "attn", "run": "d", "entity_f1": 0.99},
        ]))
        w = p3.winner_configs()
        assert w["extraction/bitnet"]["rank"] == 16
        assert w["extraction/bitnet"]["mods"] == "all"
        assert w["classification/qwen"]["run"] == "c"
        assert "extraction/qwen" not in w

    def test_winner_configs_empty_without_metrics(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p3, "RES", str(tmp_path))
        assert p3.winner_configs() == {}


class TestSplitDiscipline:
    def test_select_examples_is_deterministic_and_bounded(self):
        rows = [{"i": i} for i in range(100)]
        a = p3._select_examples(rows, 20, seed=42)
        b = p3._select_examples(rows, 20, seed=42)
        assert [r["i"] for r in a] == [r["i"] for r in b]
        assert len(a) == 20
        assert p3._select_examples(rows, 0) is rows

    def test_run_matches_winner_only_for_selected_config(self):
        winners = {"extraction/bitnet": {"rank": 16, "mods": "all"}}
        assert p3._run_matches_winner(
            "extraction_bitnet_r16_all_seed42", "extraction", "bitnet", winners)
        assert not p3._run_matches_winner(
            "extraction_bitnet_r4_attn_seed42", "extraction", "bitnet", winners)
        assert not p3._run_matches_winner(
            "extraction_qwen_4bit_r16_all_seed42", "extraction", "qwen_4bit",
            winners)

    def test_winner_configs_ignores_test_metrics(self, tmp_path, monkeypatch):
        monkeypatch.setattr(p3, "RES", str(tmp_path))
        (tmp_path / "phase3_metrics.json").write_text(json.dumps([
            {"task": "extraction", "model": "bitnet", "seed": 42, "rank": 4,
             "mods": "attn", "run": "a", "entity_f1": 0.9}]))
        assert p3.winner_configs() == {}
