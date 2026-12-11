"""Tests for build_results.summarize_v2 - the v2 aggregation deliverable.

This is the function that turns scattered eval_summary_*.json files into the
paper's aggregate table, so its behaviour must be pinned: field mapping,
the run_config.json join (E17 fixed a dead `.get(k, default)`), markdown
escaping (E17), and resilience to partially-written runs.
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def load_build_results():
    spec = importlib.util.spec_from_file_location(
        "build_results", REPO / "src" / "build_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # matplotlib is imported lazily now
    return mod


br = load_build_results()


def _summary(**kw):
    base = {"model_type": "bitnet", "eval_split": "dev", "total_examples": 1034,
            "execution_accuracy": 40.0, "exact_match": 15.0,
            "engine": "compile", "zero_shot": False,
            "seed": None, "run_label": ""}
    base.update(kw)
    return base


def test_aggregates_rows_and_writes_outputs(tmp_path):
    run = tmp_path / "bitnet_best"
    run.mkdir()
    (run / "eval_summary_dev.json").write_text(json.dumps(
        _summary(run_label="bitnet_best", seed=42)))
    (run / "run_config.json").write_text(json.dumps({"seed": 42}))

    rows = br.summarize_v2(str(tmp_path))
    assert len(rows) == 1
    r = rows[0]
    assert r["run_label"] == "bitnet_best"
    assert r["seed"] == 42
    assert r["n"] == 1034
    assert r["EX"] == 40.0
    assert (tmp_path / "aggregate.json").exists()
    assert (tmp_path / "aggregate.md").exists()


def test_run_config_join_rescues_blank_seed_and_label(tmp_path):
    """E17 B#11: evaluate_spider always writes the keys (None/""), so the join
    must use `or`, not `.get(k, default)`."""
    run = tmp_path / "qwen_4bit_seed123"
    run.mkdir()
    (run / "eval_summary_dev.json").write_text(json.dumps(
        _summary(model_type="qwen_4bit", run_label="", seed=None)))
    (run / "run_config.json").write_text(json.dumps({"seed": 123}))

    r = br.summarize_v2(str(tmp_path))[0]
    assert r["seed"] == 123
    # blank label falls back to the directory name
    assert r["run_label"] == "qwen_4bit_seed123"


def test_models_are_separated(tmp_path):
    for name, mt in (("a_bitnet", "bitnet"), ("b_qwen", "qwen_4bit")):
        d = tmp_path / name
        d.mkdir()
        (d / "eval_summary_dev.json").write_text(
            json.dumps(_summary(model_type=mt, run_label=name)))
    rows = br.summarize_v2(str(tmp_path))
    models = sorted(r["model_type"] for r in rows)
    assert models == ["bitnet", "qwen_4bit"]


def test_markdown_escapes_pipes_and_newlines(tmp_path):
    d = tmp_path / "evil"
    d.mkdir()
    (d / "eval_summary_dev.json").write_text(json.dumps(
        _summary(run_label="a|b\nc")))
    br.summarize_v2(str(tmp_path))
    md = (tmp_path / "aggregate.md").read_text()
    lines = md.strip().splitlines()
    # header + separator + exactly one data row (no broken table)
    assert len(lines) == 3, lines
    assert lines[1].startswith("|---")
    data_row = lines[2]
    assert "\\|" in data_row               # pipe escaped
    assert "\n" not in data_row            # newline neutralised
    assert " c " in data_row               # label text preserved as one cell


def test_empty_dir_is_safe(tmp_path):
    rows = br.summarize_v2(str(tmp_path))
    assert rows == []
    assert (tmp_path / "aggregate.json").exists()


def test_partial_run_without_summary_is_skipped(tmp_path):
    (tmp_path / "no_summary").mkdir()
    (tmp_path / "no_summary" / "eval_results_dev.json").write_text("[]")
    assert br.summarize_v2(str(tmp_path)) == []
