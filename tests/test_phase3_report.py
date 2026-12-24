"""Tests for tools/phase3_report.py (synthetic artifacts, no GPU)."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "p3report", REPO / "tools" / "phase3_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rpt = load()


VAL = [
    {"task": "extraction", "model": "bitnet", "seed": 42, "rank": 4,
     "mods": "attn", "run": "a", "entity_f1": 0.40},
    {"task": "extraction", "model": "bitnet", "seed": 42, "rank": 16,
     "mods": "all", "run": "b", "entity_f1": 0.55},
    {"task": "extraction", "model": "qwen_4bit", "seed": 42, "rank": 4,
     "mods": "attn", "run": "c", "entity_f1": 0.70},
    {"task": "classification", "model": "qwen_4bit", "seed": 42, "rank": 4,
     "mods": "attn", "run": "d", "accuracy": 0.90},
    {"task": "extraction", "model": "bitnet", "seed": 123, "rank": 4,
     "mods": "attn", "run": "e", "entity_f1": 0.99},
]

TEST = []
for seed, f1 in ((42, 0.50), (123, 0.54), (456, 0.52)):
    TEST.append({"task": "extraction", "model": "bitnet", "seed": seed,
                 "rank": 16, "mods": "all", "n_examples": 200,
                 "entity_f1": f1,
                 "run": f"extraction_bitnet_r16_all_seed{seed}"})
for seed, acc in ((42, 0.80), (123, 0.84), (456, 0.82)):
    TEST.append({"task": "classification", "model": "qwen_4bit",
                 "seed": seed, "rank": 4, "mods": "attn",
                 "n_examples": 200, "accuracy": acc,
                 "run": f"classification_qwen_4bit_r4_attn_seed{seed}"})
ZERO = [
    {"task": "extraction", "model": "bitnet", "seed": None,
     "entity_f1": 0.30},
    {"task": "classification", "model": "qwen_4bit", "seed": None,
     "accuracy": 0.60},
]


def test_table_multitask_selects_val_winner_and_delta():
    md = rpt.table_multitask(VAL, TEST, ZERO)
    assert "r16/all" in md
    assert "52.0%" in md and "50.0%" in md and "54.0%" in md
    assert "30.0%" in md and "+22.0 pp" in md
    assert "r4/attn" in md and "82.0%" in md and "60.0%" in md
    assert "+22.0 pp" in md
    assert "PENDING" in md  # classification/bitnet has no rows


def test_table_multitask_pending_without_artifacts():
    md = rpt.table_multitask([], [], [])
    assert md.count(rpt.PENDING) >= 8


def test_parse_run_label_handles_qwen_underscore():
    assert rpt.parse_run_label("extraction_qwen_4bit_r4_attn_seed123") == {
        "task": "extraction", "model": "qwen_4bit", "rank": 4,
        "mods": "attn", "seed": 123}


def test_classify_extraction_failure_categories():
    gold = [{"type": "PER", "text": "Alice Smith"}]
    assert rpt.classify_extraction_failure({"gold": gold, "pred": None}) == \
        "json_parse_failure"
    assert rpt.classify_extraction_failure(
        {"gold": gold, "pred": gold}) == "exact"
    assert rpt.classify_extraction_failure(
        {"gold": gold, "pred": [{"type": "ORG", "text": "Alice Smith"}]}) == \
        "type_error"
    assert rpt.classify_extraction_failure(
        {"gold": gold, "pred": [{"type": "PER", "text": "Alice"}]}) == \
        "span_boundary_error"
    assert rpt.classify_extraction_failure(
        {"gold": gold, "pred": [{"type": "LOC", "text": "Paris"}]}) == \
        "other_error"


def test_build_writes_tables_and_failures(tmp_path):
    p3 = tmp_path / "phase3"
    p3.mkdir()
    (p3 / "phase3_val_metrics.json").write_text(json.dumps(VAL))
    (p3 / "phase3_metrics.json").write_text(json.dumps(TEST))
    (p3 / "phase3_zero_shot.json").write_text(json.dumps(ZERO))
    recs = [
        {"idx": 0, "gold": [{"type": "PER", "text": "Alice"}],
         "pred": [{"type": "PER", "text": "Alice"}], "parse_ok": True},
        {"idx": 1, "gold": [{"type": "PER", "text": "Bob"}],
         "pred": None, "parse_ok": False},
    ]
    for seed in (42, 123, 456):
        (p3 / f"extraction_bitnet_r16_all_seed{seed}_task_eval_results.json"
         ).write_text(json.dumps(recs))
    tables = rpt.build(str(tmp_path))
    assert "Table 10" in tables["table10_multitask.md"]
    f = tables["table11_extraction_failures.md"]
    assert "Table 11" in f and "| bitnet | 3 | 6 | 3 | 3 |" in f
    # Missing extraction qwen results renders PENDING, not a crash.
    assert "qwen_4bit | PENDING" in f
