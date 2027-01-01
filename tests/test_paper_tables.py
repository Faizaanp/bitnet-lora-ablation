"""Tests for the paper-table generator (tools/make_paper_tables.py).

The generator is what converts artifacts into the paper's tables the moment
runs finish. It must be correct on *synthetic* artifacts now, and it must
never invent a number: missing artifacts render as PENDING.
"""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_tables():
    spec = importlib.util.spec_from_file_location(
        "paper_tables", REPO / "tools" / "make_paper_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = load_tables()

SELECTION = {"best": {"run": "bitnet_r4_attn_lr1e4", "rank": 4, "modules": "attn", "lr": "1e-4"}, "rows": [
    {"run": "bitnet_r4_all_lr1e4", "rank": 4, "modules": "all", "lr": "1e-4",
     "val_ex": 29.0, "val_em": 10.0, "best_epoch": 3, "n": 100,
     "ex_timeouts": 0, "db_missing": 0},
    {"run": "bitnet_r8_all_lr1e4", "rank": 8, "modules": "all", "lr": "1e-4",
     "val_ex": 23.0, "val_em": 12.0, "best_epoch": 2, "n": 100,
     "ex_timeouts": 1, "db_missing": 0},
    {"run": "bitnet_r4_attn_lr1e4", "rank": 4, "modules": "attn", "lr": "1e-4",
     "val_ex": 33.0, "val_em": 13.0, "best_epoch": 3, "n": 100,
     "ex_timeouts": 0, "db_missing": 0},
    {"run": "bitnet_r4_mlp_lr1e4", "rank": 4, "modules": "mlp", "lr": "1e-4",
     "val_ex": 26.0, "val_em": 12.0, "best_epoch": 1, "n": 100,
     "ex_timeouts": 0, "db_missing": 0},
    {"run": "bitnet_r4_attn_lr5e5", "rank": 4, "modules": "attn", "lr": "5e-5",
     "val_ex": 28.0, "val_em": 6.0, "best_epoch": 2, "n": 100,
     "ex_timeouts": 0, "db_missing": 0},
]}


class TestRankTable:
    def test_rows_sorted_by_rank_and_only_all_modules(self):
        md = pt.table_rank_sweep(SELECTION)
        lines = [l for l in md.splitlines() if l.startswith("| r=")]
        assert [l.split("|")[1].strip() for l in lines] == ["r=4", "r=8"]
        assert "29.0%" in md and "23.0%" in md

    def test_pending_when_no_rows(self):
        md = pt.table_rank_sweep({"rows": []})
        assert md.count("---") >= 1
        assert "r=4" not in md


class TestModuleAndLrTables:
    def test_module_table_orders_all_attn_mlp(self):
        md = pt.table_module_sweep(SELECTION)
        first_cells = [l.split("|")[1].strip() for l in md.splitlines()
                       if l.startswith("| ") and "modules" not in l and "---" not in l]
        assert first_cells == ["all", "attn", "mlp"]

    def test_module_table_restricted_to_selected_rank(self):
        """The rank sweep's r=8 'all' row must not leak into the module table."""
        md = pt.table_module_sweep(SELECTION)
        assert "r=8" not in md
        assert md.count("| all |") == 1

    def test_lr_table_sorted_numerically(self):
        md = pt.table_lr_sweep(SELECTION)
        lr_cells = [l.split("|")[1].strip() for l in md.splitlines()
                    if l.startswith("| ") and "learning rate" not in l
                    and "---" not in l]
        assert lr_cells == ["5e-5", "1e-4"]

    def test_best_epoch_is_reported(self):
        assert "| 3 |" in pt.table_module_sweep(SELECTION)


class TestFinalistTable:
    def test_pending_without_aggregate(self):
        md = pt.table_finalists(None)
        assert md.count(pt.PENDING) >= 6

    def test_mean_and_std_rendered(self):
        agg = {"bitnet": {"execution_accuracy": {"mean": 33.0, "std": 2.0, "n": 3},
                          "exact_match": {"mean": 13.0, "std": 1.5, "n": 3}},
               "qwen_4bit": {"execution_accuracy": {"mean": 57.0, "std": 0.7, "n": 3},
                             "exact_match": {"mean": 30.0, "std": 1.0, "n": 3}}}
        md = pt.table_finalists(agg)
        assert "33.0 ± 2.0 %" in md and "57.0 ± 0.7 %" in md
        assert "| 3 |" in md


class TestSignificanceTable:
    def test_delta_in_percentage_points(self):
        pair = {"bootstrap": {"delta": -0.24, "p_value": 0.0002},
                "randomization": {"p_value": 0.0008}}
        md = pt.table_significance(pair)
        assert "-24.00 pp" in md and "95% CI" in md
        assert "0.0002" in md

    def test_pending_without_pair(self):
        assert pt.PENDING in pt.table_significance(None)

    def test_zero_p_value_renders_less_than_1e4(self):
        pair = {"bootstrap": {"delta": 0.0, "p_value": 0.0},
                "randomization": {"p_value": 0.0}}
        md = pt.table_significance(pair)
        assert "0.0000" not in md
        assert "<1e-4" in md

    def test_a3_same_runtime_base_control_row(self):
        ab = {"a3_lora_vs_base": {
            "bootstrap": {"delta": 0.35, "ci_low": 0.28, "ci_high": 0.42,
                          "p_value": 0.0},
            "randomization": {"p_value": 0.0}}}
        md = pt.table_significance(None, None, None, ab)
        assert "A3 LoRA vs TQ2_0 base (same runtime, 300 subset)" in md
        assert "+35.00 pp" in md and "[28.00 pp, 42.00 pp]" in md
        assert "<1e-4" in md
        assert "same-runtime paired comparison" in md

    def test_a3_same_runtime_caption_mentions_base_control(self):
        ab = {"a3_lora_vs_base": {
            "bootstrap": {"delta": 0.35, "ci_low": 0.28, "ci_high": 0.42,
                          "p_value": 0.0},
            "randomization": {"p_value": 0.0}}}
        a3 = {"a3_vs_hf_finalist": {
            "bootstrap": {"delta": 0.093, "ci_low": 0.046, "ci_high": 0.14,
                          "p_value": 0.0},
            "randomization": {"p_value": 0.0}}}
        md = pt.table_significance(None, None, a3, ab)
        assert "A3 TQ2_0 vs HF finalist" in md
        assert "isolating the adapter effect" in md
        assert "no base-only TQ2_0 control" not in md


class TestEngineTable:
    def test_renders_benchmark_schema(self):
        bench = {"hf_eager": {"summary": {
            "decode_tok_s": {"mean": 1.8}, "prefill_tok_s": {"mean": 237.6},
            "first_token_latency_ms": {"mean": 1134.8},
            "peak_memory_gb": {"mean": 4.95}, "num_examples": 200}}}
        md = pt.table_engine_matrix(bench)
        assert "hf_eager" in md and "1.8" in md and "4.95 GB" in md and "| 200 |" in md

    def test_pending_when_empty(self):
        assert pt.PENDING in pt.table_engine_matrix({})

    def test_energy_columns_render_and_null_stays_visible(self):
        """Contribution E: J/prompt must appear, and 'not sampled' is null."""
        bench = {
            "hf_eager_bitnet": {"summary": {
                "model_type": "bitnet", "decode_tok_s": {"mean": 1.8},
                "j_per_prompt": 12.345, "tokens_per_joule": 0.081,
                "num_examples": 200}},
            "llamacpp_bitnet": {"summary": {
                "model_type": "bitnet", "decode_tok_s": {"mean": 3.1},
                "j_per_prompt": None, "num_examples": 200}},
        }
        md = pt.table_engine_matrix(bench)
        assert "J/prompt" in md and "12.35 J" in md and "0.081" in md
        assert "hf_eager_bitnet" in md and "| bitnet |" in md


class TestAdapterGapTable:
    def test_all_four_paths_listed_when_pending(self):
        md = pt.table_adapter_gap(None)
        for p in ("A1", "A2", "A3", "A4"):
            assert p in md

    def test_measured_rows(self):
        gap = [{"path": "A1 naive ternary merge", "format": "ternary",
                "ex": 8.0, "decode_tok_s": 12.0, "peak_mem_gb": 1.2}]
        md = pt.table_adapter_gap(gap)
        assert "8.0%" in md and "12.0" in md

    def test_single_adapter_payload_renders_survival(self):
        """The payload phase2 actually writes is one dict, not a list."""
        gap = {
            "adapter_dir": "/content/runs/bitnet_r4_all_lr1e4/checkpoint-2100",
            "scaling": 2.0, "gamma": 1.38987, "rounding_fraction": 1.0,
            "mean_delta_norm": 10.26,
            "adapter_survival": {
                "n_layers": 12, "layers_collapsing": 12,
                "min_margin": 0.0107, "max_margin": 0.063,
                "per_layer": {
                    "base_model.model.model.layers.0.mlp.down_proj":
                        {"gamma": 2.1631, "max_abs_delta": 0.02229,
                         "margin": 0.0206},
                    "base_model.model.model.layers.1.mlp.gate_proj":
                        {"gamma": 1.5512, "max_abs_delta": 0.02239,
                         "margin": 0.0289},
                }},
        }
        md = pt.table_adapter_gap(gap)
        assert "12/12" in md
        assert "1.38987" in md
        assert "0.0107" in md
        assert "down_proj@model" in md or "down_proj" in md


class TestBuildAll:
    def test_all_tables_pending_on_empty_results_dir(self, tmp_path):
        tables = pt.build_all(str(tmp_path))
        assert set(tables) == {
            "table1_rank.md", "table2_modules.md", "table3_lr.md",
            "table4_finalists.md", "table5_significance.md",
            "table6_engines.md", "table7_adapter_gap.md",
            "table8_zero_shot.md", "table9_escape_paths.md",
            "PROVENANCE.md"}
        for name, content in tables.items():
            if name != "PROVENANCE.md":
                assert content.strip(), name
        # provenance must state units, hardware and the heuristic-difficulty caveat
        prov = tables["PROVENANCE.md"]
        assert "L4" in prov and "heuristic" in prov and "n=1034" in prov

    def test_reads_real_artifacts(self, tmp_path):
        (tmp_path / "selection.json").write_text(json.dumps(SELECTION))
        (tmp_path / "b2").mkdir()
        (tmp_path / "b2" / "seed_aggregate.json").write_text(json.dumps(
            {"bitnet": {"execution_accuracy": {"mean": 33.0, "std": 2.0, "n": 3}}}))
        tables = pt.build_all(str(tmp_path))
        assert "29.0%" in tables["table1_rank.md"]
        assert "33.0 ± 2.0 %" in tables["table4_finalists.md"]

    def test_corrupt_artifact_does_not_crash(self, tmp_path):
        (tmp_path / "selection.json").write_text("{not json")
        tables = pt.build_all(str(tmp_path))
        assert pt.PENDING in tables["table1_rank.md"]


# ---------------------------------------------------------------------------
# The module/LR ablations are anchored at r=4 by design, not by the winner
# ---------------------------------------------------------------------------

def test_module_table_survives_a_different_winner():
    """If r16 wins, Table 2 must still show the r4 module rows."""
    sel = {"best": {"run": "bitnet_r16_all_lr1e4", "rank": 16,
                    "modules": "all", "lr": "1e-4"},
           "rows": [
               {"run": "bitnet_r4_all_lr1e4", "rank": 4, "modules": "all",
                "lr": "1e-4", "val_ex": 40.0, "best_epoch": 2, "n": 100},
               {"run": "bitnet_r4_attn_lr1e4", "rank": 4, "modules": "attn",
                "lr": "1e-4", "val_ex": 36.0, "best_epoch": 2, "n": 100},
               {"run": "bitnet_r4_mlp_lr1e4", "rank": 4, "modules": "mlp",
                "lr": "1e-4", "val_ex": 30.0, "best_epoch": 2, "n": 100},
               {"run": "bitnet_r16_all_lr1e4", "rank": 16, "modules": "all",
                "lr": "1e-4", "val_ex": 50.0, "best_epoch": 3, "n": 100},
           ]}
    md = pt.table_module_sweep(sel)
    assert "40.0" in md and "36.0" in md and "30.0" in md
    assert "50.0" not in md, "the rank sweep's winner row must not leak in"
    assert md.count("| r=4 |") == 3


def test_lr_table_is_anchored_at_r4_attn():
    sel = {"rows": [
        {"run": "a", "rank": 4, "modules": "attn", "lr": "1e-4", "val_ex": 36.0},
        {"run": "b", "rank": 4, "modules": "attn", "lr": "2e-4", "val_ex": 38.0},
        {"run": "c", "rank": 16, "modules": "attn", "lr": "1e-4", "val_ex": 47.0},
    ]}
    md = pt.table_lr_sweep(sel)
    assert "36.0" in md and "38.0" in md
    assert "47.0" not in md, "another rank's attn row would confound the LR sweep"


def test_lost_epoch_renders_as_visible_gap():
    """E70: a None val_ex must not crash the generator or disappear."""
    curves = {"runs": {
        "bitnet_r32_all_lr1e4": {
            "rank": 32, "modules": "all", "status": "COMPLETE",
            "val_ex": [41.0, None, 52.0], "best_epoch": 3,
            "best_val_ex": 52.0, "wall_time_hours": 3.02}}}
    md = pt.table_rank_from_curves(curves)
    assert "41.0" in md and "52.0" in md
    assert "41.0, —, 52.0" in md, md


def test_rank_row_on_wrong_checkpoint_is_footnoted():
    """E72: a re-evaluation from a surviving checkpoint must not look like the
    B1 per-epoch measurement it replaces."""
    sel = {"rows": [
        {"run": "bitnet_r4_all_lr1e4", "rank": 4, "modules": "all",
         "lr": "1e-4", "val_ex": 37.0, "val_em": 20.0, "best_epoch": 2,
         "n": 100, "checkpoint": "checkpoint-2100",
         "matches_best_epoch": False},
        {"run": "bitnet_r32_all_lr1e4", "rank": 32, "modules": "all",
         "lr": "1e-4", "val_ex": 52.0, "val_em": 40.0, "best_epoch": 3,
         "n": 100, "checkpoint": "checkpoint_epoch3",
         "matches_best_epoch": True},
    ]}
    md = pt.table_rank_sweep(sel)
    assert "r=4 †" in md and "r=32 †" not in md
    assert "checkpoint-2100" in md
    assert "B1 per-epoch curve is the selection evidence" in md


def test_module_table_falls_back_to_curves():
    curves = {"runs": {
        "bitnet_r4_all_lr1e4": {"rank": 4, "modules": "all", "lr": "1e-4",
            "val_ex": [32.0, 40.0, 37.0], "best_epoch": 2,
            "best_val_ex": 40.0, "wall_time_hours": 4.99, "status": "COMPLETE"},
        "bitnet_r4_attn_lr1e4": {"rank": 4, "modules": "attn", "lr": "1e-4",
            "val_ex": [23.0, 26.0, 24.0], "best_epoch": 2,
            "best_val_ex": 26.0, "wall_time_hours": 4.46, "status": "COMPLETE"},
        "bitnet_r16_all_lr1e4": {"rank": 16, "modules": "all", "lr": "1e-4",
            "val_ex": [38.0], "best_epoch": 1, "best_val_ex": 38.0,
            "wall_time_hours": 4.6, "status": "COMPLETE"},
    }}
    md = pt.table_module_from_curves(curves)
    assert "40.0%" in md and "26.0%" in md
    assert "r=16" not in md and "38.0" not in md
    assert md.index("| all |") < md.index("| attn |")


def test_lr_table_falls_back_to_curves():
    curves = {"runs": {
        "bitnet_r4_attn_lr1e4": {"rank": 4, "modules": "attn", "lr": "1e-4",
            "val_ex": [23.0, 26.0], "best_epoch": 2, "best_val_ex": 26.0,
            "status": "COMPLETE"},
        "bitnet_r8_all_lr1e4": {"rank": 8, "modules": "all", "lr": "1e-4",
            "val_ex": [36.0], "best_epoch": 1, "best_val_ex": 36.0,
            "status": "COMPLETE"},
    }}
    md = pt.table_lr_from_curves(curves)
    assert "26.0%" in md and "| 1e-4 |" in md
    assert "36.0" not in md


def test_build_all_uses_curve_fallback_when_no_selection(tmp_path):
    (tmp_path / "b1_running_curves.json").write_text(json.dumps({"runs": {
        "bitnet_r4_all_lr1e4": {"rank": 4, "modules": "all", "lr": "1e-4",
            "val_ex": [32.0, 40.0], "best_epoch": 2, "best_val_ex": 40.0,
            "wall_time_hours": 4.99, "status": "COMPLETE"}}}))
    tables = pt.build_all(str(tmp_path))
    assert "40.0%" in tables["table2_modules.md"]
    assert "Partial" in tables["table2_modules.md"]


def test_module_table_footnotes_mismatched_checkpoint():
    sel = {"rows": [
        {"run": "bitnet_r4_all_lr1e4", "rank": 4, "modules": "all",
         "lr": "1e-4", "val_ex": 37.0, "best_epoch": 2, "n": 100,
         "checkpoint": "checkpoint-2100", "matches_best_epoch": False},
        {"run": "bitnet_r4_attn_lr1e4", "rank": 4, "modules": "attn",
         "lr": "1e-4", "val_ex": 26.0, "best_epoch": 2, "n": 100,
         "checkpoint": "checkpoint_epoch2", "matches_best_epoch": True},
    ]}
    md = pt.table_module_sweep(sel)
    assert "all †" in md and "attn †" not in md
    assert "checkpoint-2100" in md


def test_estimated_hours_are_starred():
    """E80: an estimated wall-clock must not look measured."""
    curves = {"runs": {"bitnet_r32_all_lr1e4": {
        "rank": 32, "modules": "all", "lr": "1e-4", "status": "COMPLETE",
        "val_ex": [41.0, None, 52.0], "best_epoch": 3, "best_val_ex": 52.0,
        "wall_time_hours": 3.02,
        "wall_time_hours_source": "estimated: resumed + pre-stop"}}}
    md = pt.table_rank_from_curves(curves)
    assert "3.02*" in md
    assert "wall-clock estimated" in md


def test_gap_prefers_per_adapter_file_for_the_selected_run(tmp_path):
    """E81: Phase-2 writes adapter_gap_<label>.json for a new adapter."""
    sel = {"best": {"run": "qwen_4bit_seed42", "rank": 4, "modules": "all", "lr": "1e-4"},
           "rows": []}
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    (tmp_path / "adapter_gap.json").write_text(json.dumps(
        {"adapter_dir": "/old/adapter", "gamma": 2.0, "adapter_survival": {}}))
    (tmp_path / "adapter_gap_qwen_4bit_seed42.json").write_text(json.dumps(
        {"adapter_dir": "/new/adapter", "gamma": 2.0, "adapter_survival": {}}))
    tables = pt.build_all(str(tmp_path))
    assert "/new/adapter" in tables["table7_adapter_gap.md"]


def test_zero_shot_table_renders_summaries(tmp_path):
    d = tmp_path / "b2" / "zero_shot_bitnet"
    d.mkdir(parents=True)
    (d / "eval_summary_dev.json").write_text(json.dumps(
        {"execution_accuracy": 12.5, "exact_match": 3.0, "total_examples": 1034}))
    md = pt.table_zero_shot(str(tmp_path))
    assert "12.5%" in md and "3.0%" in md and "| 1034 |" in md
    assert md.count(pt.PENDING) >= 3          # qwen row still missing


def test_zero_shot_table_renders_fence_aware_rescore(tmp_path):
    d = tmp_path / "b2" / "zero_shot_bitnet"
    d.mkdir(parents=True)
    (d / "eval_summary_dev.json").write_text(json.dumps(
        {"execution_accuracy": 20.6, "exact_match": 3.87,
         "total_examples": 1034}))
    q = tmp_path / "b2" / "zero_shot_qwen_4bit"
    q.mkdir(parents=True)
    (q / "eval_summary_dev.json").write_text(json.dumps(
        {"execution_accuracy": 51.74, "exact_match": 10.15,
         "total_examples": 1034}))
    (tmp_path / "b2" / "zero_shot_bitnet_robust_rescore.json").write_text(
        json.dumps({
            "strict_execution_accuracy": 20.6,
            "strict_exact_match": 3.87,
            "robust_execution_accuracy": 23.89,
            "robust_exact_match": 4.06,
            "changed_predictions": 214,
            "subset300": {"n": 300, "strict_ex": 56, "robust_ex": 72,
                          "strict_em": 14, "robust_em": 15},
        }))
    md = pt.table_zero_shot(str(tmp_path))
    assert "full-dev EX (fence-aware)" in md
    assert "23.9%" in md and "4.1%" in md and "20.6%" in md
    assert "56/300" in md and "72/300" in md
    assert "Qwen base has 0 fences" in md
    assert pt.PENDING not in md


def test_zero_shot_table_pending_when_absent(tmp_path):
    md = pt.table_zero_shot(str(tmp_path))
    assert md.count(pt.PENDING) == 6


class TestEscapePathsTable:
    def test_pending_when_absent(self):
        md = pt.table_escape_paths(None)
        assert pt.PENDING in md and "TQ2_0 eligible" in md

    def test_renders_paths_and_unavailable_a3(self):
        escape = {
            "subset": {"n": 300, "seed": 42, "subset_sha256": "a" * 64},
            "finalist_reference": {"run": "bitnet_r32_all_lr1e4",
                                   "subset_ex": {"execution_accuracy": 50.0}},
            "paths": {
                "A1_naive_ternary_merge": {
                    "n_layers": 210, "layers_equal_base": 210,
                    "changed_entries": 0, "exact_collapse": True,
                    "subset_ex": {"execution_accuracy": 20.0}},
                "A2_dequant_merge_bf16": {
                    "merged_bytes": 4_900_000_000,
                    "subset_summary": {"execution_accuracy": 49.5,
                                       "eval_time_sec": 1800,
                                       "total_examples": 300,
                                       "peak_gpu_mem_gb": 5.1}},
                "A3_runtime_lora_llamacpp": {
                    "available": False, "reason": "conversion failed"},
                "A4_adapter_quant_int8": {
                    "bits": 8, "relative_error": 0.001,
                    "quantized_bytes": 165_000_000,
                    "subset_summary": {"execution_accuracy": 49.0,
                                       "eval_time_sec": 1800,
                                       "total_examples": 300,
                                       "peak_gpu_mem_gb": 5.0}},
            },
        }
        md = pt.table_escape_paths(escape)
        assert "A1_naive_ternary_merge" in md
        assert "20.0%" in md and "-30.0 pp" in md
        assert "unavailable" in md and "conversion failed" in md
        assert "49.5%" in md and "4900.0 MB" in md
        assert "int8 adapter" in md and "49.0%" in md
        assert "HF fake-quant int8 adapter" in md and "no (HF only)" in md
        assert "300" in md and "Finalist subset EX: 50.0%" in md

    def test_renders_available_a3_cpu_memory_and_nonexact_a1(self):
        escape = {
            "subset": {"n": 300, "seed": 42, "subset_sha256": "b" * 64},
            "finalist_reference": {"subset_ex": {"execution_accuracy": 50.0}},
            "paths": {
                "A1_naive_ternary_merge": {
                    "exact_collapse": False, "changed_entries": 60858422,
                    "total_entries": 2084044800, "changed_fraction": 0.0292,
                    "n_layers": 210, "layers_equal_base": 0,
                    "subset_summary": {"execution_accuracy": 49.0,
                                       "eval_time_sec": 1800,
                                       "total_examples": 300,
                                       "peak_gpu_mem_gb": 5.0},
                    "merge": {"merged_bytes": 4_900_000_000},
                },
                "A3_runtime_lora_llamacpp": {
                    "available": True, "lora_bytes": 86_536_992,
                    "subset_ex": {"execution_accuracy": 47.0},
                    "subset_summary": {"execution_accuracy": 47.0},
                    "e2e_ms_per_example": 15000.0,
                },
            },
        }
        md = pt.table_escape_paths(escape)
        assert "n/a (CPU)" in md
        assert "A1 is not bit-exact" in md
        assert "n/r †" in md
        assert pt.PENDING not in md

    def test_renders_a3_base_only_control(self):
        escape = {
            "subset": {"n": 300, "seed": 42, "subset_sha256": "d" * 64},
            "finalist_reference": {"subset_ex": {"execution_accuracy": 35.67}},
            "paths": {
                "A3_runtime_lora_llamacpp": {
                    "available": True, "lora_bytes": 86_536_992,
                    "subset_ex": {"execution_accuracy": 45.0},
                    "subset_summary": {"execution_accuracy": 45.0},
                    "e2e_ms_per_example": 17186.5,
                },
                "A3_base_only_llamacpp": {
                    "subset_ex": {"execution_accuracy": 9.0},
                    "subset_summary": {"execution_accuracy": 9.0},
                    "e2e_ms_per_example": 16000.0,
                    "gguf_bytes": 1_200_000_000,
                },
            },
        }
        md = pt.table_escape_paths(escape)
        row = [l for l in md.splitlines()
               if l.startswith("| A3_base_only_llamacpp")][0]
        assert "TQ2_0 base (no adapter)" in row
        assert "yes (base only)" in row and "9.0%" in row
        assert "n/a (CPU)" in row
        assert "base-only control for A3" in row
        assert "same qvac TQ2_0 CPU runtime" in md
        assert "no base-only TQ2_0 control" not in md
        assert pt.PENDING not in md

    def test_renders_a1b_ternary_grid_variant(self):
        escape = {
            "subset": {"n": 300, "seed": 42, "subset_sha256": "c" * 64},
            "finalist_reference": {"subset_ex": {"execution_accuracy": 35.67}},
            "paths": {
                "A1_naive_ternary_merge": {
                    "exact_collapse": False, "changed_entries": 60858422,
                    "total_entries": 2084044800, "changed_fraction": 0.0292,
                    "n_layers": 210, "layers_equal_base": 0,
                    "subset_summary": {"execution_accuracy": 0.0,
                                       "eval_time_sec": 8143.6,
                                       "total_examples": 300,
                                       "peak_gpu_mem_gb": 5.0},
                    "merge": {"merged_bytes": 4_830_000_000},
                },
                "A1b_ternary_grid_merge": {
                    "exact_collapse": True, "changed_entries": 0,
                    "total_entries": 2084044800, "n_layers": 210,
                    "subset_ex": {"execution_accuracy": 18.67,
                                  "exact_match": 4.67},
                },
            },
        }
        md = pt.table_escape_paths(escape)
        assert "A1b_ternary_grid_merge" in md
        assert "18.7% †derived" in md
        assert "0 symbol flips" in md
        assert "not a measured run" in md
        assert "A1b merges into the dequantized ternary grid" in md
        assert pt.PENDING not in md


def test_engine_table_renders_cpu_peak_memory_as_na():
    bench = {"llamacpp_bitnet": {"summary": {
        "model_type": "bitnet", "decode_tok_s": {"mean": 3.1},
        "prefill_tok_s": {"mean": 9.0},
        "first_token_latency_ms": {"mean": 100.0},
        "peak_memory_gb": {"mean": 0.0}, "j_per_prompt": None,
        "tokens_per_joule": None, "energy_scope": "not sampled (CPU path)",
        "num_examples": 200}}}
    md = pt.table_engine_matrix(bench)
    assert "n/a (CPU)" in md and "0.00 GB" not in md
    row = [ln for ln in md.splitlines() if ln.startswith("| llamacpp_bitnet")][0]
    assert row.count("n/a (CPU)") == 3  # peak memory + both energy columns
    assert pt.PENDING not in row
