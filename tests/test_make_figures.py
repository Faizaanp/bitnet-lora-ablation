"""Tests for tools/make_figures.py (pure SVG, no matplotlib)."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "make_figures", REPO / "tools" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_figures_with_synthetic_artifacts(tmp_path):
    mf = load()
    h = tmp_path / "hist" / "bitnet_r4_all_lr1e4"
    h.mkdir(parents=True)
    (h / "eval_history.json").write_text(json.dumps(
        [{"epoch": 1, "val_ex": 10.0}, {"epoch": 3, "val_ex": 30.0}]))
    out = mf.build_b1_figure(str(tmp_path / "hist"), str(tmp_path / "fig1.svg"))
    assert Path(out).is_file() and "<svg" in Path(out).read_text()
    assert "rank r=4" in Path(out).read_text()
    gap = tmp_path / "gap.json"
    gap.write_text(json.dumps({"adapter_survival": {"per_layer": {
        "a": {"margin": 0.02}, "b": {"margin": 0.05}}}}))
    o3 = mf.build_adapter_gap_figure(str(gap), str(tmp_path / "fig3.svg"))
    txt = Path(o3).read_text()
    assert "n=2 layers" in txt and "max=0.0500" in txt
    o2 = mf.build_finalist_figure(str(tmp_path / "hist"), str(tmp_path / "fig2.svg"))
    assert Path(o2).is_file()
