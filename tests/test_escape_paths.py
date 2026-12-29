"""Tests for src/escape_paths.py (Contribution A escape-path helpers)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def load():
    spec = importlib.util.spec_from_file_location(
        "escape_paths", REPO / "src" / "escape_paths.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ep = load()


def test_make_dev_subset_is_deterministic_and_manifested(tmp_path):
    dev = tmp_path / "spider_dev.jsonl"
    rows = [{"q": i, "gold_sql": f"SELECT {i}"} for i in range(500)]
    dev.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "subset.jsonl"
    man = tmp_path / "manifest.json"
    m1 = ep.make_dev_subset(dev, out, man, n=50, seed=42)
    subset = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(subset) == 50
    assert [r["q"] for r in subset] == m1["indices"]
    assert m1["n"] == 50 and m1["seed"] == 42 and not m1["stratified"]
    assert len(m1["subset_sha256"]) == 64
    assert json.loads(man.read_text())["indices"] == m1["indices"]
    out2 = tmp_path / "subset2.jsonl"
    m2 = ep.make_dev_subset(dev, out2, None, n=50, seed=42)
    assert m2["subset_sha256"] == m1["subset_sha256"]


def test_subset_ex_from_results_uses_indices(tmp_path):
    results = [
        {"idx": i, "execution_match": (i % 2 == 0), "exact_match": False,
         "ex_timeout": False}
        for i in range(10)
    ]
    r = ep.subset_ex_from_results(results, [0, 1, 2, 4])
    assert r["n"] == 4 and r["ex_correct"] == 3
    assert r["execution_accuracy"] == 75.0
    p = tmp_path / "eval_results.json"
    p.write_text(json.dumps(results))
    assert ep.subset_ex_from_results_file(p, [0, 1])["ex_correct"] == 1
    with pytest.raises(KeyError):
        ep.subset_ex_from_results(results, [99])


def test_fake_quantize_and_quantize_pairs():
    torch = pytest.importorskip("torch")
    t = torch.tensor([-1.0, 0.0, 1.0, 0.5])
    q8 = ep.fake_quantize_symmetric(t, 8)
    assert float((t - q8).abs().max()) < 0.02
    q4 = ep.fake_quantize_symmetric(t, 4)
    assert float((t - q4).abs().max()) < 0.12
    assert torch.allclose(ep.fake_quantize_symmetric(torch.zeros(3), 8),
                          torch.zeros(3))
    pairs = {"layer.0": (torch.randn(4, 8), torch.randn(6, 4))}
    new, stats = ep.quantize_pairs(pairs, 8)
    assert stats["bits"] == 8 and stats["n_tensors"] == 2
    assert stats["max_abs_error"] > 0 and stats["relative_error"] < 0.05


def test_a1_exact_collapse_on_synthetic_model(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from safetensors.torch import save_file

    # Base weights: ternary * gamma per layer, gamma=2.0
    W = torch.tensor([[2.0, 0.0, -2.0], [0.0, 2.0, 0.0]])
    gamma = float(W.abs().mean())        # 1.333.. -> W/gamma not exactly ints;
    # use ternary values matching mean |W| = gamma: choose W with mean|W|=1
    W = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": W},
              str(model_dir / "model.safetensors"))
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    # tiny deltas < gamma/2 (gamma=1/3): all entries collapse
    A = torch.full((2, 3), 0.01)
    B = torch.full((2, 2), 0.01)
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
              str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps(
        {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}))
    res = ep.a1_exact_collapse(adapter_dir, model_dir)
    assert res["n_layers"] == 1
    assert res["exact_collapse"] is True
    assert res["changed_entries"] == 0
    assert res["layers_equal_base"] == 1
    assert res["per_layer"]["model.layers.0.self_attn.q_proj"]["all_equal"]


def test_a1_detects_surviving_delta(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from safetensors.torch import save_file

    W = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": W},
              str(model_dir / "model.safetensors"))
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    # huge delta pushes entry past gamma/2 -> must not claim exact collapse
    A = torch.full((2, 2), 1.0)
    B = torch.full((2, 2), 1.0)
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
              str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps(
        {"r": 2, "lora_alpha": 2, "target_modules": ["q_proj"]}))
    res = ep.a1_exact_collapse(adapter_dir, model_dir)
    assert res["exact_collapse"] is False
    assert res["changed_entries"] > 0


def test_a3_eval_subset_labels_base_only_vs_lora(tmp_path, monkeypatch):
    """E114: lora_path=None must produce distinct base-only provenance."""
    import subprocess
    import evaluate_spider
    import sql_logic
    subset = tmp_path / "subset.jsonl"
    subset.write_text(json.dumps({
        "prompt": "### SQL:\n", "db_id": "x",
        "gold_sql": "SELECT 1"}) + "\n", encoding="utf-8")

    class _Done:
        returncode = 0
        stdout = b"SELECT 1;\n\n[ Prompt: 1 t/s | Generation: 1 t/s ]\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done())
    monkeypatch.setattr(sql_logic, "extract_sql", lambda text: "SELECT 1")
    monkeypatch.setattr(evaluate_spider, "build_db_path_map", lambda dirs: {})
    monkeypatch.setattr(evaluate_spider, "execution_match",
                        lambda p, g, d: True)
    monkeypatch.setattr(evaluate_spider, "exact_match", lambda p, g: True)

    out_base = tmp_path / "base"
    s = ep.a3_eval_subset("bin", "m.gguf", None, subset, str(tmp_path),
                          out_base)
    assert s["path"] == "A3_base_only_llamacpp"
    assert s["lora"] is None and s["lora_bytes"] is None
    assert s["execution_accuracy"] == 100.0
    assert (out_base / "eval_summary_subset300.json").is_file()

    lora = tmp_path / "lora.gguf"
    lora.write_bytes(b"abc")
    s2 = ep.a3_eval_subset("bin", "m.gguf", str(lora), subset,
                           str(tmp_path), tmp_path / "lora")
    assert s2["path"] == "A3_runtime_lora_llamacpp"
    assert s2["lora_bytes"] == 3


def test_parse_llamacpp_generation_truncated_and_short():
    prompt = "### Task: Generate SQL\n\n### SQL:\n"
    long_out = ("banner\n\n> ### Task: Generate SQL\n\n### Database Schema:\n"
                "CREATE TABLE ...\n... (truncated)\n"
                "SELECT count(*) FROM singer;\n\n"
                "[ Prompt: 25.0 t/s | Generation: 9.0 t/s ]\n\n> \n\nExiting...\n")
    assert ep.parse_llamacpp_generation(long_out, "long prompt") == \
        "SELECT count(*) FROM singer;"
    short_out = ("banner\n\n> " + prompt +
                 "SELECT count(*) FROM singer;\n\n"
                 "[ Prompt: 25.0 t/s | Generation: 9.0 t/s ]\n\n> \n\nExiting...\n")
    assert ep.parse_llamacpp_generation(short_out, prompt) == \
        "SELECT count(*) FROM singer;"


def test_patch_qvac_lora_bitnet_is_idempotent(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "patch_tool", REPO / "tools" / "patch_qvac_lora_bitnet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "qvac"
    (root / "conversion").mkdir(parents=True)
    (root / "conversion" / "bitnet.py").write_text(
        "if foo ]) and not ternary_weight:\n"
        "            # transform weight into 1/0/-1 (in fp32)\n"
        "            data_torch = self.weight_quant(data_torch)\n")
    assert mod.apply_patch(str(root)) == "patched"
    assert mod.apply_patch(str(root)) == "already_patched"
    assert "LoraTorchTensor" in (root / "conversion" / "bitnet.py").read_text()


def test_patch_qvac_bitnet_ffn_is_idempotent(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "patch_ffn", REPO / "tools" / "patch_qvac_bitnet_ffn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "qvac"
    (root / "src" / "models").mkdir(parents=True)
    p = root / "src" / "models" / "bitnet.cpp"
    p.write_text("build_ffn(cur, up, gate, NULL, NULL, NULL,\n"
                 "          LLM_FFN_SILU, LLM_FFN_PAR, il);\n")
    assert mod.apply_patch(str(root)) == "patched"
    assert "LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);" in p.read_text()
    assert "LLM_FFN_SILU" not in p.read_text()
    assert mod.apply_patch(str(root)) == "already_patched"


def test_a1_merge_bf16_changes_entries_and_copies_config(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from safetensors.torch import save_file
    W = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": W},
              str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text("{}")
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    A = torch.ones(2, 2)
    B = torch.ones(2, 2)
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
              str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps(
        {"r": 2, "lora_alpha": 2, "target_modules": ["q_proj"]}))
    out = tmp_path / "merged"
    meta = ep.a1_merge_bf16(adapter_dir, model_dir, out)
    assert meta["changed_entries"] > 0
    assert (out / "config.json").is_file()
    assert (out / "model.safetensors").is_file()


def test_a1_merge_materializes_weights_for_online_bitnet_quant(tmp_path):
    """E105: online WeightQuant must reconstruct gamma*merged_s, not shrink."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from safetensors.torch import load_file, save_file
    W = torch.tensor([[0.6, 0.0], [-0.6, 0.0]])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": W},
              str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text("{}")
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    A = torch.eye(2)
    B = torch.tensor([[-0.2, 0.0], [0.0, -0.2]])   # delta = B @ A, scaling 1
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
              str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps(
        {"r": 2, "lora_alpha": 2, "target_modules": ["q_proj"]}))
    out = tmp_path / "merged"
    meta = ep.a1_merge_bf16(adapter_dir, model_dir, out)
    assert meta["changed_entries"] == 1
    t = load_file(str(out / "model.safetensors"))[
        "model.layers.0.self_attn.q_proj.weight"].float()
    gamma2 = float(t.abs().mean().item())
    effective = torch.round(t / gamma2).clamp(-1.0, 1.0) * gamma2
    expected = torch.tensor([[0.3, 0.0], [-0.3, -0.3]])
    assert torch.allclose(effective, expected, atol=1e-5), (effective, t)


def test_quantize_dense_base_to_ternary_only_touches_projections():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(2, 2, bias=False)
            self.other = nn.Linear(2, 2, bias=False)
            self.lm_head = nn.Linear(2, 2, bias=False)

    m = Dummy()
    Wq = torch.tensor([[0.6, -0.3], [-0.6, 0.3]])
    Wo = torch.tensor([[0.7, -0.2], [0.1, -0.4]])
    with torch.no_grad():
        m.q_proj.weight.copy_(Wq)
        m.other.weight.copy_(Wo)
        m.lm_head.weight.copy_(Wo.clone())
    n = ep.quantize_dense_base_to_ternary(m)
    assert n == 1
    gamma = Wq.abs().mean()
    expected = torch.round(Wq / gamma).clamp(-1, 1) * gamma
    assert torch.allclose(m.q_proj.weight, expected)
    assert torch.equal(m.other.weight, Wo)
    assert torch.equal(m.lm_head.weight, Wo)
