"""Adapter-kernel gap math (spec §8.1; no GPU, no model download).

Hand-computed ΔW norms, the strict γ/2 round-to-zero boundary, and the
{-1, 0, 1} guarantee of naive merge + ternary re-quantization.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import adapter_gap as ag  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# ΔW norms
# ---------------------------------------------------------------------------

def test_delta_norm_2x2_identity_is_sqrt2():
    A = torch.eye(2)
    B = torch.eye(2)
    stats = ag.delta_norm_stats({"layer0": (A, B)}, scaling=1.0)
    assert stats["per_layer"]["layer0"] == pytest.approx(math.sqrt(2.0))
    assert stats["mean"] == pytest.approx(math.sqrt(2.0))
    assert stats["max"] == pytest.approx(math.sqrt(2.0))
    assert stats["n_layers"] == 1
    assert stats["scaling"] == 1.0


def test_delta_norm_applies_alpha_over_r():
    # B@A = I2 -> ||I2||_F = sqrt(2); scaling alpha/r = 4/2 = 2
    stats = ag.delta_norm_stats(
        {"layer0": (torch.eye(2), torch.eye(2))}, scaling=4 / 2
    )
    assert stats["per_layer"]["layer0"] == pytest.approx(2.0 * math.sqrt(2.0))


def test_delta_norm_global_mean_and_max_across_layers():
    pairs = {
        "a": (torch.eye(2), torch.eye(2)),        # sqrt(2)
        "b": (torch.eye(2), 2.0 * torch.eye(2)),  # 2*sqrt(2)
    }
    stats = ag.delta_norm_stats(pairs)
    assert stats["mean"] == pytest.approx(1.5 * math.sqrt(2.0))
    assert stats["max"] == pytest.approx(2.0 * math.sqrt(2.0))


def test_delta_rank_mismatch_raises():
    with pytest.raises(ValueError, match="rank mismatch"):
        ag.delta_norm_stats({"bad": (torch.zeros(2, 3), torch.zeros(2, 5))})


# ---------------------------------------------------------------------------
# γ and the round-to-zero boundary
# ---------------------------------------------------------------------------

def test_ternary_scale_is_absmean():
    gamma = ag.ternary_scale(torch.tensor([[1.0, -3.0], [2.0, 0.0]]))
    assert gamma == pytest.approx(1.5)


def test_rounding_fraction_strict_gamma_over_2_boundary():
    gamma = 2.0
    deltas = torch.tensor([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    # Strictly below 1.0: -0.5, 0.0, +0.5 -> 3/7. Exact ±1.0 excluded.
    assert ag.rounding_fraction(deltas, gamma) == pytest.approx(3.0 / 7.0)


def test_rounding_fraction_all_zero_deltas():
    assert ag.rounding_fraction(torch.zeros(16), gamma=1.2) == pytest.approx(1.0)


def test_rounding_fraction_accepts_layer_dict():
    deltas = {
        "a": torch.tensor([0.1, 5.0]),
        "b": torch.tensor([-0.2, -5.0]),
    }
    # threshold 0.5 -> two of four entries below it
    assert ag.rounding_fraction(deltas, 1.0) == pytest.approx(0.5)


def test_rounding_fraction_rejects_negative_gamma():
    with pytest.raises(ValueError, match="gamma"):
        ag.rounding_fraction(torch.zeros(1), -1.0)


# ---------------------------------------------------------------------------
# Naive merge + ternary re-quantization
# ---------------------------------------------------------------------------

def test_merge_and_requantize_only_ternary_values():
    W = torch.tensor([[0.0, 2.0], [-2.0, 0.0], [0.0, 0.0]])
    delta = torch.tensor([[0.9, -3.0], [3.0, 0.0], [0.0, 0.0]])
    q = ag.merge_and_requantize(W, delta, gamma=2.0)

    assert q.dtype == torch.int8
    assert q.shape == W.shape
    assert set(torch.unique(q).tolist()) <= {-1, 0, 1}


def test_merge_and_requantize_clips_to_ternary_range():
    q = ag.merge_and_requantize(
        torch.tensor([[2.0, -2.0]]), torch.tensor([[10.0, -10.0]]), gamma=2.0
    )
    assert q.tolist() == [[1, -1]]


def test_merge_rejects_zero_gamma():
    with pytest.raises(ValueError, match="gamma"):
        ag.merge_and_requantize(torch.zeros(1), torch.zeros(1), gamma=0.0)


# ---------------------------------------------------------------------------
# Adapter file loading (lazy safetensors) + CLI
# ---------------------------------------------------------------------------

def _write_adapter(dirpath):
    st = pytest.importorskip("safetensors.torch")
    A = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    B = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    st.save_file({
        "base_model.model.layers.0.q_proj.lora_A.weight": A,
        "base_model.model.layers.0.q_proj.lora_B.weight": B,
    }, str(dirpath / "adapter_model.safetensors"))
    (dirpath / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8"
    )


def test_load_adapter_matrices_pairs_lora_a_b(tmp_path):
    _write_adapter(tmp_path)
    pairs = ag.load_adapter_matrices(str(tmp_path))
    assert set(pairs) == {"base_model.model.layers.0.q_proj"}
    A, B = pairs["base_model.model.layers.0.q_proj"]
    assert tuple(A.shape) == (2, 4)
    assert tuple(B.shape) == (3, 2)


def test_load_adapter_matrices_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ag.load_adapter_matrices(str(tmp_path))


def test_cli_writes_statistics_and_rounding_fraction(tmp_path):
    _write_adapter(tmp_path)
    out = tmp_path / "gap.json"
    result = subprocess.run(
        [sys.executable, str(REPO / "src" / "adapter_gap.py"),
         "--adapter_dir", str(tmp_path), "--out", str(out),
         "--gamma", "1.0"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text())
    assert payload["n_layers"] == 1
    assert payload["scaling"] == pytest.approx(2.0)   # alpha/r = 4/2
    assert payload["gamma"] == pytest.approx(1.0)
    assert 0.0 <= payload["rounding_fraction"] <= 1.0
    assert "MEAN" in result.stdout
