"""Contribution A — the adapter–kernel gap (spec §8.1/§8.2).

A LoRA-fine-tuned ternary model cannot be dropped back onto optimized ternary
kernels by naive merge: the BitLinear weights are quantized to
``γ · Round(Clip(W/γ, -1, 1))`` with ``γ = mean(|W|)`` (absmean).  Adding a
small dense delta and re-ternarizing sends almost every delta to zero, so the
adaptation silently disappears (spec §8.1; the headline claim of RQ5).

This module quantifies the trap without a model download:

* ``load_adapter_matrices`` reads ``adapter_model.safetensors`` (lazy
  ``safetensors`` import) into ``{layer: (A, B)}``;
* ``delta_norm_stats`` reports per-layer ``||ΔW||`` with
  ``ΔW = (alpha/r) · B @ A``;
* ``ternary_scale`` computes γ = mean(|W|);
* ``rounding_fraction`` returns the fraction of delta entries that round to
  zero under ``Round(Clip((W+ΔW)/γ, -1, 1))``;
* ``merge_and_requantize`` produces the int8 ternary {-1, 0, 1} tensor.

Derivation of the rounding threshold (spec §8.1): ternary weights sit on
``γ·s`` with ``s ∈ {-1, 0, 1}``, so ``(W + ΔW)/γ = s + ΔW/γ``.  The
re-quantized index stays ``s`` — i.e. the delta vanishes — exactly when
``|ΔW/γ| < 1/2``, equivalently ``|ΔW| < γ/2``.  The boundary is strict
because ties are implementation-dependent (round-half-even vs away from
zero).

Related deployment finding: PEFT→GGUF export uses ``--outfile``, not ``--out``
(findings-v2 E6), relevant to the runtime-LoRA escape path A3.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os


def _torch():
    """Lazy torch import so this module stays import-safe on light hosts."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "adapter_gap requires torch (CPU build is sufficient); "
            "install requirements.txt before running the CLI"
        ) from exc
    return torch


# ---------------------------------------------------------------------------
# Adapter loading
# ---------------------------------------------------------------------------

def load_adapter_matrices(adapter_dir: str) -> dict:
    """Load ``{layer: (A, B)}`` from ``adapter_model.safetensors``.

    ``safetensors`` and torch are imported lazily — the pure statistics
    functions work on caller-supplied tensors with no adapter file present.
    Supports both plain PEFT keys (``...q_proj.lora_A.weight``) and named
    adapters (``...q_proj.lora_A.default.weight``).
    """
    try:
        from safetensors.torch import load_file
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "load_adapter_matrices requires safetensors "
            "(installed with transformers/peft)"
        ) from exc

    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no adapter_model.safetensors in {adapter_dir!r}"
        )
    tensors = load_file(path)

    pairs = {}
    for key in sorted(tensors):
        if ".lora_A." not in key:
            continue
        b_key = key.replace(".lora_A.", ".lora_B.", 1)
        if b_key not in tensors:
            continue
        layer = key.split(".lora_A.", 1)[0]
        pairs[layer] = (tensors[key], tensors[b_key])

    if not pairs:
        raise ValueError(
            f"{path}: found no matching lora_A/lora_B pairs "
            f"({len(tensors)} tensors) — not a PEFT adapter file?"
        )
    return pairs


# ---------------------------------------------------------------------------
# Pure statistics
# ---------------------------------------------------------------------------

def adapter_deltas(pairs: dict, scaling: float = 1.0) -> dict:
    """Per-layer ``ΔW = scaling · B @ A`` (scaling is alpha/r)."""
    torch = _torch()
    scaling = float(scaling)
    if not math.isfinite(scaling):
        raise ValueError(f"scaling must be finite, got {scaling!r}")
    if not pairs:
        raise ValueError("no adapter matrices supplied")

    deltas = {}
    for layer, (a, b) in sorted(pairs.items()):
        A = torch.as_tensor(a).detach().to(torch.float32)
        B = torch.as_tensor(b).detach().to(torch.float32)
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError(
                f"{layer}: LoRA A/B must be 2-D, got "
                f"A{A.shape} B{B.shape}"
            )
        if B.shape[1] != A.shape[0]:
            raise ValueError(
                f"{layer}: rank mismatch A{A.shape} vs B{B.shape}"
            )
        deltas[layer] = scaling * (B @ A)
    return deltas


def delta_norm_stats(pairs: dict, scaling: float = 1.0) -> dict:
    """Frobenius ``||ΔW||`` per layer plus global mean/max.

    ``scaling`` is the LoRA merge factor ``alpha / r`` (pass it from
    ``adapter_config.json``); it defaults to 1.0 so the pure math is usable
    standalone.  The un-scaled norm answers "how big is the adapter
    signal?"; comparing it to γ answers "does ternary re-quantization see
    it?".
    """
    torch = _torch()
    deltas = adapter_deltas(pairs, scaling=scaling)
    per_layer = {
        layer: float(torch.linalg.matrix_norm(delta, ord="fro").item())
        for layer, delta in sorted(deltas.items())
    }
    norms = list(per_layer.values())
    return {
        "per_layer": per_layer,
        "mean": sum(norms) / len(norms),
        "max": max(norms),
        "n_layers": len(norms),
        "scaling": float(scaling),
    }


def ternary_scale(weight) -> float:
    """BitNet absmean quantization scale γ = mean(|W|)."""
    torch = _torch()
    W = torch.as_tensor(weight).detach().to(torch.float32)
    if W.numel() == 0:
        return 0.0
    return float(W.abs().mean().item())


def _as_tensor_list(deltas) -> list:
    """Normalize tensor / dict / sequence inputs into a list of tensors."""
    torch = _torch()
    if isinstance(deltas, dict):
        return [torch.as_tensor(v) for v in deltas.values()]
    if torch.is_tensor(deltas):
        return [deltas]
    if isinstance(deltas, (list, tuple)):
        return [torch.as_tensor(v) for v in deltas]
    return [torch.as_tensor(deltas)]


def rounding_fraction(deltas, gamma: float) -> float:
    """Fraction of ``|ΔW|`` entries with ``|ΔW| < γ/2`` (round-to-zero).

    See the module docstring for the derivation.  ``deltas`` may be a tensor,
    a ``{layer: tensor}`` dict (e.g. ``adapter_deltas``), or a sequence of
    tensors.  The comparison is strict: an entry exactly at ``γ/2`` is not
    counted because tie-breaking is implementation-defined.
    """
    torch = _torch()
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")

    threshold = gamma / 2.0
    total = 0
    below = 0
    for tensor in _as_tensor_list(deltas):
        values = tensor.detach().to(torch.float32).abs().reshape(-1)
        total += int(values.numel())
        below += int((values < threshold).sum().item())
    if total == 0:
        return 0.0
    return below / total


def delta_survival(deltas, gamma: float) -> dict:
    """How much of the adapter survives ternary rounding at scale ``gamma``.

    ``rounding_fraction`` alone is misleading as a headline: a small adapter
    trivially rounds to zero, and the number stays 100% no matter how strong
    the fine-tuning is or how weak it is. The informative quantity is the
    margin between the largest delta entry and the rounding boundary:

        margin = max|ΔW| / (γ/2)

    ``margin < 1`` means *every* entry rounds to zero, so a naive merge into
    the native ternary checkpoint cannot represent the adapter at all -- the
    gap that runtime LoRA (A3) exists to address. ``margin >= 1`` means part
    of the signal survives.

    ``gamma`` may be a scalar or a ``{normalised_layer_name: gamma}`` dict; the
    per-layer form is the correct comparison when BitNet's per-tensor absmean
    scales differ across modules.
    """
    torch = _torch()
    per_layer = {}
    items = (deltas.items() if isinstance(deltas, dict)
             else enumerate(_as_tensor_list(deltas)))
    for name, tensor in items:
        t = tensor.detach().to(torch.float32)
        layer_gamma = gamma
        if isinstance(gamma, dict):
            layer_gamma = gamma.get(normalise_layer_name(name))
            if layer_gamma is None:
                continue
        if layer_gamma <= 0:
            continue
        max_abs = float(t.abs().max().item()) if t.numel() else 0.0
        per_layer[str(name)] = {
            "max_abs_delta": max_abs,
            "gamma": float(layer_gamma),
            "margin": max_abs / (float(layer_gamma) / 2.0),
        }
    if not per_layer:
        return {"per_layer": {}, "min_margin": None, "max_margin": None,
                "layers_collapsing": 0, "n_layers": 0}
    margins = [v["margin"] for v in per_layer.values()]
    return {
        "per_layer": per_layer,
        "min_margin": min(margins),
        "max_margin": max(margins),
        "layers_collapsing": sum(1 for m in margins if m < 1.0),
        "n_layers": len(margins),
    }


def normalise_layer_name(name: str) -> str:
    """Map PEFT and base-model tensor names onto one key.

    ``base_model.model.model.layers.9.self_attn.q_proj`` (adapter) and
    ``model.layers.9.self_attn.q_proj.weight`` (base) both become
    ``model.layers.9.self_attn.q_proj``.
    """
    n = str(name)
    for suffix in (".weight", ".lora_A", ".lora_B"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    if n.startswith("base_model.model."):
        n = n[len("base_model.model."):]
    return n


def merge_and_requantize(W, delta, gamma: float):
    """Naive merge + ternary re-quantization → int8 {-1, 0, 1}.

    ``Round(Clip((W + ΔW)/γ, -1, 1))`` with torch's round-half-to-even.
    This is the A1 "trap" path from spec §8.2: the returned tensor is a valid
    ternary weight but usually no longer encodes the fine-tuning signal.
    """
    torch = _torch()
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")

    Wt = torch.as_tensor(W).detach().to(torch.float32)
    Dt = torch.as_tensor(delta).detach().to(torch.float32)
    merged = (Wt + Dt) / gamma
    return torch.clamp(torch.round(merged), -1.0, 1.0).to(torch.int8)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def mean_abs_over(tensors):
    """Weighted mean |W| across tensors (the absmean ternary scale γ).

    Accepts any objects supporting ``.abs().sum()`` and ``.numel()`` (torch
    tensors). Weighting by element count makes γ the scale a single global
    absmean quantizer would use, rather than an average of per-tensor means
    (which would over-weight the smallest matrices).
    """
    total_abs = 0.0
    total_num = 0
    for t in tensors:
        total_abs += float(t.float().abs().sum())
        total_num += int(t.numel())
    if total_num == 0:
        raise ValueError("no elements to average over")
    return total_abs / total_num


def gamma_from_model(model_dir, target_modules, max_tensors=None):
    """γ = mean(|W|) over the base weights the adapter actually modifies.

    BitNet b1.58 uses absmean quantization, so γ differs per tensor; for the
    round-to-zero fraction we need one comparable scale, and the honest choice
    is the element-weighted absmean over exactly the modules the adapter
    touches (not the whole model, which would be dominated by embeddings).
    """
    import torch
    from safetensors import safe_open

    index = os.path.join(model_dir, "model.safetensors.index.json")
    files = []
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted({os.path.join(model_dir, v) for v in weight_map.values()})
    else:
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise SystemExit(f"no safetensors under {model_dir}")

    want = tuple(target_modules or ())
    names, per_layer = [], {}
    # E60: accumulate instead of keeping every tensor alive. A full adapter
    # touches ~224 projection matrices (~1.8 GB as bf16 tensors); holding them
    # all next to a running training job is avoidable, and the sums are all we
    # need. The old list also made "run it on the whole adapter" risky.
    total_abs = 0.0
    total_num = 0
    for path in files:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                if not name.endswith(".weight"):
                    continue
                if want and not any(m in name for m in want):
                    continue
                t = f.get_tensor(name).float()
                abs_sum = float(t.abs().sum())
                numel = int(t.numel())
                total_abs += abs_sum
                total_num += numel
                if numel:
                    per_layer[normalise_layer_name(name)] = abs_sum / numel
                names.append(name)
                del t
                if max_tensors and len(names) >= max_tensors:
                    break
        if max_tensors and len(names) >= max_tensors:
            break
    if not names or total_num == 0:
        raise SystemExit(
            f"no .weight tensors matched target modules {list(want)} in {model_dir}")
    gamma = total_abs / total_num
    return gamma, len(names), per_layer


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Adapter-kernel gap statistics for one PEFT adapter "
                    "(spec §8.1)"
    )
    ap.add_argument("--adapter_dir", required=True,
                    help="directory containing adapter_model.safetensors")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--gamma", type=float, default=None,
                    help="optional ternary scale γ to also compute the "
                         "rounding-to-zero fraction over all ΔW entries")
    ap.add_argument("--gamma_from_model", default=None,
                    help="BF16 model dir: compute γ as the element-weighted "
                         "mean |W| over the adapter's target modules (E49)")
    ap.add_argument("--max_gamma_tensors", type=int, default=None,
                    help="cap tensors read when computing gamma (smoke tests)")
    args = ap.parse_args(argv)

    scaling = 1.0
    per_layer_gamma = {}
    cfg_path = os.path.join(args.adapter_dir, "adapter_config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        rank = cfg.get("r") or cfg.get("rank")
        alpha = cfg.get("lora_alpha", cfg.get("alpha"))
        if rank and alpha:
            scaling = float(alpha) / float(rank)

    pairs = load_adapter_matrices(args.adapter_dir)
    stats = delta_norm_stats(pairs, scaling=scaling)

    print(f"Adapter: {args.adapter_dir}")
    print(f"  layers={stats['n_layers']}  scaling(alpha/r)={scaling:g}")
    print(f"  {'layer':<72s} {'||dW||':>12s}")
    for layer, norm in stats["per_layer"].items():
        print(f"  {layer:<72s} {norm:12.6f}")
    print(f"  {'MEAN':<72s} {stats['mean']:12.6f}")
    print(f"  {'MAX':<72s} {stats['max']:12.6f}")

    payload = {
        "adapter_dir": args.adapter_dir,
        "scaling": stats["scaling"],
        "n_layers": stats["n_layers"],
        "per_layer_delta_norm": stats["per_layer"],
        "mean_delta_norm": stats["mean"],
        "max_delta_norm": stats["max"],
    }

    if args.gamma is None and args.gamma_from_model:
        targets = cfg.get("target_modules") or []
        gamma, n, per_layer_gamma = gamma_from_model(
            args.gamma_from_model, targets, max_tensors=args.max_gamma_tensors)
        args.gamma = gamma
        payload["gamma_source"] = (f"mean|W| over {n} base tensors matching "
                                   f"target_modules={targets}")
        print(f"\n  gamma from model: {gamma:.8g} over {n} tensor(s)")

    if args.gamma is not None:
        deltas = adapter_deltas(pairs, scaling=scaling)
        frac = rounding_fraction(deltas, args.gamma)
        payload["gamma"] = args.gamma
        payload["rounding_fraction"] = frac
        # E51: the percentage alone is 100% for any realistic adapter, which
        # reads as a null result. The margin is the measurement: how far the
        # largest delta entry sits from the rounding boundary gamma/2.
        surv = delta_survival(deltas, per_layer_gamma if per_layer_gamma else args.gamma)
        payload["adapter_survival"] = surv
        print(f"\n  gamma={args.gamma:g} -> {frac * 100:.2f}% of |dW| "
              f"entries round to zero (|dW| < gamma/2)")
        if surv["n_layers"]:
            print(f"  survival margin max|dW| / (gamma/2): "
                  f"min={surv['min_margin']:.3f} max={surv['max_margin']:.3f} "
                  f"over {surv['n_layers']} layer(s)")
            if surv["layers_collapsing"] == surv["n_layers"]:
                print("  => the adapter is annihilated by a naive merge into the "
                      "ternary checkpoint at this scale (runtime LoRA required)")
    else:
        print("\n  (pass --gamma to compute the round-to-zero fraction)")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {args.out}")
    return payload


if __name__ == "__main__":
    main()
