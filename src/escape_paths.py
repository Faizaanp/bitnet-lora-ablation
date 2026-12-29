"""Contribution A escape-path helpers (spec §8.1/§8.2, RQ5).

A1 naive ternary merge is proved exact-collapse: for every adapted layer the
re-quantized merged weight equals the unadapted ternary weight. A2 merges the
adapter into BF16 weights (dequantize-merge-recast), A4 fake-quantizes the
adapter A/B matrices, and all escape-path accuracies are compared on one
seed-locked 300-example Spider dev subset (manifest + SHA-256).

Heavy ML imports (torch/transformers/peft/safetensors) are lazy so pure
helpers can be unit-tested on a light host.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

SUBSET_N = 300
SUBSET_SEED = 42


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_dev_subset(dev_jsonl, out_jsonl, manifest_path=None,
                    n=SUBSET_N, seed=SUBSET_SEED):
    """Write a deterministic seed-locked subset of the dev JSONL.

    Returns the manifest dict (also written to manifest_path when given).
    Indices refer to row positions in the source dev JSONL so full-dev
    zero-shot per-example results can be scored on the same rows.
    """
    with open(dev_jsonl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    n = min(int(n), len(rows))
    if n <= 0:
        raise ValueError("subset size must be positive")
    rng = random.Random(int(seed))
    indices = sorted(rng.sample(range(len(rows)), n))
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in indices:
            f.write(json.dumps(rows[i]) + "\n")
    manifest = {
        "source": str(dev_jsonl),
        "source_sha256": _sha256_file(dev_jsonl),
        "n": n,
        "seed": int(seed),
        "indices": indices,
        "subset_file": str(out_jsonl),
        "subset_sha256": _sha256_file(out_jsonl),
        "stratified": False,
        "note": "seed-locked random draw of Spider dev for A1-A4 escape paths",
    }
    if manifest_path:
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return manifest


def subset_ex_from_results(results, indices):
    """Score the subset rows from full-dev per-example results (A1)."""
    by_idx = {int(r["idx"]): r for r in results}
    missing = [i for i in indices if i not in by_idx]
    if missing:
        raise KeyError(f"results missing {len(missing)} subset idx: {missing[:5]}")
    rows = [by_idx[int(i)] for i in indices]
    n = len(rows)
    ex = sum(1 for r in rows if r.get("execution_match") is True)
    em = sum(1 for r in rows if r.get("exact_match") is True)
    timeouts = sum(1 for r in rows if r.get("ex_timeout"))
    return {
        "n": n,
        "ex_correct": ex,
        "execution_accuracy": round(ex / n * 100, 2) if n else 0.0,
        "em_correct": em,
        "exact_match": round(em / n * 100, 2) if n else 0.0,
        "ex_timeouts": timeouts,
    }


def subset_ex_from_results_file(results_path, indices):
    with open(results_path, encoding="utf-8") as f:
        return subset_ex_from_results(json.load(f), indices)


def _model_safetensors(model_dir):
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return sorted({os.path.join(model_dir, v) for v in weight_map.values()})
    import glob
    return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def a1_exact_collapse(adapter_dir, model_dir, max_layers=None):
    """Prove A1 collapse: re-quantized merged weights equal unadapted weights.

    For each adapted layer, load W, compute per-tensor gamma = mean(|W|),
    delta = scaling * B @ A, and compare
        base_s   = clamp(round(W/gamma), -1, 1)
        merged_s = clamp(round((W + delta)/gamma), -1, 1)
    Counting changed entries makes A1's accuracy claim exact (it equals the
    unadapted base on the same rows) rather than an empirical approximation.
    """
    import torch
    from safetensors import safe_open
    from adapter_gap import (load_adapter_matrices, adapter_deltas,
                             merge_and_requantize, normalise_layer_name)

    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    scaling = 1.0
    if os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        r = cfg.get("r") or cfg.get("rank")
        a = cfg.get("lora_alpha", cfg.get("alpha"))
        if r and a:
            scaling = float(a) / float(r)

    pairs = load_adapter_matrices(adapter_dir)
    deltas = {normalise_layer_name(k): v
              for k, v in adapter_deltas(pairs, scaling=scaling).items()}

    files = _model_safetensors(model_dir)
    if not files:
        raise SystemExit(f"no safetensors under {model_dir}")

    per_layer = {}
    total_entries = 0
    changed_total = 0
    max_delta = 0.0
    for path in files:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                if not name.endswith(".weight"):
                    continue
                layer = normalise_layer_name(name)
                delta = deltas.get(layer)
                if delta is None:
                    continue
                W = f.get_tensor(name).detach().to(torch.float32)
                if tuple(W.shape) != tuple(delta.shape):
                    raise ValueError(
                        f"shape mismatch {layer}: W {tuple(W.shape)} vs "
                        f"delta {tuple(delta.shape)}")
                gamma = float(W.abs().mean().item())
                if gamma <= 0:
                    continue
                base_s = torch.clamp(torch.round(W / gamma), -1.0, 1.0)
                merged = merge_and_requantize(W, delta, gamma)
                changed = int((merged != base_s.to(torch.int8)).sum().item())
                n = int(W.numel())
                per_layer[layer] = {
                    "entries": n,
                    "changed_entries": changed,
                    "gamma": gamma,
                    "max_abs_delta": float(delta.abs().max().item()),
                    "all_equal": changed == 0,
                }
                total_entries += n
                changed_total += changed
                max_delta = max(max_delta, per_layer[layer]["max_abs_delta"])
                if max_layers and len(per_layer) >= max_layers:
                    break
        if max_layers and len(per_layer) >= max_layers:
            break

    if not per_layer:
        raise SystemExit("no adapter layers matched base weights")
    layers_equal = sum(1 for v in per_layer.values() if v["all_equal"])
    layers_changed = len(per_layer) - layers_equal
    return {
        "path": "A1_naive_ternary_merge",
        "adapter_dir": str(adapter_dir),
        "model_dir": str(model_dir),
        "scaling": scaling,
        "n_layers": len(per_layer),
        "total_entries": total_entries,
        "changed_entries": changed_total,
        "changed_fraction": (changed_total / total_entries
                             if total_entries else 0.0),
        "layers_equal_base": layers_equal,
        "layers_with_any_change": layers_changed,
        "max_abs_delta": max_delta,
        "exact_collapse": changed_total == 0,
        "per_layer": per_layer,
        "note": ("exact: every merged ternary weight equals the unadapted "
                 "weight; A1 accuracy equals the zero-shot base on the same rows"
                 if changed_total == 0 else
                 "NOT exact: some entries changed; A1 must be evaluated "
                 "empirically on the merged model"),
    }


def a1_merge_bf16(adapter_dir, model_dir, out_dir):
    """A1 empirical: materialize naive ternary-merged weights as BF16 dir.

    For each adapted layer: gamma = mean(|W|), merged_s = round((W + dW)/gamma)
    clipped to {-1,0,1}, W_merged = merged_s * gamma (BF16). Non-adapted
    tensors are copied unchanged. Returns metadata (no evaluation).
    """
    import shutil
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from adapter_gap import (load_adapter_matrices, adapter_deltas,
                             normalise_layer_name)

    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    scaling = 1.0
    if os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        r = cfg.get("r") or cfg.get("rank")
        a = cfg.get("lora_alpha", cfg.get("alpha"))
        if r and a:
            scaling = float(a) / float(r)
    pairs = load_adapter_matrices(adapter_dir)
    deltas = {normalise_layer_name(k): v
              for k, v in adapter_deltas(pairs, scaling=scaling).items()}
    files = _model_safetensors(model_dir)
    if not files:
        raise SystemExit(f"no safetensors under {model_dir}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    changed_total = 0
    entries_total = 0
    layers = 0
    for path in files:
        tensors = {}
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            for name in f.keys():
                t = f.get_tensor(name)
                delta = (deltas.get(normalise_layer_name(name))
                         if name.endswith(".weight") else None)
                if delta is not None and tuple(t.shape) == tuple(delta.shape):
                    W = t.detach().float()
                    gamma = float(W.abs().mean().item())
                    if gamma > 0:
                        base_s = torch.clamp(torch.round(W / gamma), -1.0, 1.0)
                        merged_s = torch.clamp(
                            torch.round((W + delta) / gamma), -1.0, 1.0)
                        changed_total += int((merged_s != base_s).sum().item())
                        entries_total += int(W.numel())
                        layers += 1
                        # AutoBitLinear(online) applies WeightQuant in forward:
                        # gamma' = mean(|t|) then round(t/gamma')*gamma'. Naively
                        # saving merged_s*gamma makes gamma' = gamma*mean(|s|),
                        # shrinking effective weights by the nonzero-symbol
                        # fraction (and collapsing generation). Scale the latent
                        # tensor so mean(|t|)=gamma; WeightQuant then reconstructs
                        # exactly gamma*merged_s.
                        mean_s = float(merged_s.abs().mean().item())
                        scale = (gamma / mean_s) if mean_s > 0 else 0.0
                        t = (merged_s * scale).to(t.dtype)
                tensors[name] = t.contiguous()
        save_file(tensors, str(out / Path(path).name), metadata=meta)
        del tensors
    for f in Path(model_dir).iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, out / f.name)
    bytes_ = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {
        "path": "A1_naive_ternary_merge",
        "adapter_dir": str(adapter_dir),
        "model_dir": str(model_dir),
        "merged_dir": str(out_dir),
        "merged_bytes": bytes_,
        "n_layers": layers,
        "total_entries": entries_total,
        "changed_entries": changed_total,
        "changed_fraction": changed_total / entries_total if entries_total else 0.0,
        "exact_collapse": changed_total == 0,
        "materialization": ("latent weights scaled so online WeightQuant "
                            "reconstructs gamma*merged_s"),
        "note": "materialized naive ternary merge (BF16 container, ternary grid)",
    }


def fake_quantize_symmetric(t, bits):
    """Symmetric per-tensor fake quantization of a tensor (A4 helper)."""
    import torch
    bits = int(bits)
    if bits < 2 or bits > 16:
        raise ValueError("bits must be in [2, 16]")
    t = torch.as_tensor(t).detach().to(torch.float32)
    qmax = float(2 ** (bits - 1) - 1)
    maxv = float(t.abs().max().item()) if t.numel() else 0.0
    if maxv == 0.0:
        return t.clone()
    scale = maxv / qmax
    q = torch.round(t / scale).clamp(-qmax, qmax)
    return q * scale


def quantize_pairs(pairs, bits):
    """Fake-quantize every (A, B) adapter pair; returns (new_pairs, stats)."""
    import torch
    new_pairs = {}
    err_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    n_tensors = 0
    orig_bytes = 0
    numel_total = 0
    for layer, (A, B) in pairs.items():
        qA = fake_quantize_symmetric(A, bits)
        qB = fake_quantize_symmetric(B, bits)
        new_pairs[layer] = (qA, qB)
        for orig, q in ((A, qA), (B, qB)):
            o = torch.as_tensor(orig).detach().float()
            err_sq += float(((o - q) ** 2).sum().item())
            ref_sq += float((o ** 2).sum().item())
            max_abs = max(max_abs, float((o - q).abs().max().item()))
            orig_bytes += int(torch.as_tensor(orig).numel()
                              * torch.as_tensor(orig).element_size())
            numel_total += int(torch.as_tensor(orig).numel())
            n_tensors += 1
    stats = {
        "bits": int(bits),
        "n_tensors": n_tensors,
        "max_abs_error": max_abs,
        "relative_error": (err_sq ** 0.5) / (ref_sq ** 0.5) if ref_sq else 0.0,
        "original_bytes": orig_bytes,
        "quantized_bytes": (numel_total * int(bits) + 7) // 8,
    }
    return new_pairs, stats


def apply_adapter_quantization(model, bits):
    """In-place fake quantization of LoRA A/B parameters on a loaded model."""
    import torch
    from adapter_gap import load_adapter_matrices  # noqa: F401 (keeps lazy)
    n = 0
    max_abs = 0.0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" not in name and "lora_B" not in name:
                continue
            orig = param.detach().float()
            q = fake_quantize_symmetric(orig, bits)
            max_abs = max(max_abs, float((orig - q).abs().max().item()))
            param.copy_(q.to(param.dtype))
            n += 1
    return {"bits": int(bits), "n_tensors": n, "max_abs_error": max_abs}


def quantize_dense_base_to_ternary(model):
    """Reconstruct BitNet's online quantized base weights on a dense model.

    The base checkpoint stores latent weights and the online BitNet quantizer
    replaces the projections with AutoBitLinear: forward computes
    ``gamma = mean(|W|)`` and ``gamma * round(clamp(W/gamma, -1, 1))``. For A2
    we first dequantize that ternary base into a standard dense BF16 model,
    then merge the LoRA delta without re-quantizing.
    """
    import torch
    targets = ("q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj")
    n = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if not name.endswith(targets):
                continue
            W = module.weight.detach().float()
            if W.numel() == 0:
                continue
            gamma = float(W.abs().mean().item())
            if gamma <= 0:
                continue
            q = torch.round(W / gamma).clamp(-1.0, 1.0)
            module.weight.copy_((q * gamma).to(module.weight.dtype))
            n += 1
    return n


def merge_bf16_adapter(adapter_dir, base_model_id, out_dir):
    """A2: dequantize ternary base -> BF16 dense, merge adapter, save dense.

    The saved config has no ``quantization_config`` so loading it evaluates a
    true dense BF16 BitNet (standard nn.Linear forward), not the online ternary
    AutoBitLinear path. Adaptation survives; ternary/TQ2_0 eligibility is lost.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    cfg = AutoConfig.from_pretrained(base_model_id)
    orig_qcfg = getattr(cfg, "quantization_config", None)
    if hasattr(cfg, "quantization_config"):
        cfg.quantization_config = None
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, config=cfg, dtype=torch.bfloat16, device_map="auto")
    n_ternary = quantize_dense_base_to_ternary(model)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id,
                                               fix_mistral_regex=True)
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    # Defensively strip quantization_config from the saved JSON so every loader
    # treats this directory as the dense BF16 escape path.
    cfg_path = os.path.join(out_dir, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        saved_cfg = json.load(f)
    saved_cfg.pop("quantization_config", None)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(saved_cfg, f, indent=2)
    bytes_ = sum(f.stat().st_size for f in Path(out_dir).rglob("*")
                 if f.is_file())
    return {"path": "A2_dequant_merge_bf16", "adapter_dir": str(adapter_dir),
            "base_model_id": str(base_model_id), "merged_dir": str(out_dir),
            "merged_bytes": bytes_, "n_ternary_layers": n_ternary,
            "base_quantization": ("gamma*round(W/gamma) per dense linear "
                                  "reconstructed before LoRA merge"),
            "base_quantization_config_present": orig_qcfg is not None,
            "note": "BF16 dense weights (no quantization_config); ternary/"
                    "TQ2_0 eligibility lost"}


def parse_llamacpp_generation(stdout, prompt):
    """Extract generated text from llama-cli stdout (single-turn prompt).

    llama-cli echoes the prompt after '> ' (middle-truncated with
    '... (truncated)\\n' for long prompts) and terminates with a
    '[ Prompt: ... | Generation: ... ]' stats line.
    """
    text = stdout or ""
    j = text.rfind("[ Prompt:")
    body = text[:j] if j >= 0 else text
    k = body.rfind("\n> ")
    if k >= 0:
        body = body[k + 3:]
    marker = "... (truncated)\n"
    t = body.find(marker)
    if t >= 0:
        body = body[t + len(marker):]
    elif prompt and prompt in body:
        body = body.split(prompt, 1)[1]
    # drop trailing interactive prompt / exit lines
    for tail in ("\n\n> \n\nExiting...", "\n> \n\nExiting..."):
        if tail in body:
            body = body.split(tail, 1)[0]
    return body.strip()


def a3_eval_subset(binary, gguf_path, lora_path, subset_jsonl, db_dir, out_dir,
                   max_new_tokens=128, ctx=1024, threads=2):
    """A3: evaluate llama.cpp TQ2_0 ± runtime LoRA on the escape subset.

    With ``lora_path=None`` this is the base-only TQ2_0 control (E114).
    """
    import subprocess
    import time
    from pathlib import Path
    from evaluate_spider import (execution_match, exact_match,
                                 build_db_path_map)
    from sql_logic import extract_sql

    with open(subset_jsonl, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    db_map = build_db_path_map([db_dir])
    results = []
    ex_correct = em_correct = timeouts = db_missing = 0
    wall_total = 0.0
    for i, ex in enumerate(examples):
        cmd = [str(binary), "-m", str(gguf_path), "-p", ex["prompt"],
               "-n", str(int(max_new_tokens)), "-c", str(int(ctx)),
               "--flash-attn", "on", "-t", str(int(threads)),
               "--temp", "0", "--seed", "42"]
        if lora_path:
            cmd += ["--lora", str(lora_path)]
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, timeout=600,
                                  stdin=subprocess.DEVNULL)
            wall_s = time.perf_counter() - t0
            out = (proc.stdout or b"").decode("utf-8", "replace")
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            wall_s = 600.0
            out = ""
            rc = -9
            timed_out = True
        wall_total += wall_s
        generated = "" if timed_out or rc != 0 else parse_llamacpp_generation(
            out, ex["prompt"])
        pred_sql = extract_sql(generated)
        db_id = ex.get("db_id", "")
        db_path = ex.get("db_path", "")
        if not (db_path and os.path.exists(db_path)):
            db_path = db_map.get(db_id, "")
        if not db_path:
            db_missing += 1
        r = execution_match(pred_sql, ex["gold_sql"], db_path)
        is_timeout = r is None
        is_ex = r is True
        is_em = exact_match(pred_sql, ex["gold_sql"])
        ex_correct += int(is_ex)
        em_correct += int(is_em)
        timeouts += int(is_timeout)
        results.append({
            "idx": i, "db_id": db_id, "gold_sql": ex["gold_sql"],
            "pred_sql": pred_sql, "generated_raw": generated,
            "execution_match": is_ex, "ex_timeout": is_timeout,
            "exact_match": is_em, "wall_s": round(wall_s, 3),
            "gen_timeout": timed_out, "gen_returncode": rc,
        })
        if (i + 1) % 10 == 0:
            print(f"  A3 {i + 1}/{len(examples)} EX={ex_correct} "
                  f"({ex_correct / (i + 1) * 100:.1f}%)", flush=True)
    n = len(examples)
    summary = {
        "path": ("A3_runtime_lora_llamacpp" if lora_path
                 else "A3_base_only_llamacpp"),
        "binary": str(binary), "gguf": str(gguf_path),
        "lora": str(lora_path) if lora_path else None,
        "eval_jsonl": str(subset_jsonl),
        "total_examples": n,
        "execution_accuracy": round(ex_correct / n * 100, 2) if n else 0.0,
        "exact_match": round(em_correct / n * 100, 2) if n else 0.0,
        "ex_correct": ex_correct, "em_correct": em_correct,
        "ex_timeouts": timeouts, "db_missing": db_missing,
        "gen_timeouts": sum(1 for r in results if r.get("gen_timeout")),
        "gen_errors": sum(1 for r in results
                          if r.get("gen_returncode") not in (0, -9)),
        "eval_time_sec": round(wall_total, 1),
        "e2e_ms_per_example": round(wall_total / n * 1000, 1) if n else None,
        "max_new_tokens": int(max_new_tokens), "ctx": int(ctx),
        "threads": int(threads), "stdin": "devnull",
        "decoding": "greedy (--temp 0 --seed 42); fixed token budget; "
                    "extract_sql splits at first ';' or ###",
        "energy_scope": "not sampled (CPU path)",
        "lora_bytes": (os.path.getsize(lora_path)
                       if lora_path and os.path.isfile(lora_path) else None),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "eval_results_subset300.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out / "eval_summary_subset300.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _cmd_subset(a):
    m = make_dev_subset(a.dev_jsonl, a.out, a.manifest, a.n, a.seed)
    print(json.dumps({k: v for k, v in m.items() if k != "indices"}, indent=2))
    return 0


def _cmd_a3_eval(a):
    summary = a3_eval_subset(a.binary, a.gguf, a.lora, a.subset, a.db_dir,
                             a.out_dir, a.max_new_tokens, a.ctx, a.threads)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_a1(a):
    payload = a1_exact_collapse(a.adapter_dir, a.model_dir, a.max_layers)
    Path(os.path.dirname(os.path.abspath(a.out))).mkdir(parents=True,
                                                       exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps({k: v for k, v in payload.items() if k != "per_layer"},
                     indent=2))
    return 0


def _cmd_a2(a):
    payload = merge_bf16_adapter(a.adapter_dir, a.base_model_id, a.out_dir)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_a1_merge(a):
    payload = a1_merge_bf16(a.adapter_dir, a.model_dir, a.out_dir)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_a4(a):
    from adapter_gap import load_adapter_matrices
    pairs = load_adapter_matrices(a.adapter_dir)
    _, stats = quantize_pairs(pairs, a.bits)
    stats["path"] = f"A4_adapter_quant_int{a.bits}"
    stats["adapter_dir"] = str(a.adapter_dir)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("subset")
    p.add_argument("--dev-jsonl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--n", type=int, default=SUBSET_N)
    p.add_argument("--seed", type=int, default=SUBSET_SEED)
    p.set_defaults(func=_cmd_subset)

    p = sub.add_parser("a1")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-layers", type=int, default=None)
    p.set_defaults(func=_cmd_a1)

    p = sub.add_parser("a2-merge")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--base-model-id", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_a2)

    p = sub.add_parser("a1-merge")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_a1_merge)

    p = sub.add_parser("a4-recon")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_a4)

    p = sub.add_parser("a3-eval")
    p.add_argument("--binary", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--lora", default=None)
    p.add_argument("--subset", required=True)
    p.add_argument("--db-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--threads", type=int, default=2)
    p.set_defaults(func=_cmd_a3_eval)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
