#!/usr/bin/env python3
"""Generate the paper's result tables from v2 artifacts (no GPU, no network).

The study writes machine-readable artifacts (selection.json, per-run
eval_summary_dev.json, benchmark_*.json, seed_aggregate.json,
stats_pair_best_qwen.json). This module turns them into the exact tables the
paper needs, with provenance (n, seeds, hardware, engine) carried into every
caption so a reader can tell measured from estimated.

Design
  * Every builder takes plain dicts and returns markdown, so it is unit-tested
    against synthetic artifacts before real ones exist.
  * Missing artifacts never crash the generator: the table is emitted with an
    explicit "PENDING" marker instead of an invented value. A paper table that
    silently omits a row is worse than one that says it is not ready.
  * Numbers are formatted from the artifact, never recomputed.
"""
import argparse
import json
import os
import statistics

PENDING = "PENDING"


def _fmt(v, nd=1, suffix=""):
    if v is None:
        return PENDING
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _pending_row(n_cols):
    return [PENDING] * n_cols


def table_rank_sweep(selection):
    """Table 1: rank sweep (all modules, lr 1e-4, seed 42).

    E72: a row whose measured checkpoint is not the best epoch (E64) is marked
    with a dagger and footnoted. B2 stage A re-evaluates each run from whatever
    adapter survived; for r4/r8 that is not the epoch the B1 curve reports, so
    showing the re-evaluation bare would contradict section 4.2 without a word.
    """
    rows = [r for r in selection.get("rows", []) if r.get("modules") == "all"]
    rows.sort(key=lambda r: r.get("rank", 0))
    headers = ["rank", "curve best EX", "Stage-A re-eval EX", "re-eval EM",
               "best epoch", "n", "run"]
    if not rows:
        return _table(headers, [_pending_row(len(headers))])
    body = []
    flagged = []
    for r in rows:
        mark = ""
        if r.get("matches_best_epoch") is False:
            mark = " †"
            flagged.append(r)
        body.append([f"r={r['rank']}" + mark,
                     _fmt(r.get("selection_score", r.get("val_ex")), 1, "%"),
                     _fmt(r.get("val_ex"), 1, "%"),
                     _fmt(r.get("val_em"), 1, "%"), r.get("best_epoch"),
                     r.get("n"), r.get("run")])
    table = _table(headers, body)
    table += ("\n\n_Selection basis is the B1 per-epoch curve best EX "
              "(`selection_score`, locked n=100 sample); the Stage-A column is "
              "the standalone re-evaluation of the surviving checkpoint "
              "(harness variance is visible where the two disagree). Rows "
              "measured on a substitute checkpoint are daggered below._")
    if flagged:
        names = ", ".join(f"`{r.get('run')}` ({r.get('checkpoint')})"
                          for r in flagged)
        table += ("\n\n_† measured on the newest surviving checkpoint, not the "
                  f"best epoch: {names}. The B1 per-epoch curve is the "
                  "selection evidence for those ranks._")
    return table


def table_rank_from_curves(curves):
    """Table 1 fallback: render the rank rows that B1 has actually produced.

    B2's selection.json does not exist until the whole sweep finishes, but the
    per-run curves do. Showing three completed ranks with their epochs is more
    honest than a bare PENDING cell, provided the caption says it is partial
    and selection-sample-only.
    """
    runs = (curves or {}).get("runs") or {}
    rows = []
    for label, r in runs.items():
        if r.get("modules") != "all" or r.get("rank") is None:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("rank", 0))
    if not rows:
        return _table(["rank", "epochs (val EX)", "best epoch", "best val EX",
                       "hours", "status"], [_pending_row(6)])
    body = []
    starred = False
    for r in rows:
        # E70: a lost epoch is recorded as None and must render as a visible
        # gap, not crash the generator and not be silently skipped.
        curve = ", ".join(
            (f"{v:.1f}" if isinstance(v, (int, float)) else "—")
            for v in (r.get("val_ex") or []))
        hours = _fmt(r.get("wall_time_hours"), 2)
        # E80: an estimate must not look like a measurement.
        if hours != PENDING and str(r.get("wall_time_hours_source", "")).startswith("estimated"):
            hours += "*"
            starred = True
        body.append([
            f"r={r['rank']}", curve or PENDING,
            r.get("best_epoch") if r.get("best_epoch") is not None else PENDING,
            _fmt(r.get("best_val_ex"), 1, "%"),
            hours,
            r.get("status", PENDING),
        ])
    table = _table(["rank", "epochs (val EX)", "best epoch", "best val EX",
                    "hours", "status"], body)
    if starred:
        table += ("\n\n_\\* wall-clock estimated: the run was interrupted and "
                  "resumed, so part of its training time was not recorded in "
                  "metrics.json._")
    return table


MODULE_SWEEP_ANCHOR_RANK = 4


def _curve_text(r):
    return ", ".join(
        (f"{v:.1f}" if isinstance(v, (int, float)) else "—")
        for v in (r.get("val_ex") or []))


def _hours_cell(r):
    """Hours, starred when the value is an estimate (E80/E83)."""
    hours = _fmt(r.get("wall_time_hours"), 2)
    if hours != PENDING and str(r.get("wall_time_hours_source", "")).startswith("estimated"):
        return hours + "*"
    return hours


def _hours_footnote(rows):
    if any(str(r.get("wall_time_hours_source", "")).startswith("estimated")
           for r in rows):
        return ("\n\n_\\* wall-clock estimated: part of this run's training time "
                "was not recorded in metrics.json (interrupted and resumed)._")
    return ""


def table_module_from_curves(curves):
    """Table 2 fallback from B1 curves while the selection pass has not run."""
    runs = (curves or {}).get("runs") or {}
    rows = [r for r in runs.values()
            if r.get("rank") == MODULE_SWEEP_ANCHOR_RANK
            and str(r.get("lr")) == "1e-4"
            and r.get("modules") in ("all", "attn", "mlp")]
    order = {"all": 0, "attn": 1, "mlp": 2}
    rows.sort(key=lambda r: order.get(r.get("modules"), 9))
    headers = ["target modules", "epochs (val EX)", "best epoch",
               "best val EX", "hours", "status"]
    if not rows:
        return _table(headers, [_pending_row(len(headers))])
    body = [[r.get("modules"), _curve_text(r),
             r.get("best_epoch") if r.get("best_epoch") is not None else PENDING,
             _fmt(r.get("best_val_ex"), 1, "%"),
             _hours_cell(r),
             r.get("status", PENDING)] for r in rows]
    return _table(headers, body) + _hours_footnote(rows)


def table_lr_from_curves(curves):
    """Table 3 fallback from B1 curves while the selection pass has not run."""
    runs = (curves or {}).get("runs") or {}
    rows = [r for r in runs.values()
            if r.get("modules") == "attn"
            and r.get("rank") == MODULE_SWEEP_ANCHOR_RANK]

    def key(r):
        try:
            return float(r.get("lr"))
        except (TypeError, ValueError):
            return 9.9
    rows.sort(key=key)
    headers = ["learning rate", "epochs (val EX)", "best epoch",
               "best val EX", "status"]
    if not rows:
        return _table(headers, [_pending_row(len(headers))])
    body = [[str(r.get("lr")), _curve_text(r),
             r.get("best_epoch") if r.get("best_epoch") is not None else PENDING,
             _fmt(r.get("best_val_ex"), 1, "%"),
             r.get("status", PENDING)] for r in rows]
    return _table(headers, body) + _hours_footnote(rows)


def _dagger_note(rows):
    """Footnote for rows measured on a non-best-epoch checkpoint (E72/E75)."""
    flagged = [r for r in rows if r.get("matches_best_epoch") is False]
    if not flagged:
        return ""
    names = ", ".join(f"`{r.get('run')}` ({r.get('checkpoint')})"
                      for r in flagged)
    return ("\n\n_† measured on the newest surviving checkpoint, not the best "
            f"epoch: {names}. The B1 per-epoch curve is the selection evidence "
            "for those runs._")


def table_module_sweep(selection):
    """Table 2: target-module ablation, anchored at rank 4 (lr 1e-4).

    The anchor is fixed at 4 by design, not by whoever wins the rank sweep.
    The module contrast is one-factor-at-a-time: r4/all vs r4/attn vs r4/mlp
    differ only in which modules are adapted. Filtering by the *selected* rank
    instead made this table empty whenever r8/r16/r32 won, and moving the
    anchor to the winner would confound rank with module choice (and break the
    economy by which r4/attn also serves as the LR sweep's 1e-4 baseline).

    Rows for other ranks are left out; the selected configuration is Table 1's
    business, and the caption says which rank this ablation holds.
    """
    rows = [r for r in selection.get("rows", [])
            if r.get("lr") == "1e-4"
            and r.get("modules") in ("all", "attn", "mlp")
            and r.get("rank") == MODULE_SWEEP_ANCHOR_RANK]
    order = {"all": 0, "attn": 1, "mlp": 2}
    rows.sort(key=lambda r: order.get(r.get("modules"), 9))
    headers = ["target modules", "rank", "curve best EX", "Stage-A re-eval EX",
               "re-eval EM", "best epoch", "n", "run"]
    if not rows:
        return _table(headers, [_pending_row(len(headers))])
    body = [[r.get("modules") + (" †" if r.get("matches_best_epoch") is False else ""),
             f"r={r.get('rank')}",
             _fmt(r.get("selection_score", r.get("val_ex")), 1, "%"),
             _fmt(r.get("val_ex"), 1, "%"),
             _fmt(r.get("val_em"), 1, "%"), r.get("best_epoch"), r.get("n"),
             r.get("run")]
            for r in rows]
    return _table(headers, body) + _dagger_note(rows)


def table_lr_sweep(selection):
    """Table 3: learning-rate sweep at the r4-attn anchor.

    Same reasoning as the module table: the LR contrast is one-factor-at-a-time
    at one (rank, modules) point. That point is r4/attn because it is also the
    module ablation's "attn" row, so one run serves both comparisons.
    """
    rows = [r for r in selection.get("rows", [])
            if r.get("modules") == "attn"
            and r.get("rank") == MODULE_SWEEP_ANCHOR_RANK]

    def key(r):
        try:
            return float(r.get("lr"))
        except (TypeError, ValueError):
            return 9.9
    rows.sort(key=key)
    headers = ["learning rate", "curve best EX", "Stage-A re-eval EX",
               "re-eval EM", "best epoch", "n"]
    if not rows:
        return _table(headers, [_pending_row(len(headers))])
    body = [[_fmt(r.get("lr")) + (" †" if r.get("matches_best_epoch") is False else ""),
             _fmt(r.get("selection_score", r.get("val_ex")), 1, "%"),
             _fmt(r.get("val_ex"), 1, "%"),
             _fmt(r.get("val_em"), 1, "%"), r.get("best_epoch"), r.get("n")]
            for r in rows]
    return _table(headers, body) + _dagger_note(rows)


def table_finalists(aggregate):
    """Table 4: full-dev (n=1034) finalists, mean +/- s.d. over seeds."""
    if not aggregate:
        return _table(["model", "full-dev EX", "full-dev EM", "seeds"],
                      [["BitNet b1.58 (LoRA)", PENDING, PENDING, PENDING],
                       ["Qwen2.5-3B NF4 (LoRA)", PENDING, PENDING, PENDING]])
    body = []
    for model in ("bitnet", "qwen_4bit"):
        m = aggregate.get(model) or {}
        ex = m.get("execution_accuracy", {})
        em = m.get("exact_match", {})
        body.append([
            "BitNet b1.58 (LoRA)" if model == "bitnet" else "Qwen2.5-3B NF4 (LoRA)",
            f"{_fmt(ex.get('mean'), 1)} ± {_fmt(ex.get('std'), 1)} %",
            f"{_fmt(em.get('mean'), 1)} ± {_fmt(em.get('std'), 1)} %",
            ex.get("n", PENDING),
        ])
    return _table(["model", "full-dev EX", "full-dev EM", "seeds"], body)


def _p_fmt(v):
    """Bootstrap/randomization p-value; 10k resamples cannot support p=0."""
    if isinstance(v, (int, float)) and v < 1e-4:
        return "<1e-4"
    return _fmt(v, 4)


def table_significance(pair, pairs_all=None, a3_pair=None, a3_base_pair=None):
    """Table 5: paired tests on the same 1034 dev examples (plus A3 subset)."""
    header = ["comparison", "Δ EX", "95% CI", "bootstrap p",
              "randomization p"]
    if not pair and not pairs_all and not a3_pair and not a3_base_pair:
        return _table(header, [["BitNet vs Qwen (paired)", PENDING,
                                PENDING, PENDING, PENDING]])
    rows = []
    if pair:
        b = pair.get("bootstrap", {})
        r = pair.get("randomization", {})
        delta = b.get("delta")
        lo, hi = b.get("ci_low"), b.get("ci_high")
        ci = (f"[{_fmt(lo * 100 if isinstance(lo, float) else None, 2, ' pp')}, "
              f"{_fmt(hi * 100 if isinstance(hi, float) else None, 2, ' pp')}]"
              if lo is not None and hi is not None else PENDING)
        rows.append(["BitNet vs Qwen (seed 42 pair)",
                     _fmt(delta * 100 if isinstance(delta, float) else None,
                          2, " pp"), ci, _p_fmt(b.get("p_value")),
                     _p_fmt(r.get("p_value"))])
    if pairs_all:
        h = pairs_all.get("hierarchical") or {}
        delta = h.get("delta")
        lo, hi = h.get("ci_low"), h.get("ci_high")
        ci = (f"[{_fmt(lo * 100 if isinstance(lo, float) else None, 2, ' pp')}, "
              f"{_fmt(hi * 100 if isinstance(hi, float) else None, 2, ' pp')}]"
              if lo is not None and hi is not None else PENDING)
        rows.append(["All seeds (hierarchical bootstrap, 3 pairs)",
                     _fmt(delta * 100 if isinstance(delta, float) else None,
                          2, " pp"), ci, _p_fmt(h.get("p_value")),
                     "per-seed all <1e-4" if pairs_all.get("per_seed")
                     and all((p.get("randomization") or {}).get("p_value", 1) < 1e-4
                             for p in pairs_all["per_seed"]) else "see artifact"])
    if a3_pair:
        d = a3_pair.get("a3_vs_hf_finalist") or {}
        b = d.get("bootstrap") or {}
        r = d.get("randomization") or {}
        delta = b.get("delta")
        lo, hi = b.get("ci_low"), b.get("ci_high")
        ci = (f"[{_fmt(lo * 100 if isinstance(lo, float) else None, 2, ' pp')}, "
              f"{_fmt(hi * 100 if isinstance(hi, float) else None, 2, ' pp')}]"
              if lo is not None and hi is not None else PENDING)
        rows.append(["A3 TQ2_0 vs HF finalist (300 subset, cross-runtime †)",
                     ("+" if isinstance(delta, float) and delta > 0 else "")
                     + _fmt(delta * 100 if isinstance(delta, float) else None,
                            2, " pp"), ci,
                     _p_fmt(b.get("p_value")),
                     _p_fmt(r.get("p_value"))])
    if a3_base_pair:
        d = a3_base_pair.get("a3_lora_vs_base") or {}
        b = d.get("bootstrap") or {}
        r = d.get("randomization") or {}
        delta = b.get("delta")
        lo, hi = b.get("ci_low"), b.get("ci_high")
        ci = (f"[{_fmt(lo * 100 if isinstance(lo, float) else None, 2, ' pp')}, "
              f"{_fmt(hi * 100 if isinstance(hi, float) else None, 2, ' pp')}]"
              if lo is not None and hi is not None else PENDING)
        rows.append(["A3 LoRA vs TQ2_0 base (same runtime, 300 subset)",
                     ("+" if isinstance(delta, float) and delta > 0 else "")
                     + _fmt(delta * 100 if isinstance(delta, float) else None,
                            2, " pp"), ci,
                     _p_fmt(b.get("p_value")),
                     _p_fmt(r.get("p_value"))])
    table = _table(header, rows)
    if a3_pair or a3_base_pair:
        notes = []
        if a3_base_pair:
            notes.append(
                "A3 LoRA vs base is a same-runtime paired comparison on the "
                "identical 300 rows (qvac TQ2_0 CPU, patched ReLU² FFN), "
                "isolating the adapter effect from the engine; base zero-shot "
                "raw outputs are markdown-fenced (300/300) so scores use "
                "fence-aware extraction (A3 LoRA emits bare SQL, 0/300 fenced, "
                "unchanged; strict-parser base is 9.7%, sensitivity in artifact).")
        if a3_pair:
            notes.append(
                "† Cross-runtime descriptive comparison (qvac TQ2_0 CPU vs HF "
                "AutoBitLinear on the same 300 rows)"
                + ("" if a3_base_pair else "; no base-only TQ2_0 control, so "
                   "not an adapter-superiority claim") + ".")
        table += "\n\n_" + " ".join(notes) + "_"
    return table


def _short_layer(key):
    """'...model.layers.9.self_attn.q_proj' -> 'L9.q_proj'."""
    parts = str(key).split(".")
    if "layers" in parts:
        i = parts.index("layers")
        if i + 1 < len(parts):
            return f"L{parts[i + 1]}.{parts[-1]}"
    return parts[-1]


def table_engine_matrix(benchmarks):
    """Table 6: engine matrix (HF fine-tuned checkpoints; CPU TQ2_0 base ± LoRA)."""
    rows = []
    valid_notes = []
    for path, data in sorted(benchmarks.items()):
        s = (data or {}).get("summary", {})
        mem = (s.get("peak_memory_gb") or {}).get("mean")
        cpu = bool(str(path).startswith("llamacpp")
                   or str(s.get("energy_scope", "")).startswith("not sampled"))
        mem_s = ("n/a (CPU)" if (str(path).startswith("llamacpp") or mem == 0)
                 else _fmt(mem, 2, " GB"))
        # Contribution E: CPU energy is unavailable by construction, not a
        # missing artifact, so render n/a rather than PENDING; GPU null stays
        # PENDING/visible until measured.
        j_s = "n/a (CPU)" if cpu else _fmt(s.get("j_per_prompt"), 2, " J")
        tj_s = "n/a (CPU)" if cpu else _fmt(s.get("tokens_per_joule"), 3)
        ttft_val = (s.get("first_token_latency_ms") or {}).get("mean")
        prefill_val = (s.get("prefill_tok_s") or {}).get("mean")
        n_cell = s.get("num_examples", PENDING)
        per_example = (data or {}).get("per_example") or []
        if str(path).startswith("llamacpp") and per_example:
            good = [r for r in per_example
                    if float(r.get("input_tokens") or 0) > 0
                    and float(r.get("ttft_ms") or 0) > 0
                    and float(r.get("prefill_tok_s") or 0) > 0]
            if good:
                ttft_val = statistics.mean(float(r["ttft_ms"]) for r in good)
                prefill_val = statistics.mean(
                    float(r["prefill_tok_s"]) for r in good)
                n_cell = (f"{s.get('num_examples', len(per_example))} "
                          f"({len(good)} valid TTFT)")
                valid_notes.append(f"{path}: {len(good)}/{len(per_example)}")
        rows.append([
            path,
            s.get("model_type", PENDING),
            _fmt((s.get("decode_tok_s") or {}).get("mean"), 1),
            _fmt(prefill_val, 1),
            _fmt(ttft_val, 0, " ms"),
            mem_s,
            j_s,
            tj_s,
            n_cell,
        ])
    header = ["path", "model", "decode tok/s", "prefill tok/s", "TTFT",
              "peak mem", "J/prompt", "tok/J", "n"]
    if not rows:
        return _table(header, [[PENDING] * len(header)])
    table = _table(header, rows)
    if valid_notes:
        table += ("\n\n_llama.cpp TTFT/prefill means exclude rows where the "
                  "prompt perf line was missing (zero prompt tokens/TTFT); "
                  "valid rows: " + ", ".join(valid_notes) + ". Decode means "
                  "use all rows._")
    return table


def table_adapter_gap(gap):
    """Table 7: adapter-kernel gap (Contribution A).

    Handles the current Phase-2 payload, which is one dict describing a single
    adapter (gamma, rounding fraction, per-layer survival), as well as the older
    list-of-paths shape. Iterating a dict here used to raise AttributeError the
    first time Phase-2 wrote its artifact.
    """
    if isinstance(gap, dict) and ("adapter_survival" in gap or "gamma" in gap):
        s = gap.get("adapter_survival") or {}
        lay = s.get("per_layer") or {}
        n = s.get("n_layers")
        collapsing = s.get("layers_collapsing")
        summary = _table(["quantity", "value"], [
            ["adapter", gap.get("adapter_dir", PENDING)],
            ["scaling (alpha/r)", _fmt(gap.get("scaling"), 3)],
            ["gamma (ternary scale)", _fmt(gap.get("gamma"), 5)],
            ["rounding fraction (|ΔW| < γ/2)",
             _fmt(gap.get("rounding_fraction"), 4)],
            ["layers collapsing",
             f"{collapsing}/{n}" if n else PENDING],
            ["margin min (max|ΔW| / (γ/2))", _fmt(s.get("min_margin"), 4)],
            ["margin max (max|ΔW| / (γ/2))", _fmt(s.get("max_margin"), 4)],
            ["mean ||ΔW||", _fmt(gap.get("mean_delta_norm"), 6)],
        ])
        if not lay:
            return summary
        worst = sorted(lay.items(), key=lambda kv: kv[1].get("margin", 0))[:5]
        rows = [[_short_layer(k),
                 _fmt(v.get("gamma"), 4), _fmt(v.get("max_abs_delta"), 5),
                 _fmt(v.get("margin"), 4)] for k, v in worst]
        return summary + "\n" + _table(
            ["layer (lowest margins)", "gamma", "max|ΔW|", "margin"], rows)

    if not gap:
        return _table(["path", "format", "EX", "decode tok/s", "peak mem"],
                      [["A1 naive ternary merge", PENDING, PENDING, PENDING, PENDING],
                       ["A2 dequant-merge-recast", PENDING, PENDING, PENDING, PENDING],
                       ["A3 runtime LoRA", PENDING, PENDING, PENDING, PENDING],
                       ["A4 adapter quantization", PENDING, PENDING, PENDING, PENDING]])
    body = [[g.get("path", PENDING), g.get("format", PENDING),
             _fmt(g.get("ex"), 1, "%"), _fmt(g.get("decode_tok_s"), 1),
             _fmt(g.get("peak_mem_gb"), 2, " GB")] for g in gap]
    return _table(["path", "format", "EX", "decode tok/s", "peak mem"], body)


def _escape_row(key, d, finalist_ex):
    """One escape-path table row from a stage_escape path payload."""
    d = d or {}
    ex_suffix = ""
    delta_override = None
    if key.startswith("A1b"):
        s = d.get("subset_summary") or {}
        ex = s.get("execution_accuracy",
                   (d.get("subset_ex") or {}).get("execution_accuracy"))
        fmt = "ternary grid (analytic)"
        elig = "yes (derived)"
        bytes_s = "base GGUF"
        ms = "n/a (derived)"
        mem = "n/a (derived)"
        ex_suffix = " †derived"
        delta_override = "—"
        note = ("analytic endpoint, not a measured run: "
                f"0 symbol flips ({d.get('changed_entries', 0)} changed "
                "entries; margin<1) means merged model equals base by "
                "construction; EX = fence-aware zero-shot base on same 300 rows"
                + (f" (strict parser {_fmt(d.get('zero_shot_strict_subset_ex'), 1, '%')})"
                   if isinstance(d.get("zero_shot_strict_subset_ex"), (int, float))
                   else ""))
    elif key.startswith("A1"):
        s = d.get("subset_summary") or {}
        ex = s.get("execution_accuracy",
                   (d.get("subset_ex") or {}).get("execution_accuracy"))
        fmt = "ternary"
        elig = "yes (base only)" if d.get("exact_collapse") else "yes (merged)"
        n_layers = d.get("n_layers")
        eq = d.get("layers_equal_base")
        changed = d.get("changed_entries")
        frac = d.get("changed_fraction")
        if d.get("exact_collapse"):
            note = ("exact collapse: merged == base"
                    + (f" ({eq}/{n_layers} layers, {changed} changed entries)"
                       if n_layers is not None else ""))
        else:
            note = (f"not exact: {changed}/{d.get('total_entries')} entries "
                    f"changed ({_fmt((frac or 0) * 100, 2, '%')}); empirical "
                    "merged-model eval (corrected online WeightQuant scale)")
        mb = d.get("merged_bytes") or (d.get("merge") or {}).get("merged_bytes")
        bytes_s = (_fmt(mb / 1e6 if isinstance(mb, (int, float)) else None,
                        1, " MB") if mb else
                   ("base GGUF" if d.get("exact_collapse") else PENDING))
        t = s.get("eval_time_sec")
        tot = s.get("total_examples")
        ms = _fmt(t / tot * 1000 if t and tot else None, 1, " ms")
        mem = _fmt(s.get("peak_gpu_mem_gb"), 2, " GB") if s else PENDING
    elif key.startswith("A2"):
        s = d.get("subset_summary") or {}
        ex = s.get("execution_accuracy")
        fmt = "BF16"
        elig = "no"
        mb = d.get("merged_bytes")
        bytes_s = _fmt(mb / 1e6 if isinstance(mb, (int, float)) else None, 1, " MB")
        t = s.get("eval_time_sec")
        tot = s.get("total_examples")
        ms = _fmt(t / tot * 1000 if t and tot else None, 1, " ms")
        mem = _fmt(s.get("peak_gpu_mem_gb"), 2, " GB")
        note = "adapter merged into BF16 weights"
    elif key.startswith("A3_base"):
        s = d.get("subset_summary") or {}
        ex = (d.get("subset_ex") or {}).get("execution_accuracy",
                                             s.get("execution_accuracy"))
        fmt = "TQ2_0 base (no adapter)"
        elig = "yes (base only)"
        gb = d.get("gguf_bytes")
        bytes_s = (_fmt(gb / 1e6 if isinstance(gb, (int, float)) else None,
                        1, " MB") if isinstance(gb, (int, float)) else "base GGUF")
        ms = _fmt(d.get("e2e_ms_per_example"), 1, " ms")
        mem = "n/a (CPU)"
        delta_override = "—"
        strict_ex = d.get("strict_execution_accuracy")
        note = ("base-only control for A3 on identical qvac TQ2_0 CPU "
                "runtime/binary/GGUF, patched ReLU² FFN; same 300 rows without "
                "adapter; "
                + (f"strict parser {_fmt(strict_ex, 1, '%')} because raw "
                   "outputs are fenced; " if isinstance(strict_ex, (int, float))
                   else "")
                + "fence-aware EX shown; paired A3 LoRA vs base in Table 5")
    elif key.startswith("A3"):
        if d.get("available") is False:
            return ["A3 runtime LoRA (TQ2_0 llama.cpp)", "TQ2_0+LoRA",
                    "unavailable", PENDING, PENDING, PENDING, PENDING, "yes",
                    str(d.get("reason", "not verified"))[:60]]
        s = d.get("subset_summary") or {}
        ex = (d.get("subset_ex") or {}).get("execution_accuracy",
                                             s.get("execution_accuracy"))
        fmt = "TQ2_0 + LoRA GGUF"
        elig = "yes"
        bytes_s = _fmt(d.get("lora_bytes"), 0, " B")
        ms = _fmt(d.get("e2e_ms_per_example"), 1, " ms")
        mem = "n/a (CPU)"
        delta_override = "n/r †"
        note = ("runtime adapter on optimized ternary base; cross-runtime "
                "vs HF finalist (different activation quantization/stopping); "
                "e2e includes per-process start/model load; see Table 6")
    else:  # A4
        s = d.get("subset_summary") or {}
        ex = s.get("execution_accuracy")
        bits = d.get("bits")
        if bits is None:
            digits = "".join(ch for ch in key.rsplit("int", 1)[-1] if ch.isdigit())
            bits = digits or "?"
        fmt = f"HF fake-quant int{bits} adapter"
        elig = "no (HF only)"
        qb = d.get("quantized_bytes")
        bytes_s = _fmt(qb / 1e6 if isinstance(qb, (int, float)) else None, 1, " MB")
        t = s.get("eval_time_sec")
        tot = s.get("total_examples")
        ms = _fmt(t / tot * 1000 if t and tot else None, 1, " ms")
        mem = _fmt(s.get("peak_gpu_mem_gb"), 2, " GB")
        note = (f"HF fake-quantized adapter (not TQ2_0 runtime); relative "
                f"error {_fmt(d.get('relative_error'), 4)}; bytes = theoretical "
                "packed size")
    delta = (ex - finalist_ex) if (isinstance(ex, (int, float))
                                   and isinstance(finalist_ex, (int, float))) else None
    ex_s = _fmt(ex, 1, "%") + ex_suffix
    delta_s = delta_override if delta_override is not None else _fmt(delta, 1, " pp")
    return [key, fmt, ex_s, delta_s, bytes_s, ms, mem, elig, note]


def table_escape_paths(escape):
    """Table 9: A1-A4 deployment escape paths on the n=300 seed-locked subset."""
    header = ["path", "format", "EX (n=300)", "Δ vs finalist", "artifact bytes",
              "e2e ms/ex", "peak mem", "TQ2_0 eligible", "notes"]
    if not escape or not isinstance(escape, dict) or not escape.get("paths"):
        return _table(header, [[PENDING] * len(header)])
    paths = escape.get("paths") or {}
    ref = (escape.get("finalist_reference") or {}).get("subset_ex") or {}
    finalist_ex = ref.get("execution_accuracy")
    order = ["A1_naive_ternary_merge", "A1b_ternary_grid_merge",
             "A2_dequant_merge_bf16", "A3_runtime_lora_llamacpp",
             "A3_base_only_llamacpp",
             "A4_adapter_quant_int8", "A4_adapter_quant_int4"]
    keys = [k for k in order if k in paths] + [
        k for k in sorted(paths) if k not in order]
    rows = [_escape_row(k, paths[k], finalist_ex) for k in keys]
    sub = escape.get("subset") or {}
    a1 = paths.get("A1_naive_ternary_merge") or {}
    a1b = paths.get("A1b_ternary_grid_merge") or {}
    if a1 and a1b:
        a1_note = ("A1 latent merge is not bit-exact for this finalist "
                   "(empirical merged-model row); A1b merges into the "
                   "dequantized ternary grid with 0 flips and equals the "
                   "zero-shot base")
    elif a1:
        a1_note = ("A1 is exact by construction" if a1.get("exact_collapse")
                   else "A1 is not bit-exact for this finalist (empirical "
                        "merged-model row)")
    else:
        a1_note = "A1 is reported as exact only when proven"
    has_base = "A3_base_only_llamacpp" in paths
    a3_cap = (
        "A3 and A3-base were measured on the same qvac TQ2_0 CPU runtime "
        "(patched ReLU² FFN, same binary/GGUF/prompts) so the paired A3 LoRA "
        "vs base test in Table 5 isolates the adapter effect from the engine. "
        "Base-only and zero-shot rows use fence-aware extraction (qvac base "
        "raw 300/300 fenced: strict 9.7% vs 25.3% fence-aware; A3 LoRA and "
        "other fine-tuned rows emit bare SQL, 0 fences, unchanged). The Δ vs "
        "HF finalist remains cross-runtime (different activation "
        "quantization/stopping) and descriptive."
        if has_base else
        "A3 is cross-runtime (qvac TQ2_0 CPU, patched ReLU² FFN, different "
        "activation quantization/stopping) so its Δ is descriptive and not an "
        "adapter effect; no base-only TQ2_0 control on the 300 rows was run.")
    cap = (f"\n\n_Subset: {sub.get('n', '?')} Spider dev examples, seed "
           f"{sub.get('seed', '?')} (manifest sha256 "
           f"{str(sub.get('subset_sha256', '?'))[:12]}…). Finalist subset EX: "
           f"{_fmt(finalist_ex, 1, '%')}. {a1_note}. {a3_cap} A4 is "
           "HF fake-quantization, not a TQ2_0 runtime measurement._")
    return _table(header, rows) + cap


PROVENANCE = (
    "Provenance: sweep tables are selection evidence on the locked 100-example "
    "validation sample (single seed, n=100); finalist tables are full Spider dev "
    "(n=1034) with 3 seeds {42,123,456}; significance is a paired bootstrap over "
    "examples with approximate randomization as a robustness check. Escape-path "
    "Table 9 uses a seed-42 300-example Spider dev subset. Hardware: "
    "1x NVIDIA L4 (llama.cpp TQ2_0 is CPU-only; no NVML energy on that path). "
    "Difficulty strata in any accompanying table are heuristic "
    "(this Spider release ships no gold labels)."
)


def _load(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001 - a corrupt artifact must not crash tables
        return None


def table_zero_shot(results_dir):
    """Table 8: zero-shot full-dev baselines (Stage C, no adapters).

    Stage C writes results/b2/zero_shot_<model>/eval_summary_dev.json.
    BitNet base outputs are markdown-fenced, so when the post-hoc fence-aware
    rescore artifact exists we show both strict and fence-aware columns;
    fine-tuned/Qwen outputs have zero fences and are unaffected.
    """
    zs_rob = _load(os.path.join(str(results_dir), "b2",
                               "zero_shot_bitnet_robust_rescore.json"))
    rows = []
    if zs_rob:
        header = ["model (no adapters)", "full-dev EX (strict)",
                  "full-dev EX (fence-aware)", "full-dev EM (fence-aware)", "n"]
    else:
        header = ["model (no adapters)", "full-dev EX", "EM", "n"]
    for mt, label in (("bitnet", "BitNet b1.58-2B (base)"),
                      ("qwen_4bit", "Qwen2.5-3B 4-bit (base)")):
        p = os.path.join(str(results_dir), "b2", f"zero_shot_{mt}",
                         "eval_summary_dev.json")
        d = _load(p)
        if d:
            if zs_rob:
                rob_ex = d.get("execution_accuracy")
                rob_em = d.get("exact_match")
                if mt == "bitnet":
                    rob_ex = zs_rob.get("robust_execution_accuracy", rob_ex)
                    rob_em = zs_rob.get("robust_exact_match", rob_em)
                rows.append([label, _fmt(d.get("execution_accuracy"), 1, "%"),
                             _fmt(rob_ex, 1, "%"), _fmt(rob_em, 1, "%"),
                             d.get("total_examples")])
            else:
                rows.append([label, _fmt(d.get("execution_accuracy"), 1, "%"),
                             _fmt(d.get("exact_match"), 1, "%"),
                             d.get("total_examples")])
        else:
            rows.append([label] + [PENDING] * (len(header) - 1))
    table = _table(header, rows)
    if zs_rob:
        sub = zs_rob.get("subset300") or {}
        table += ("\n\n_BitNet base generations are markdown-fenced "
                  f"({zs_rob.get('changed_predictions')} strict/fence-aware SQL "
                  "extractions differ; 1023/1034 rows contain fences): strict "
                  f"{_fmt(zs_rob.get('strict_execution_accuracy'), 2, '%')} EX "
                  f"-> fence-aware {_fmt(zs_rob.get('robust_execution_accuracy'), 2, '%')} EX "
                  f"(EM {_fmt(zs_rob.get('strict_exact_match'), 2, '%')} -> "
                  f"{_fmt(zs_rob.get('robust_exact_match'), 2, '%')}). On the "
                  f"300-row subset: strict {sub.get('strict_ex')}/300 -> "
                  f"fence-aware {sub.get('robust_ex')}/300. Qwen base has 0 "
                  "fences and is unchanged; all finalist outputs have 0 fences._")
    return table


def build_all(results_dir):
    sel = _load(os.path.join(results_dir, "selection.json")) or {"rows": []}
    curves = _load(os.path.join(results_dir, "b1_running_curves.json"))
    agg = _load(os.path.join(results_dir, "b2", "seed_aggregate.json"))
    pair = _load(os.path.join(results_dir, "b2", "stats_pair_best_qwen.json"))
    pairs_all = _load(os.path.join(results_dir, "b2", "stats_pairs_all.json"))
    a3_pair = _load(os.path.join(results_dir, "escape_a3",
                                 "paired_a3_vs_finalist.json"))
    a3_base_pair = _load(os.path.join(results_dir, "escape_a3_base",
                                      "paired_a3_vs_base.json"))
    a3_base_strict = _load(os.path.join(results_dir, "escape_a3_base",
                                        "eval_summary_subset300.json"))
    a3_base_robust = _load(os.path.join(results_dir, "escape_a3_base",
                                        "eval_summary_subset300_robust.json"))
    a3_base_manifest = _load(os.path.join(results_dir, "escape_a3_base",
                                          "control_manifest.json"))
    zs_rob = _load(os.path.join(results_dir, "b2",
                                "zero_shot_bitnet_robust_rescore.json"))
    escape = _load(os.path.join(results_dir, "escape_paths.json"))
    a1b = _load(os.path.join(results_dir, "escape_a1b_ternary_grid.json"))
    if escape and a1b:
        a1b = dict(a1b)
        if zs_rob:
            sub = zs_rob.get("subset300") or {}
            if sub.get("n"):
                sx = dict(a1b.get("subset_ex") or {})
                sx["execution_accuracy"] = round(
                    sub["robust_ex"] / sub["n"] * 100, 2)
                sx["exact_match"] = round(
                    sub["robust_em"] / sub["n"] * 100, 2)
                a1b["subset_ex"] = sx
                a1b["zero_shot_strict_subset_ex"] = round(
                    sub.get("strict_ex", 0) / sub["n"] * 100, 2)
                a1b["zero_shot_strict_subset_em"] = round(
                    sub.get("strict_em", 0) / sub["n"] * 100, 2)
        escape.setdefault("paths", {})["A1b_ternary_grid_merge"] = a1b
    if escape and (a3_base_robust or a3_base_strict):
        strict_s = a3_base_strict or {}
        rob_s = a3_base_robust or {}
        ex = rob_s.get("robust_execution_accuracy",
                       strict_s.get("execution_accuracy"))
        em = rob_s.get("robust_exact_match", strict_s.get("exact_match"))
        bp = {
            "subset_ex": {"execution_accuracy": ex, "exact_match": em},
            "subset_summary": {
                "execution_accuracy": ex,
                "eval_time_sec": strict_s.get("eval_time_sec"),
                "total_examples": strict_s.get("total_examples",
                                               rob_s.get("total_examples")),
            },
            "e2e_ms_per_example": strict_s.get("e2e_ms_per_example"),
            "gguf_bytes": (a3_base_manifest or {}).get("gguf_bytes"),
            "strict_execution_accuracy": rob_s.get(
                "strict_execution_accuracy", strict_s.get("execution_accuracy")),
            "strict_ex_correct": rob_s.get("strict_ex_correct",
                                           strict_s.get("ex_correct")),
            "robust_ex_correct": rob_s.get("robust_ex_correct"),
        }
        escape.setdefault("paths", {})["A3_base_only_llamacpp"] = bp
    bench = {}
    for name in sorted(os.listdir(results_dir)) if os.path.isdir(results_dir) else []:
        if name.endswith("_silu_bug.json"):
            continue  # E108 provenance copy of the pre-patch TQ2_0 benchmark
        if name.startswith("benchmark_") and name.endswith(".json"):
            bench[name[len("benchmark_"):-len(".json")]] = _load(
                os.path.join(results_dir, name))
    # E81: Phase-2 writes a per-adapter gap file when an adapter other than the
    # one already measured is benchmarked; prefer the selected run's file.
    gap = None
    best_run = (sel.get("best") or {}).get("run")
    if best_run:
        gap = _load(os.path.join(results_dir, f"adapter_gap_{best_run}.json"))
    if gap is None:
        gap = _load(os.path.join(results_dir, "adapter_gap.json"))

    return {
        "table1_rank.md": ("## Table 1 - LoRA rank sweep (all modules, lr 1e-4, seed 42)\n\n"
                           + (table_rank_sweep(sel)
                              + "\n\n_val EX is the standalone B2 Stage-A re-evaluation "
                                "(n=100). The selection decision uses `selection_score` — "
                                "the B1 per-epoch curve best EX — so where the two harnesses "
                                "disagree (r16 55.0 re-eval vs 50.0 curve; r32 49.0 vs 52.0) "
                                "the curve is the selection basis and the winner here (r32) "
                                "follows it._"
                              if sel.get("rows")
                              else table_rank_from_curves(curves)
                              + "\n\n_Partial: built from `b1_running_curves.json` "
                                "because the sweep is still running; the selection "
                                "table supersedes this once B2 stage B runs._")),
        "table2_modules.md": ("## Table 2 - Target-module ablation at rank 4 "
                              "(lr 1e-4, seed 42)\n\n"
                              + (table_module_sweep(sel) if sel.get("rows") else
                                 table_module_from_curves(curves)
                                 + "\n\n_Partial: built from "
                                   "`b1_running_curves.json` while the sweep "
                                   "runs; the selection table supersedes it._")
                              + "\n\n_Anchor: r=4 by design, so modules vary one "
                                "at a time. The selected configuration is "
                                "Table 1's result, not this table's._"),
        "table3_lr.md": ("## Table 3 - Learning-rate sweep (r4-attn, seed 42)\n\n"
                         + (table_lr_sweep(sel) if any(
                             r.get("modules") == "attn"
                             and r.get("rank") == MODULE_SWEEP_ANCHOR_RANK
                             for r in sel.get("rows", [])) else
                            table_lr_from_curves(curves)
                            + "\n\n_Partial: built from `b1_running_curves.json` "
                              "while the sweep runs; the selection table "
                              "supersedes it._")),
        "table4_finalists.md": ("## Table 4 — Finalists on full Spider dev (n=1034)\n\n"
                                + table_finalists(agg)),
        "table5_significance.md": ("## Table 5 — Paired significance tests\n\n"
                                   + table_significance(pair, pairs_all, a3_pair,
                                                        a3_base_pair)),
        "table6_engines.md": ("## Table 6 — Engine matrix (HF fine-tuned "
                              "checkpoints; llama.cpp TQ2_0 base ± runtime "
                              "LoRA)\n\n"
                              + table_engine_matrix(bench)
                              + "\n\n_Note: `llamacpp_bitnet` and "
                                "`llamacpp_bitnet_lora` are CPU-only TQ2_0 "
                                "paths (base GGUF and base + runtime LoRA GGUF "
                                "respectively). "
                                "llama.cpp rows use greedy decoding (`--temp 0 "
                                "--seed 42`) and fixed-length generation without "
                                "SQL stop strings, so their e2e latency is not "
                                "task latency; CPU peak memory is not measured "
                                "(n/a). NVML energy is sampled only for GPU/HF "
                                "paths and includes warmup prompts (and compile "
                                "warmup for torch.compile); CPU energy is "
                                "recorded as not sampled._"),
        "table7_adapter_gap.md": ("## Table 7 - Adapter-kernel gap\n\n"
                                  + table_adapter_gap(gap)),
        "table8_zero_shot.md": ("## Table 8 - Zero-shot baselines (full Spider dev)\n\n"
                                + table_zero_shot(results_dir)),
        "table9_escape_paths.md": ("## Table 9 - Deployment escape paths (A1-A4, n=300 subset)\n\n"
                                   + table_escape_paths(escape)),
        "PROVENANCE.md": PROVENANCE,
    }


def main():
    ap = argparse.ArgumentParser(description="Emit paper tables from v2 artifacts")
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--out_dir", default="docs/tables")
    args = ap.parse_args()
    tables = build_all(args.results_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, content in tables.items():
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")
    n_pending = sum(1 for c in tables.values() if PENDING in c)
    print(f"wrote {len(tables)} files to {args.out_dir} "
          f"({n_pending} still contain {PENDING})")


if __name__ == "__main__":
    main()
