"""
Master results aggregator and publication figure generator.

Reads all runs/*/metrics.json and eval_summary_*.json files, produces
CSVs and publication-ready figures (§18 of the plan).

Usage:
    python build_results.py \\
        --runs_dir /kaggle/working/runs \\
        --output_dir /kaggle/working/figures

Outputs:
    results_all.csv       — every run's metrics
    rank_sweep.csv        — rank × metrics
    layer_sweep.csv       — target config × metrics
    lr_sweep.csv          — LR × metrics
    final_comparison.csv  — BitNet vs Qwen

    fig1_rank_vs_accuracy.png
    fig2_accuracy_vs_params.png
    fig3_target_vs_accuracy.png
    fig4_lr_vs_accuracy.png
    fig5_accuracy_vs_memory.png
    fig6_throughput_comparison.png
    table1_ablation.tex
    table2_comparison.tex
"""

import argparse
import csv
import json
import os
import glob


def _plt():
    """Lazy matplotlib import (E17 B#4): summarize_v2 and the CLI must work
    on machines without matplotlib — only the figure functions need it.
    """
    try:
        import matplotlib
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit(
            "matplotlib is required for figures only: pip install matplotlib. "
            "Aggregation (summarize_v2) and CSV/Latex export work without it."
        ) from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import numpy as np
    return plt, ticker, np


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def _style(plt):
    """Apply paper figure styling (called after _plt())."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox_inches": "tight",
    })

COLORS = {
    "bitnet": "#E63946",
    "qwen_4bit": "#457B9D",
}


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_all_runs(runs_dir: str):
    """Load metrics.json from all run directories."""
    runs = []
    for metrics_path in sorted(glob.glob(os.path.join(runs_dir, "*/metrics.json"))):
        with open(metrics_path) as f:
            data = json.load(f)
        # Also load eval summary if available
        run_dir = os.path.dirname(metrics_path)
        for eval_file in glob.glob(os.path.join(run_dir, "eval_summary_*.json")):
            with open(eval_file) as f:
                eval_data = json.load(f)
            split = eval_file.split("eval_summary_")[1].replace(".json", "")
            data[f"eval_{split}_ex"] = eval_data.get("execution_accuracy", None)
            data[f"eval_{split}_em"] = eval_data.get("exact_match", None)
            if "difficulty_breakdown" in eval_data:
                data[f"eval_{split}_difficulty"] = eval_data["difficulty_breakdown"]
            if "component_scores" in eval_data:
                data[f"eval_{split}_components"] = eval_data["component_scores"]
        data["_run_dir"] = run_dir
        runs.append(data)

    print(f"Loaded {len(runs)} runs from {runs_dir}")
    return runs


def classify_run(run: dict):
    """Classify a run by its sweep type."""
    if run.get("model_type") == "qwen_4bit":
        return "qwen_baseline"

    target_mods = run.get("target_modules", [])
    rank = run.get("rank", 8)
    lr = run.get("learning_rate", 1e-4)

    # Infer sweep type from differences vs defaults
    is_default_targets = set(target_mods) == {"q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"}
    is_default_lr = abs(lr - 1e-4) < 1e-8

    if not is_default_targets:
        return "layer_sweep"
    elif not is_default_lr and rank == 8:
        return "lr_sweep"
    else:
        return "rank_sweep"


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------

def export_csvs(runs: list, output_dir: str):
    """Export results to CSV files."""
    os.makedirs(output_dir, exist_ok=True)

    # All runs
    if runs:
        fields = ["run_id", "model_type", "rank", "target_modules", "learning_rate",
                   "trainable_params", "trainable_pct", "final_train_loss", "final_val_loss",
                   "training_time_sec", "peak_gpu_mem_gb", "adapter_size_mb", "seed",
                   "eval_val_ex", "eval_val_em", "eval_dev_ex", "eval_dev_em"]

        path = os.path.join(output_dir, "results_all.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in runs:
                row = {k: r.get(k, "") for k in fields}
                row["target_modules"] = str(r.get("target_modules", []))
                writer.writerow(row)
        print(f"  Saved {path}")

    # Sweep-specific CSVs
    for sweep_type in ["rank_sweep", "layer_sweep", "lr_sweep"]:
        sweep_runs = [r for r in runs if classify_run(r) == sweep_type]
        if sweep_runs:
            path = os.path.join(output_dir, f"{sweep_type}.csv")
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for r in sweep_runs:
                    row = {k: r.get(k, "") for k in fields}
                    row["target_modules"] = str(r.get("target_modules", []))
                    writer.writerow(row)
            print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_rank_vs_accuracy(runs: list, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 1: Rank vs Execution Accuracy."""
    rank_runs = [r for r in runs if classify_run(r) == "rank_sweep" and r.get("eval_val_ex") is not None]
    if not rank_runs:
        print("  [SKIP] fig1: no rank sweep data with eval scores")
        return

    rank_runs.sort(key=lambda r: r["rank"])
    ranks = [r["rank"] for r in rank_runs]
    ex_scores = [r["eval_val_ex"] for r in rank_runs]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ranks, ex_scores, "o-", color=COLORS["bitnet"], linewidth=2, markersize=8)
    ax.set_xlabel("LoRA Rank")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("BitNet LoRA Rank vs SQL Accuracy")
    ax.set_xticks(ranks)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "fig1_rank_vs_accuracy.png"))
    plt.close(fig)
    print("  Saved fig1_rank_vs_accuracy.png")


def fig_accuracy_vs_params(runs: list, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 2: Accuracy vs Trainable Parameters (Pareto frontier)."""
    bitnet_runs = [r for r in runs if r.get("model_type") == "bitnet" and r.get("eval_val_ex") is not None]
    if not bitnet_runs:
        print("  [SKIP] fig2: no BitNet runs with eval scores")
        return

    params = [r["trainable_params"] / 1e6 for r in bitnet_runs]
    ex_scores = [r["eval_val_ex"] for r in bitnet_runs]
    labels = [f"r={r['rank']}" for r in bitnet_runs]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(params, ex_scores, c=COLORS["bitnet"], s=100, zorder=5, edgecolors="white")
    for i, label in enumerate(labels):
        ax.annotate(label, (params[i], ex_scores[i]), textcoords="offset points",
                    xytext=(5, 5), fontsize=9)

    ax.set_xlabel("Trainable Parameters (M)")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("Accuracy vs Trainable Parameters")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "fig2_accuracy_vs_params.png"))
    plt.close(fig)
    print("  Saved fig2_accuracy_vs_params.png")


def fig_target_vs_accuracy(runs: list, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 3: Target-layer configuration vs Accuracy."""
    layer_runs = [r for r in runs if classify_run(r) in ("layer_sweep", "rank_sweep")
                  and r.get("eval_val_ex") is not None]
    if not layer_runs:
        print("  [SKIP] fig3: no layer sweep data")
        return

    # Categorize by target type
    categories = {}
    for r in layer_runs:
        targets = set(r.get("target_modules", []))
        if targets == {"q_proj", "k_proj", "v_proj", "o_proj"}:
            cat = "Attention"
        elif targets == {"gate_proj", "up_proj", "down_proj"}:
            cat = "MLP"
        elif len(targets) == 7:
            cat = "Attn+MLP"
        else:
            cat = str(targets)
        categories[cat] = r["eval_val_ex"]

    if len(categories) < 2:
        print("  [SKIP] fig3: need at least 2 target configs")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    cats = list(categories.keys())
    scores = [categories[c] for c in cats]
    colors = [COLORS["bitnet"]] * len(cats)
    bars = ax.bar(cats, scores, color=colors, edgecolor="white", linewidth=1.5)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f"{score:.1f}%", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("Target-Layer Configuration vs SQL Accuracy")
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(os.path.join(output_dir, "fig3_target_vs_accuracy.png"))
    plt.close(fig)
    print("  Saved fig3_target_vs_accuracy.png")


def fig_lr_vs_accuracy(runs: list, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 4: Learning rate vs Accuracy."""
    lr_runs = [r for r in runs if classify_run(r) == "lr_sweep" and r.get("eval_val_ex") is not None]
    if not lr_runs:
        print("  [SKIP] fig4: no LR sweep data")
        return

    lr_runs.sort(key=lambda r: r["learning_rate"])
    lrs = [r["learning_rate"] for r in lr_runs]
    scores = [r["eval_val_ex"] for r in lr_runs]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(lrs, scores, "s-", color=COLORS["bitnet"], linewidth=2, markersize=8)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("Learning Rate Sensitivity")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "fig4_lr_vs_accuracy.png"))
    plt.close(fig)
    print("  Saved fig4_lr_vs_accuracy.png")


def fig_accuracy_vs_memory(runs: list, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 5: Accuracy vs Peak GPU Memory."""
    scored_runs = [r for r in runs if r.get("eval_val_ex") is not None and r.get("peak_gpu_mem_gb")]
    if not scored_runs:
        print("  [SKIP] fig5: no runs with both eval scores and memory data")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    for r in scored_runs:
        color = COLORS.get(r.get("model_type", "bitnet"), "#666")
        ax.scatter(r["peak_gpu_mem_gb"], r["eval_val_ex"],
                   c=color, s=100, zorder=5, edgecolors="white")

    ax.set_xlabel("Peak GPU Memory (GB)")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("Accuracy vs Training Memory")
    ax.grid(True, alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLORS["bitnet"], label="BitNet 1.58-bit"),
                       Patch(facecolor=COLORS["qwen_4bit"], label="Qwen 4-bit")]
    ax.legend(handles=legend_elements)

    fig.savefig(os.path.join(output_dir, "fig5_accuracy_vs_memory.png"))
    plt.close(fig)
    print("  Saved fig5_accuracy_vs_memory.png")


def fig_throughput(runs_dir: str, output_dir: str):
    plt, ticker, np = _plt()
    _style(plt)
    """Figure 6: BitNet vs Qwen throughput/latency."""
    models = {}
    for bm_file in glob.glob(os.path.join(runs_dir, "../results/benchmark_*.json")):
        with open(bm_file) as f:
            data = json.load(f)
        summary = data.get("summary", data)
        model_type = summary.get("model_type", os.path.basename(bm_file).replace("benchmark_", "").replace(".json", ""))
        models[model_type] = summary

    if len(models) < 2:
        print("  [SKIP] fig6: need benchmark data for both models")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Throughput
    ax = axes[0]
    model_names = list(models.keys())
    prefill = [models[m].get("prefill_tok_s", {}).get("mean", 0) for m in model_names]
    decode = [models[m].get("decode_tok_s", {}).get("mean", 0) for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35
    ax.bar(x - width/2, prefill, width, label="Prefill", color="#457B9D")
    ax.bar(x + width/2, decode, width, label="Decode", color="#E63946")
    ax.set_ylabel("Tokens/sec")
    ax.set_title("Throughput Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in model_names])
    ax.legend()

    # Latency
    ax = axes[1]
    ttft = [models[m].get("first_token_latency_ms", {}).get("mean", 0) for m in model_names]
    e2e = [models[m].get("end_to_end_latency_ms", {}).get("mean", 0) for m in model_names]

    ax.bar(x - width/2, ttft, width, label="First Token", color="#457B9D")
    ax.bar(x + width/2, e2e, width, label="End-to-End", color="#E63946")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in model_names])
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig6_throughput_comparison.png"))
    plt.close(fig)
    print("  Saved fig6_throughput_comparison.png")


# ---------------------------------------------------------------------------
# LaTeX Tables
# ---------------------------------------------------------------------------

def generate_latex_tables(runs: list, output_dir: str):
    """Generate LaTeX tables for the paper."""

    # Table 1: Full ablation results
    bitnet_runs = [r for r in runs if r.get("model_type") == "bitnet"]
    if bitnet_runs:
        lines = [
            r"\begin{table}[t]",
            r"\caption{BitNet LoRA Ablation Results on Spider}",
            r"\label{tab:ablation}",
            r"\centering",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Config & Rank & Targets & LR & Params & EX\% & Mem (GB) \\",
            r"\midrule",
        ]
        for r in bitnet_runs:
            targets = r.get("target_modules", [])
            if len(targets) == 7:
                tgt_str = "All"
            elif set(targets) == {"q_proj", "k_proj", "v_proj", "o_proj"}:
                tgt_str = "Attn"
            elif set(targets) == {"gate_proj", "up_proj", "down_proj"}:
                tgt_str = "MLP"
            else:
                tgt_str = str(len(targets))

            ex = r.get("eval_val_ex", r.get("eval_dev_ex", "--"))
            ex_str = f"{ex:.1f}" if isinstance(ex, (int, float)) else str(ex)

            lines.append(
                f"  {r.get('run_id', '')[:20]} & {r.get('rank', '')} & {tgt_str} "
                f"& {r.get('learning_rate', ''):.0e} "
                f"& {r.get('trainable_params', 0)/1e6:.2f}M "
                f"& {ex_str} & {r.get('peak_gpu_mem_gb', '--')} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

        path = os.path.join(output_dir, "table1_ablation.tex")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"  Saved {path}")

    # Table 2: Final comparison
    qwen_runs = [r for r in runs if r.get("model_type") == "qwen_4bit"]
    if bitnet_runs and qwen_runs:
        lines = [
            r"\begin{table}[t]",
            r"\caption{BitNet vs Qwen 4-bit Comparison on Spider Dev}",
            r"\label{tab:comparison}",
            r"\centering",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Model & EX\% & EM\% & Params & Train Mem & Time (min) \\",
            r"\midrule",
        ]
        for r in bitnet_runs[-1:] + qwen_runs[:1]:
            model_name = "BitNet 1.58-bit" if r["model_type"] == "bitnet" else "Qwen 4-bit"
            ex = r.get("eval_dev_ex", "--")
            em = r.get("eval_dev_em", "--")
            lines.append(
                f"  {model_name} & {ex} & {em} "
                f"& {r.get('trainable_params', 0)/1e6:.2f}M "
                f"& {r.get('peak_gpu_mem_gb', '--')} "
                f"& {r.get('training_time_sec', 0)/60:.0f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

        path = os.path.join(output_dir, "table2_comparison.tex")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# V2 Aggregation (spec §11)
# ---------------------------------------------------------------------------

def summarize_v2(results_dir: str):
    """Aggregate v2 eval summaries into one table (spec §11)."""
    import glob
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "eval_summary*.json"),
                                  recursive=True)):
        with open(path) as f:
            s = json.load(f)
        cfg_path = os.path.join(os.path.dirname(path), "run_config.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
        rows.append({
            "run_label": s.get("run_label") or os.path.basename(os.path.dirname(path)),
            "model_type": s.get("model_type", cfg.get("model_type", "?")),
            # E17 B#11: evaluate_spider ALWAYS writes these keys (None/""), so
            # .get(k, default) never fired — use `or` for the documented join.
            "seed": s.get("seed") or cfg.get("seed", "?"),
            "split": s.get("eval_split", "?"),
            "n": s.get("total_examples", "?"),
            "EX": s.get("execution_accuracy", "?"),
            "EM": s.get("exact_match", "?"),
            "engine": s.get("engine", "eager"),
            "zero_shot": s.get("zero_shot", False),
        })
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "aggregate.json"), "w") as f:
        json.dump(rows, f, indent=2)
    if rows:
        cols = list(rows[0].keys())
        # E17 B#19: escape pipes/newlines so a label can't corrupt the table
        esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
        md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            md.append("| " + " | ".join(esc(r[c]) for c in cols) + " |")
        with open(os.path.join(results_dir, "aggregate.md"), "w") as f:
            f.write("\n".join(md) + "\n")
    print(f"  Aggregated {len(rows)} eval summaries -> aggregate.json/.md")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_top2_candidates(eval_dir: str, runs_dir: str):
    """
    Read all eval/*/summary.json files, rank by execution_accuracy,
    and print the top-2 checkpoint paths per sweep type for full re-evaluation.
    """
    print("\n" + "="*60)
    print("TOP-2 CANDIDATES FOR FULL VALIDATION (1400 examples)")
    print("="*60)

    # Collect all eval summaries
    entries = []
    for summary_path in sorted(glob.glob(os.path.join(eval_dir, "*/summary.json"))):
        with open(summary_path) as f:
            data = json.load(f)
        run_name = os.path.basename(os.path.dirname(summary_path))
        # Find the checkpoint path for this run
        checkpoint = None
        for candidate in [
            os.path.join(runs_dir, run_name, "final"),
            os.path.join(runs_dir, run_name, "checkpoint-700"),
        ]:
            if os.path.exists(os.path.join(candidate, "adapter_config.json")):
                checkpoint = candidate
                break
        entries.append({
            "run_name": run_name,
            "ex": data.get("execution_accuracy", 0),
            "em": data.get("exact_match", 0),
            "n": data.get("num_examples", "?"),
            "checkpoint": checkpoint or "NOT FOUND",
            "sweep": classify_run(data),
        })

    if not entries:
        print("  No eval summaries found. Run the sweep evaluations first.")
        print(f"  Expected at: {eval_dir}/*/summary.json")
        return

    # Sort by EX descending
    entries.sort(key=lambda x: x["ex"], reverse=True)

    # Print top-2 overall
    print(f"\n{'Rank':<5} {'Run':<35} {'EX%':>6} {'EM%':>6} {'n':>6}")
    print("-" * 65)
    for i, e in enumerate(entries):
        marker = " ← TOP-2 FINALIST" if i < 2 else ""
        print(f"  {i+1:<4} {e['run_name']:<35} {e['ex']:>5.1f}% {e['em']:>5.1f}% {e['n']:>5}{marker}")

    # Print the eval commands for the top-2
    print("\n" + "="*60)
    print("COPY-PASTE: Full eval commands for top-2 finalists")
    print("="*60)
    print("Run each of these in a dedicated Kaggle GPU session (--max_examples 0 = all 1400):\n")

    BASE    = "/kaggle/input/datasets/faizaanpochi"
    SCRIPTS = f"{BASE}/ablation-scripts"
    DATA    = f"{BASE}/ablation-data/data"
    SPIDER  = "/kaggle/input/datasets/jeromeblanchet/yale-universitys-spider-10-nlp-dataset/spider/database"

    for i, e in enumerate(entries[:2]):
        run = e['run_name']
        model_type = "qwen_4bit" if "qwen" in run.lower() else "bitnet"
        ckpt = f"{BASE}/{run.replace('_', '-')}/runs/{run}/final"
        print(f"# Finalist #{i+1}: {run} (EX={e['ex']:.1f}%)")
        print(f"subprocess.run([sys.executable, '-u', f'{SCRIPTS}/evaluate_spider.py',")
        print(f"    '--checkpoint_dir', '{ckpt}',")
        print(f"    '--model_type', '{model_type}',")
        print(f"    '--data_dir', '{DATA}',")
        print(f"    '--eval_split', 'val',")
        print(f"    '--spider_db_dir', '{SPIDER}',")
        print(f"    '--max_examples', '0',  # all 1400 examples")
        print(f"    '--max_new_tokens', '128',")
        print(f"    '--output_dir', '/kaggle/working/final_eval/{run}'],")
        print(f"    capture_output=False, text=True)")
        print()


def main():
    parser = argparse.ArgumentParser(description="Build results and figures")
    parser.add_argument("--runs_dir", type=str, default="/kaggle/working/runs")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/figures")
    parser.add_argument("--eval_dir", type=str, default="/kaggle/working/eval",
                        help="Directory containing eval/*/summary.json files")
    parser.add_argument("--v2_results_dir", type=str, default="results/v2",
                        help="v2 results dir: scanned recursively for eval_summary*.json; "
                             "writes aggregate.json/.md (spec §11)")
    parser.add_argument("--find_top2", action="store_true",
                        help="Find top-2 finalists from sweep evals and print full-eval commands")
    args = parser.parse_args()

    # Top-2 mode: just identify finalists and print eval commands
    if args.find_top2:
        find_top2_candidates(args.eval_dir, args.runs_dir)
        return

    # v2: aggregate eval summaries across run labels (spec §11) — runs
    # alongside (and independent of) the v1 run aggregation below.
    print(f"\nAggregating v2 eval summaries...")
    summarize_v2(args.v2_results_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    runs = load_all_runs(args.runs_dir)
    if not runs:
        print("No runs found. Run training + evaluation first.")
        return

    print(f"\nExporting CSVs...")
    export_csvs(runs, args.output_dir)

    print(f"\nGenerating figures...")
    fig_rank_vs_accuracy(runs, args.output_dir)
    fig_accuracy_vs_params(runs, args.output_dir)
    fig_target_vs_accuracy(runs, args.output_dir)
    fig_lr_vs_accuracy(runs, args.output_dir)
    fig_accuracy_vs_memory(runs, args.output_dir)
    fig_throughput(args.runs_dir, args.output_dir)

    print(f"\nGenerating LaTeX tables...")
    generate_latex_tables(runs, args.output_dir)

    print(f"\n{'='*60}")
    print(f"Results build complete!")
    print(f"Output: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
