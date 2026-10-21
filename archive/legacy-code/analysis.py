"""
Analysis and visualization for NL2SQL Efficiency Benchmarking paper.
Generates results tables, tradeoff figures, and LaTeX output from benchmark data.

Usage:
    python analysis.py \
        --results_dir /kaggle/working/results \
        --output_dir /kaggle/working/figures

Generates:
    - accuracy_vs_memory.png     (scatter: accuracy vs peak memory)
    - accuracy_vs_latency.png    (scatter: accuracy vs avg generation time)
    - throughput_comparison.png  (bar chart: tok/s per model)
    - training_loss_curves.png   (overlaid loss curves for all models)
    - results_table.tex          (LaTeX tabular for the paper)
    - full_results.json          (consolidated results for all models)
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Kaggle
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

import training_config as cfg


# ---------------------------------------------------------------------------
# Color Palette & Styling
# ---------------------------------------------------------------------------

COLORS = {
    "BitNet 1.58-bit": "#E63946",   # red
    "Qwen 4-bit": "#457B9D",        # blue
    "Qwen 8-bit": "#2A9D8F",        # teal
    "Qwen BF16": "#E9C46A",         # gold
}

MARKERS = {
    "BitNet 1.58-bit": "D",   # diamond
    "Qwen 4-bit": "o",        # circle
    "Qwen 8-bit": "s",        # square
    "Qwen BF16": "^",         # triangle
}

MODEL_LABELS = {
    "bitnet": "BitNet 1.58-bit",
    "qwen_4bit": "Qwen 4-bit",
    "qwen_8bit": "Qwen 8-bit",
    "qwen_bf16": "Qwen BF16",
}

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


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_accuracy_summary(results_dir: str) -> list:
    """Load accuracy_summary.json."""
    path = os.path.join(results_dir, "accuracy_summary.json")
    if not os.path.exists(path):
        print(f"  [WARN] {path} not found")
        return []
    with open(path) as f:
        return json.load(f)


def load_speed_summaries(results_dir: str) -> dict:
    """Load all speed/benchmark summary files."""
    summaries = {}

    # Qwen summaries
    for precision in ["4bit", "8bit", "bf16"]:
        path = os.path.join(results_dir, f"qwen_{precision}_summary.json")
        if os.path.exists(path):
            with open(path) as f:
                summaries[f"qwen_{precision}"] = json.load(f)

    # BitNet speed summary
    path = os.path.join(results_dir, "bitnet_speed_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            summaries["bitnet"] = json.load(f)

    return summaries


def load_training_metrics(checkpoints_base: str) -> dict:
    """Load training_metrics.json from each checkpoint directory."""
    metrics = {}
    dirs = {
        "qwen_4bit": "qwen-3b-4bit-lora",
        "qwen_8bit": "qwen-3b-8bit-lora",
        "qwen_bf16": "qwen-3b-bf16-lora",
        "bitnet": "bitnet-2b-lora",
    }
    for key, dirname in dirs.items():
        path = os.path.join(checkpoints_base, dirname, "training_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                metrics[key] = json.load(f)
    return metrics


# ---------------------------------------------------------------------------
# Consolidated Results Table
# ---------------------------------------------------------------------------

def build_results_table(accuracy_data: list, speed_data: dict, training_data: dict) -> list:
    """
    Build the core results table: one row per model config.

    Columns: Model, Precision, Spider EX%, BIRD EX%, Peak Memory (GB),
             Mean Latency (s), Throughput (tok/s), Training Time (min)
    """
    rows = []

    model_configs = [
        ("bitnet", "BitNet b1.58 2B4T", "1.58-bit"),
        ("qwen_4bit", "Qwen2.5-3B", "4-bit"),
        ("qwen_8bit", "Qwen2.5-3B", "8-bit"),
        ("qwen_bf16", "Qwen2.5-3B", "BF16"),
    ]

    for key, model_name, precision in model_configs:
        row = {
            "model": model_name,
            "precision": precision,
            "key": key,
        }

        # Accuracy
        for a in accuracy_data:
            if a.get("precision", "").replace("-", "") == precision.replace("-", ""):
                if a["dataset"] == "spider":
                    row["spider_ex"] = a["execution_match"]["score"]
                    row["spider_em"] = a["exact_match"]["score"]
                elif a["dataset"] == "bird":
                    row["bird_ex"] = a["execution_match"]["score"]
                    row["bird_em"] = a["exact_match"]["score"]

        # Speed metrics
        if key in speed_data:
            sd = speed_data[key]
            if key == "bitnet":
                # BitNet uses bitnet.cpp metrics
                if "gen_tokens_per_sec" in sd and sd["gen_tokens_per_sec"]:
                    row["throughput_tok_s"] = sd["gen_tokens_per_sec"].get("mean", 0)
                if "total_wall_time_sec" in sd and sd["total_wall_time_sec"]:
                    row["latency_sec"] = sd["total_wall_time_sec"].get("mean", 0)
                row["peak_memory_gb"] = sd.get("peak_rss_memory_gb", 0)
                row["inference_engine"] = "bitnet.cpp"
            else:
                # Qwen — take spider summary (or first available)
                for ds_key in ["spider", "bird"]:
                    if ds_key in sd:
                        ds = sd[ds_key]
                        if "tokens_per_sec" in ds and ds["tokens_per_sec"]:
                            row.setdefault("throughput_tok_s", ds["tokens_per_sec"].get("mean", 0))
                        if "total_time_sec" in ds and ds["total_time_sec"]:
                            row.setdefault("latency_sec", ds["total_time_sec"].get("mean", 0))
                        if "peak_memory_gb" in ds and ds["peak_memory_gb"]:
                            row.setdefault("peak_memory_gb", ds["peak_memory_gb"].get("max", 0))
                row["inference_engine"] = "transformers"

        # Training metrics
        if key in training_data:
            td = training_data[key]
            row["train_loss"] = td.get("train_loss", 0)
            row["train_time_min"] = round(td.get("total_runtime_sec", 0) / 60, 1)
            row["train_peak_memory_gb"] = td.get("peak_gpu_memory_gb", 0)

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_accuracy_vs_memory(rows: list, output_dir: str, dataset: str = "spider"):
    """Scatter plot: accuracy (EX%) vs peak inference memory."""
    fig, ax = plt.subplots(figsize=(8, 6))

    ex_key = f"{dataset}_ex"

    for row in rows:
        if ex_key not in row or "peak_memory_gb" not in row:
            continue
        label = MODEL_LABELS.get(row["key"], row["key"])
        color = COLORS.get(label, "#999")
        marker = MARKERS.get(label, "o")
        ax.scatter(
            row["peak_memory_gb"], row[ex_key],
            c=color, marker=marker, s=150, label=label,
            edgecolors="black", linewidth=0.8, zorder=5,
        )
        ax.annotate(
            f'{row[ex_key]}%',
            (row["peak_memory_gb"], row[ex_key]),
            textcoords="offset points", xytext=(10, 5),
            fontsize=9,
        )

    ax.set_xlabel("Peak Inference Memory (GB)")
    ax.set_ylabel(f"Execution Match on {dataset.capitalize()} Dev (%)")
    ax.set_title(f"Accuracy vs. Memory Efficiency — {dataset.capitalize()}")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, f"accuracy_vs_memory_{dataset}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_accuracy_vs_latency(rows: list, output_dir: str, dataset: str = "spider"):
    """Scatter plot: accuracy (EX%) vs mean generation latency."""
    fig, ax = plt.subplots(figsize=(8, 6))

    ex_key = f"{dataset}_ex"

    for row in rows:
        if ex_key not in row or "latency_sec" not in row:
            continue
        label = MODEL_LABELS.get(row["key"], row["key"])
        color = COLORS.get(label, "#999")
        marker = MARKERS.get(label, "o")
        ax.scatter(
            row["latency_sec"], row[ex_key],
            c=color, marker=marker, s=150, label=label,
            edgecolors="black", linewidth=0.8, zorder=5,
        )
        ax.annotate(
            f'{row[ex_key]}%',
            (row["latency_sec"], row[ex_key]),
            textcoords="offset points", xytext=(10, 5),
            fontsize=9,
        )

    ax.set_xlabel("Mean Generation Latency (seconds)")
    ax.set_ylabel(f"Execution Match on {dataset.capitalize()} Dev (%)")
    ax.set_title(f"Accuracy vs. Latency — {dataset.capitalize()}")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, f"accuracy_vs_latency_{dataset}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_throughput_comparison(rows: list, output_dir: str):
    """Bar chart comparing throughput (tok/s) across models."""
    fig, ax = plt.subplots(figsize=(10, 6))

    labels = []
    values = []
    colors = []

    for row in rows:
        if "throughput_tok_s" not in row:
            continue
        label = MODEL_LABELS.get(row["key"], row["key"])
        labels.append(label)
        values.append(row["throughput_tok_s"])
        colors.append(COLORS.get(label, "#999"))

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.5, width=0.6)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Generation Throughput (tokens/sec)")
    ax.set_title("Inference Throughput Comparison")
    ax.grid(True, alpha=0.3, axis="y")

    path = os.path.join(output_dir, "throughput_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_training_loss_curves(checkpoints_base: str, output_dir: str):
    """Plot overlaid training loss curves from trainer log files."""
    fig, ax = plt.subplots(figsize=(10, 6))

    dirs = {
        "qwen_4bit": "qwen-3b-4bit-lora",
        "qwen_8bit": "qwen-3b-8bit-lora",
        "qwen_bf16": "qwen-3b-bf16-lora",
        "bitnet": "bitnet-2b-lora",
    }

    found_any = False
    for key, dirname in dirs.items():
        # Look for trainer_state.json (HuggingFace Trainer saves this)
        state_path = os.path.join(checkpoints_base, dirname, "trainer_state.json")
        if not os.path.exists(state_path):
            # Try in subdirectories
            for subdir in ["final", "checkpoint-*"]:
                import glob
                matches = glob.glob(os.path.join(checkpoints_base, dirname, subdir, "trainer_state.json"))
                if matches:
                    state_path = matches[0]
                    break

        if not os.path.exists(state_path):
            continue

        with open(state_path) as f:
            state = json.load(f)

        log_history = state.get("log_history", [])
        steps = [entry["step"] for entry in log_history if "loss" in entry]
        losses = [entry["loss"] for entry in log_history if "loss" in entry]

        if not steps:
            continue

        found_any = True
        label = MODEL_LABELS.get(key, key)
        color = COLORS.get(label, "#999")
        ax.plot(steps, losses, label=label, color=color, linewidth=1.5, alpha=0.85)

    if found_any:
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Training Loss")
        ax.set_title("Training Loss Curves — All Configurations")
        ax.legend(loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.3)

        path = os.path.join(output_dir, "training_loss_curves.png")
        fig.savefig(path)
        print(f"  Saved {path}")
    else:
        print("  [WARN] No training loss data found — skipping loss curve plot")

    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX Table Generation
# ---------------------------------------------------------------------------

def generate_latex_table(rows: list) -> str:
    """Generate the main results table in LaTeX tabular format."""
    header = (
        "\\begin{table*}[ht]\n"
        "\\centering\n"
        "\\caption{Accuracy and Efficiency Results Across Model Configurations}\n"
        "\\label{tab:results}\n"
        "\\begin{tabular}{llcccccccc}\n"
        "\\toprule\n"
        "Model & Precision & \\multicolumn{2}{c}{Spider Dev} & \\multicolumn{2}{c}{BIRD Dev} "
        "& Memory & Latency & Throughput \\\\\n"
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}\n"
        " & & EX (\\%) & EM (\\%) & EX (\\%) & EM (\\%) "
        "& (GB) & (s) & (tok/s) \\\\\n"
        "\\midrule\n"
    )

    body = ""
    for row in rows:
        body += (
            f"{row['model']} & {row['precision']} & "
            f"{row.get('spider_ex', '--')} & {row.get('spider_em', '--')} & "
            f"{row.get('bird_ex', '--')} & {row.get('bird_em', '--')} & "
            f"{row.get('peak_memory_gb', '--')} & "
            f"{row.get('latency_sec', '--')} & "
            f"{row.get('throughput_tok_s', '--')} \\\\\n"
        )

    footer = (
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )

    return header + body + footer


def generate_latex_training_table(training_data: dict) -> str:
    """Generate training configuration/results table in LaTeX."""
    header = (
        "\\begin{table}[ht]\n"
        "\\centering\n"
        "\\caption{Training Configuration and Resource Usage}\n"
        "\\label{tab:training}\n"
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        " & BitNet 1.58-bit & Qwen 4-bit & Qwen 8-bit & Qwen BF16 \\\\\n"
        "\\midrule\n"
    )

    configs = ["bitnet", "qwen_4bit", "qwen_8bit", "qwen_bf16"]

    def get_val(key, field, default="--"):
        if key in training_data and field in training_data[key]:
            return training_data[key][field]
        return default

    rows = [
        ("LoRA Rank", "lora_r"),
        ("Learning Rate", "learning_rate"),
        ("Epochs", "epochs"),
        ("Eff. Batch Size", "effective_batch_size"),
        ("Final Loss", "train_loss"),
        ("Training Time (min)", "total_runtime_sec"),
        ("Peak GPU Mem (GB)", "peak_gpu_memory_gb"),
    ]

    body = ""
    for label, field in rows:
        vals = []
        for c in configs:
            v = get_val(c, field)
            if field == "total_runtime_sec" and isinstance(v, (int, float)):
                v = round(v / 60, 1)
            elif field == "train_loss" and isinstance(v, float):
                v = round(v, 4)
            vals.append(str(v))
        body += f"{label} & {' & '.join(vals)} \\\\\n"

    footer = (
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    return header + body + footer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate analysis tables and figures for the NL2SQL benchmark paper"
    )
    parser.add_argument(
        "--results_dir", type=str, default=cfg.DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--checkpoints_dir", type=str, default=cfg.DEFAULT_OUTPUT_DIR,
        help="Base directory containing model checkpoint subdirectories",
    )
    parser.add_argument(
        "--output_dir", type=str, default=cfg.DEFAULT_FIGURES_DIR,
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"NL2SQL Efficiency Benchmarking — Analysis")
    print(f"{'='*60}")

    # Load all data
    accuracy_data = load_accuracy_summary(args.results_dir)
    speed_data = load_speed_summaries(args.results_dir)
    training_data = load_training_metrics(args.checkpoints_dir)

    print(f"  Accuracy entries: {len(accuracy_data)}")
    print(f"  Speed summaries: {list(speed_data.keys())}")
    print(f"  Training metrics: {list(training_data.keys())}")

    # Build consolidated results table
    rows = build_results_table(accuracy_data, speed_data, training_data)

    # Save full results JSON
    full_results_path = os.path.join(args.output_dir, "full_results.json")
    with open(full_results_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n  Full results saved to {full_results_path}")

    # Print results table
    print(f"\n{'='*80}")
    print(f"{'Model':<20} {'Prec':<10} {'Spider EX':<10} {'BIRD EX':<10} "
          f"{'Mem(GB)':<10} {'Lat(s)':<10} {'Tput':<10}")
    print(f"{'-'*80}")
    for r in rows:
        print(
            f"{r['model']:<20} {r['precision']:<10} "
            f"{r.get('spider_ex', '--'):<10} {r.get('bird_ex', '--'):<10} "
            f"{str(r.get('peak_memory_gb', '--')):<10} "
            f"{str(r.get('latency_sec', '--')):<10} "
            f"{str(r.get('throughput_tok_s', '--')):<10}"
        )
    print(f"{'='*80}")

    # Generate figures
    print(f"\nGenerating figures...")
    for dataset in ["spider", "bird"]:
        plot_accuracy_vs_memory(rows, args.output_dir, dataset)
        plot_accuracy_vs_latency(rows, args.output_dir, dataset)
    plot_throughput_comparison(rows, args.output_dir)
    plot_training_loss_curves(args.checkpoints_dir, args.output_dir)

    # Generate LaTeX tables
    print(f"\nGenerating LaTeX tables...")
    latex_results = generate_latex_table(rows)
    latex_path = os.path.join(args.output_dir, "results_table.tex")
    with open(latex_path, "w") as f:
        f.write(latex_results)
    print(f"  Saved {latex_path}")

    if training_data:
        latex_training = generate_latex_training_table(training_data)
        latex_train_path = os.path.join(args.output_dir, "training_table.tex")
        with open(latex_train_path, "w") as f:
            f.write(latex_training)
        print(f"  Saved {latex_train_path}")

    print(f"\n{'='*60}")
    print(f"Analysis complete! Output in {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
