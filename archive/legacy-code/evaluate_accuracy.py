"""
Accuracy evaluation for NL2SQL: Execution Match (EX) and Exact Match (EM).
Processes the benchmark result files from all four model configurations.

Usage:
    python evaluate_accuracy.py \
        --results_dir /kaggle/working/results \
        --spider_db_dir /kaggle/input/spider/database \
        --bird_db_dir /kaggle/input/bird-bench/dev/dev_databases \
        --output_dir /kaggle/working/results

Metrics:
    - Execution Match (EX): Execute both predicted and gold SQL against the
      database, compare result sets. Primary metric.
    - Exact Match (EM): Normalize and compare SQL strings. Secondary metric.
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import training_config as cfg


# ---------------------------------------------------------------------------
# SQL Normalization
# ---------------------------------------------------------------------------

def normalize_sql(sql: str) -> str:
    """
    Normalize SQL for exact-match comparison:
    - Lowercase
    - Collapse whitespace
    - Strip trailing semicolons and whitespace
    - Remove extra quotes around identifiers
    """
    sql = sql.lower().strip()
    sql = sql.rstrip(";").strip()
    sql = re.sub(r"\s+", " ", sql)
    return sql


def extract_sql(generated_text: str) -> str:
    """
    Extract the SQL query from generated text.
    Handles cases where the model generates extra text after the SQL.
    """
    text = generated_text.strip()

    # If the text contains a semicolon, take everything before the first one
    if ";" in text:
        text = text.split(";")[0].strip()

    # If the text has multiple lines and the first line looks like SQL, use it
    lines = text.split("\n")
    sql_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Stop at lines that look like non-SQL content
        if line.startswith("###") or line.startswith("--") and "explanation" in line.lower():
            break
        sql_lines.append(line)

    return " ".join(sql_lines).strip()


# ---------------------------------------------------------------------------
# Execution Match
# ---------------------------------------------------------------------------

def execution_match(predicted_sql: str, gold_sql: str, db_path: str) -> bool:
    """
    Execute both queries against the database, compare result sets.
    Returns True if both produce the same set of result tuples.
    """
    if not db_path or not os.path.exists(db_path):
        return False

    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = str
        cursor = conn.cursor()

        # Execute gold SQL
        cursor.execute(gold_sql)
        gold_results = set(map(tuple, cursor.fetchall()))

        # Execute predicted SQL
        cursor.execute(predicted_sql)
        pred_results = set(map(tuple, cursor.fetchall()))

        conn.close()
        return gold_results == pred_results

    except Exception:
        return False


def exact_match(predicted_sql: str, gold_sql: str) -> bool:
    """Compare normalized SQL strings."""
    return normalize_sql(predicted_sql) == normalize_sql(gold_sql)


# ---------------------------------------------------------------------------
# Database File Discovery
# ---------------------------------------------------------------------------

def build_db_path_map(db_dirs: list) -> dict:
    """Build a mapping from db_id to database file path."""
    db_map = {}
    for d in db_dirs:
        if not os.path.exists(d):
            continue
        for db_file in Path(d).rglob("*.sqlite"):
            db_id = db_file.stem
            db_map[db_id] = str(db_file)
    return db_map


# ---------------------------------------------------------------------------
# Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate_results_file(
    results_path: str,
    db_path_map: dict,
    model_name: str,
    precision: str,
) -> dict:
    """Evaluate a single benchmark results file."""
    print(f"\n  Evaluating: {results_path}")

    results = []
    with open(results_path, "r") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    if not results:
        print(f"    [WARN] No results found in {results_path}")
        return {}

    # Track metrics
    total = 0
    ex_correct = 0
    em_correct = 0
    errors = 0
    difficulty_stats = defaultdict(lambda: {"total": 0, "ex": 0, "em": 0})

    evaluated_results = []

    for r in results:
        total += 1
        gold_sql = r.get("gold_sql", "")
        generated = r.get("generated_sql", "")
        pred_sql = extract_sql(generated)
        db_id = r.get("db_id", "")
        difficulty = r.get("difficulty", "unknown")

        # Determine database path
        db_path = r.get("db_path", "")
        if not db_path or not os.path.exists(db_path):
            db_path = db_path_map.get(db_id, "")

        # Execution Match
        is_ex = execution_match(pred_sql, gold_sql, db_path)
        if is_ex:
            ex_correct += 1
        elif not db_path:
            errors += 1

        # Exact Match
        is_em = exact_match(pred_sql, gold_sql)
        if is_em:
            em_correct += 1

        # Per-difficulty tracking (BIRD)
        if difficulty:
            difficulty_stats[difficulty]["total"] += 1
            if is_ex:
                difficulty_stats[difficulty]["ex"] += 1
            if is_em:
                difficulty_stats[difficulty]["em"] += 1

        evaluated_results.append({
            **r,
            "predicted_sql_extracted": pred_sql,
            "execution_match": is_ex,
            "exact_match": is_em,
        })

    # Compute scores
    ex_score = round(ex_correct / total * 100, 2) if total > 0 else 0
    em_score = round(em_correct / total * 100, 2) if total > 0 else 0

    summary = {
        "model": model_name,
        "precision": precision,
        "total": total,
        "execution_match": {
            "correct": ex_correct,
            "score": ex_score,
        },
        "exact_match": {
            "correct": em_correct,
            "score": em_score,
        },
        "db_errors": errors,
    }

    # Add per-difficulty breakdown if available
    if any(d != "unknown" for d in difficulty_stats):
        difficulty_breakdown = {}
        for diff, stats in sorted(difficulty_stats.items()):
            if diff == "unknown":
                continue
            n = stats["total"]
            difficulty_breakdown[diff] = {
                "total": n,
                "ex_correct": stats["ex"],
                "ex_score": round(stats["ex"] / n * 100, 2) if n > 0 else 0,
                "em_correct": stats["em"],
                "em_score": round(stats["em"] / n * 100, 2) if n > 0 else 0,
            }
        summary["difficulty_breakdown"] = difficulty_breakdown

    print(f"    EX: {ex_correct}/{total} = {ex_score}%")
    print(f"    EM: {em_correct}/{total} = {em_score}%")
    if errors > 0:
        print(f"    DB errors (missing db file): {errors}")

    return summary, evaluated_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NL2SQL accuracy (EX/EM) for all model configurations"
    )
    parser.add_argument(
        "--results_dir", type=str, default=cfg.DEFAULT_RESULTS_DIR,
        help="Directory containing benchmark result JSONL files",
    )
    parser.add_argument(
        "--spider_db_dir", type=str, default="/kaggle/input/spider/database",
        help="Directory containing Spider SQLite databases",
    )
    parser.add_argument(
        "--bird_db_dir", type=str, default="/kaggle/input/bird-bench/dev/dev_databases",
        help="Directory containing BIRD dev SQLite databases",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (default: same as results_dir)",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.results_dir
    os.makedirs(args.output_dir, exist_ok=True)

    # Build database path map
    print("Building database path map...")
    db_path_map = build_db_path_map([
        args.spider_db_dir,
        args.bird_db_dir,
    ])
    print(f"  Found {len(db_path_map)} databases")

    # Define expected result files and their metadata
    result_configs = [
        # Qwen results (from benchmark_qwen.py)
        ("qwen_4bit_spider_results.jsonl", cfg.QWEN_MODEL_ID, "4-bit", "spider"),
        ("qwen_4bit_bird_results.jsonl", cfg.QWEN_MODEL_ID, "4-bit", "bird"),
        ("qwen_8bit_spider_results.jsonl", cfg.QWEN_MODEL_ID, "8-bit", "spider"),
        ("qwen_8bit_bird_results.jsonl", cfg.QWEN_MODEL_ID, "8-bit", "bird"),
        ("qwen_bf16_spider_results.jsonl", cfg.QWEN_MODEL_ID, "BF16", "spider"),
        ("qwen_bf16_bird_results.jsonl", cfg.QWEN_MODEL_ID, "BF16", "bird"),
        # BitNet results (from benchmark_bitnet.py — transformers path)
        ("bitnet_spider_accuracy_results.jsonl", cfg.BITNET_MODEL_ID, "1.58-bit", "spider"),
        ("bitnet_bird_accuracy_results.jsonl", cfg.BITNET_MODEL_ID, "1.58-bit", "bird"),
    ]

    all_summaries = []

    print(f"\n{'='*60}")
    print(f"Evaluating accuracy across all model configurations")
    print(f"{'='*60}")

    for filename, model_name, precision, dataset in result_configs:
        filepath = os.path.join(args.results_dir, filename)
        if not os.path.exists(filepath):
            print(f"\n  [SKIP] {filename} not found")
            continue

        summary, evaluated = evaluate_results_file(
            filepath, db_path_map, model_name, precision,
        )

        if summary:
            summary["dataset"] = dataset
            summary["source_file"] = filename
            all_summaries.append(summary)

            # Save evaluated results with match flags
            eval_file = os.path.join(
                args.output_dir,
                filename.replace("_results.jsonl", "_evaluated.jsonl"),
            )
            with open(eval_file, "w") as f:
                for r in evaluated:
                    f.write(json.dumps(r) + "\n")

    # Save combined accuracy summary
    summary_file = os.path.join(args.output_dir, "accuracy_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n  Combined accuracy summary saved to {summary_file}")

    # Print final summary table
    print(f"\n{'='*60}")
    print(f"ACCURACY SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<30} {'Precision':<10} {'Dataset':<8} {'EX%':<8} {'EM%':<8}")
    print(f"{'-'*64}")
    for s in all_summaries:
        model_short = s["model"].split("/")[-1]
        print(
            f"{model_short:<30} {s['precision']:<10} {s['dataset']:<8} "
            f"{s['execution_match']['score']:<8} {s['exact_match']['score']:<8}"
        )
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
