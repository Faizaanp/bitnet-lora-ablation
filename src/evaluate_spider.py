"""
Spider evaluation with Execution Accuracy, Exact Match, component-level,
and difficulty-level analysis.

Usage:
    python evaluate_spider.py \\
        --checkpoint_dir runs/bitnet_r8_all_lr1e4/final \\
        --model_type bitnet \\
        --data_dir /kaggle/working/data \\
        --spider_db_dir /kaggle/input/spider/database \\
        --output_dir runs/bitnet_r8_all_lr1e4

Outputs:
    eval_results.json      — per-example predictions + scores
    eval_summary.json      — aggregate metrics, component scores, difficulty breakdown
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

import config as cfg


# ---------------------------------------------------------------------------
# SQL Stopping Criteria
# ---------------------------------------------------------------------------

class SQLStoppingCriteria(StoppingCriteria):
    """
    Stop generation when a semicolon token or double-newline is produced.
    The model was not trained to generate EOS cleanly; semicolons are the
    natural SQL terminator and stop wasted token generation.
    """
    def __init__(self, stop_token_ids: list):
        self.stop_ids = set(stop_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Check the last generated token
        return int(input_ids[0, -1]) in self.stop_ids


def get_sql_stopping_criteria(tokenizer) -> StoppingCriteriaList:
    """Build stopping criteria for semicolons and newlines."""
    stop_strings = [";", "\n\n", "###"]
    stop_ids = []
    for s in stop_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            stop_ids.append(ids[-1])   # last sub-token of the string
    return StoppingCriteriaList([SQLStoppingCriteria(stop_ids)])
# ---------------------------------------------------------------------------

def normalize_sql(sql: str) -> str:
    """Normalize SQL for exact-match comparison."""
    sql = sql.lower().strip().rstrip(";").strip()
    sql = re.sub(r"\s+", " ", sql)
    return sql


def extract_sql(generated_text: str) -> str:
    """Extract SQL from generated text, handling extra output."""
    text = generated_text.strip()
    if ";" in text:
        text = text.split(";")[0].strip()
    lines = text.split("\n")
    sql_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("###") or (line.startswith("--") and "explanation" in line.lower()):
            break
        sql_lines.append(line)
    return " ".join(sql_lines).strip()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def execution_match(pred_sql: str, gold_sql: str, db_path: str) -> bool:
    """Execute both queries and compare result sets. Timeout after 5 seconds."""
    if not db_path or not os.path.exists(db_path):
        return False

    result = [False]

    def _run():
        try:
            conn = sqlite3.connect(db_path, timeout=5)
            conn.text_factory = str
            cursor = conn.cursor()
            cursor.execute(gold_sql)
            gold_results = set(map(tuple, cursor.fetchall()))
            cursor.execute(pred_sql)
            pred_results = set(map(tuple, cursor.fetchall()))
            conn.close()
            result[0] = gold_results == pred_results
        except Exception:
            result[0] = False

    import threading
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=5)          # hard 5-second wall-clock timeout
    return result[0]


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    """Compare normalized SQL strings."""
    return normalize_sql(pred_sql) == normalize_sql(gold_sql)


# ---------------------------------------------------------------------------
# Component-Level Analysis
# ---------------------------------------------------------------------------

def analyze_sql_components(pred_sql: str, gold_sql: str) -> dict:
    """
    Compare SQL components between predicted and gold.
    Returns per-component match flags.
    """
    components = {}
    pred_norm = normalize_sql(pred_sql)
    gold_norm = normalize_sql(gold_sql)

    # SELECT clause
    def extract_clause(sql, keyword, end_keywords):
        sql_upper = sql.upper()
        start = sql_upper.find(keyword.upper())
        if start == -1:
            return ""
        end = len(sql)
        for ek in end_keywords:
            pos = sql_upper.find(ek.upper(), start + len(keyword))
            if pos != -1 and pos < end:
                end = pos
        return sql[start:end].strip()

    # Check each component
    for clause, end_kw in [
        ("SELECT", ["FROM", "WHERE", "GROUP BY", "HAVING", "ORDER BY", "LIMIT"]),
        ("WHERE", ["GROUP BY", "HAVING", "ORDER BY", "LIMIT"]),
        ("GROUP BY", ["HAVING", "ORDER BY", "LIMIT"]),
        ("HAVING", ["ORDER BY", "LIMIT"]),
        ("ORDER BY", ["LIMIT"]),
    ]:
        pred_clause = extract_clause(pred_norm, clause, end_kw)
        gold_clause = extract_clause(gold_norm, clause, end_kw)

        clause_key = clause.lower().replace(" ", "_")

        # Both absent → match (vacuously true)
        if not pred_clause and not gold_clause:
            components[clause_key] = True
        # One absent → mismatch
        elif not pred_clause or not gold_clause:
            components[clause_key] = False
        # Both present → compare normalized
        else:
            components[clause_key] = (
                re.sub(r"\s+", " ", pred_clause.lower()) ==
                re.sub(r"\s+", " ", gold_clause.lower())
            )

    return components


# ---------------------------------------------------------------------------
# Difficulty Classification
# ---------------------------------------------------------------------------

def classify_difficulty(gold_sql: str) -> str:
    """
    Classify SQL difficulty based on query complexity.

    Spider's official difficulty levels:
    - Easy: No JOIN, no subquery, no GROUP BY, no ORDER BY, no HAVING
    - Medium: Has JOIN or subquery, but not both complex
    - Hard: Multiple JOINs, subqueries, GROUP BY + HAVING
    - Extra Hard: Nested subqueries, INTERSECT/UNION/EXCEPT, very complex

    This is an approximation. For exact labels, use Spider's official difficulty
    annotations if available in dev.json.
    """
    sql = gold_sql.upper()

    has_join = " JOIN " in sql
    has_subquery = "SELECT" in sql[sql.find("FROM"):] if "FROM" in sql else False
    has_group = "GROUP BY" in sql
    has_having = "HAVING" in sql
    has_order = "ORDER BY" in sql
    has_set_op = any(op in sql for op in ["INTERSECT", "UNION", "EXCEPT"])
    has_nested = sql.count("SELECT") >= 3

    complexity = 0
    if has_join:
        complexity += 1
    if has_subquery:
        complexity += 1
    if has_group:
        complexity += 1
    if has_having:
        complexity += 1
    if has_order:
        complexity += 0.5
    if has_set_op:
        complexity += 2
    if has_nested:
        complexity += 2

    join_count = sql.count(" JOIN ")
    if join_count >= 2:
        complexity += 1

    if complexity <= 0.5:
        return "easy"
    elif complexity <= 2:
        return "medium"
    elif complexity <= 4:
        return "hard"
    else:
        return "extra"


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_dir: str, model_type: str):
    """Load base model + LoRA adapter."""
    print(f"\nLoading {model_type} model with LoRA from {checkpoint_dir}...")

    # T4 (Turing, compute 7.5) does NOT support bfloat16 in hardware.
    # Using bfloat16 causes GPU driver-level stalls during generation.
    # Use float16 on T4; bfloat16 only on Ampere+ (A100, L4, etc.)
    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype  = torch.bfloat16 if bf16_supported else torch.float16
    print(f"  bf16 supported: {bf16_supported} → using {compute_dtype}")

    if model_type == "bitnet":
        model = AutoModelForCausalLM.from_pretrained(
            cfg.BITNET_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.BITNET_MODEL_ID)
    elif model_type == "qwen_4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.QWEN_MODEL_ID, quantization_config=bnb_config,
            torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation="eager", trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.QWEN_MODEL_ID, trust_remote_code=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()

    tokenizer.padding_side = "left"

    print(f"  Loaded. Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Database Path Map
# ---------------------------------------------------------------------------

def build_db_path_map(db_dirs: list) -> dict:
    """Build db_id → sqlite file path mapping."""
    db_map = {}
    for d in db_dirs:
        if not os.path.exists(d):
            continue
        for db_file in Path(d).rglob("*.sqlite"):
            db_map[db_file.stem] = str(db_file)
    return db_map


# ---------------------------------------------------------------------------
# Main Evaluation
# ---------------------------------------------------------------------------

def evaluate(args):
    """Run full evaluation pipeline."""
    print(f"\n{'='*60}")
    print(f"Spider Evaluation — {args.model_type}")
    print(f"{'='*60}")

    model, tokenizer = load_model(args.checkpoint_dir, args.model_type)

    # Load eval data
    eval_path = os.path.join(args.data_dir, args.eval_split + ".jsonl")
    if not os.path.exists(eval_path):
        # Try with spider_ prefix
        eval_path = os.path.join(args.data_dir, f"spider_{args.eval_split}.jsonl")

    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"Evaluation data not found: {eval_path}")

    examples = []
    with open(eval_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    # Optionally limit to a random subset for faster ablation sweeps
    if args.max_examples and args.max_examples < len(examples):
        import random
        random.seed(42)
        examples = random.sample(examples, args.max_examples)
        print(f"  Evaluating on {len(examples)} examples (random subset) from {eval_path}")
    else:
        print(f"  Evaluating on {len(examples)} examples from {eval_path}")

    # Build database path map
    db_map = build_db_path_map([args.spider_db_dir])
    print(f"  Found {len(db_map)} databases")

    # Generate + evaluate
    results = []
    ex_correct = 0
    em_correct = 0
    component_totals = defaultdict(lambda: {"correct": 0, "total": 0})
    difficulty_stats = defaultdict(lambda: {"total": 0, "ex": 0, "em": 0})

    t_start = time.time()
    stopping_criteria = get_sql_stopping_criteria(tokenizer)
    for i, ex in enumerate(examples):
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(examples) - i - 1) / rate if rate > 0 else 0
            print(f"  Processing {i+1}/{len(examples)}... ({rate:.2f} ex/s, ETA {eta/60:.1f} min)")

        prompt = ex["prompt"]
        max_len = getattr(args, 'max_seq_length', None) or cfg.DEFAULT_MAX_SEQ_LENGTH
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=max_len).to(model.device)

        # Per-example generation timeout (120s) to prevent any single
        # example from hanging the entire evaluation run
        generated_holder = [""]
        def _generate():
            try:
                max_new_tokens = getattr(args, 'max_new_tokens', None) or cfg.DEFAULT_MAX_NEW_TOKENS
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs, max_new_tokens=max_new_tokens,
                        do_sample=False, eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        stopping_criteria=stopping_criteria,
                    )
                generated_holder[0] = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                ).strip()
            except Exception as e:
                print(f"  [WARN] Generation error on example {i+1}: {e}")

        import threading
        gen_thread = threading.Thread(target=_generate, daemon=True)
        gen_thread.start()
        gen_thread.join(timeout=120)   # 120-second per-example hard limit
        if gen_thread.is_alive():
            print(f"  [WARN] Example {i+1} timed out after 120s — skipping")

        generated = generated_holder[0]
        pred_sql = extract_sql(generated)

        # Database path
        db_id = ex.get("db_id", "")
        db_path = ex.get("db_path", "") or db_map.get(db_id, "")

        # Metrics
        gold_sql = ex["gold_sql"]
        is_ex = execution_match(pred_sql, gold_sql, db_path)
        is_em = exact_match(pred_sql, gold_sql)

        if is_ex:
            ex_correct += 1
        if is_em:
            em_correct += 1

        # Component analysis
        components = analyze_sql_components(pred_sql, gold_sql)
        for comp, match in components.items():
            component_totals[comp]["total"] += 1
            if match:
                component_totals[comp]["correct"] += 1

        # Difficulty analysis
        difficulty = ex.get("difficulty", "") or classify_difficulty(gold_sql)
        difficulty_stats[difficulty]["total"] += 1
        if is_ex:
            difficulty_stats[difficulty]["ex"] += 1
        if is_em:
            difficulty_stats[difficulty]["em"] += 1

        results.append({
            "idx": i,
            "db_id": db_id,
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "generated_raw": generated,
            "execution_match": is_ex,
            "exact_match": is_em,
            "difficulty": difficulty,
            "components": components,
        })

    eval_time = time.time() - t_start
    total = len(examples)

    # Aggregate
    ex_score = round(ex_correct / total * 100, 2) if total > 0 else 0
    em_score = round(em_correct / total * 100, 2) if total > 0 else 0

    component_scores = {}
    for comp, stats in sorted(component_totals.items()):
        n = stats["total"]
        component_scores[comp] = {
            "correct": stats["correct"],
            "total": n,
            "accuracy": round(stats["correct"] / n * 100, 2) if n > 0 else 0,
        }

    difficulty_breakdown = {}
    for diff in ["easy", "medium", "hard", "extra"]:
        if diff in difficulty_stats:
            s = difficulty_stats[diff]
            n = s["total"]
            difficulty_breakdown[diff] = {
                "total": n,
                "ex_correct": s["ex"],
                "ex_accuracy": round(s["ex"] / n * 100, 2) if n > 0 else 0,
                "em_correct": s["em"],
                "em_accuracy": round(s["em"] / n * 100, 2) if n > 0 else 0,
            }

    summary = {
        "model_type": args.model_type,
        "checkpoint": args.checkpoint_dir,
        "eval_split": args.eval_split,
        "total_examples": total,
        "execution_accuracy": ex_score,
        "exact_match": em_score,
        "ex_correct": ex_correct,
        "em_correct": em_correct,
        "component_scores": component_scores,
        "difficulty_breakdown": difficulty_breakdown,
        "eval_time_sec": round(eval_time, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    # Save
    os.makedirs(args.output_dir, exist_ok=True)

    results_path = os.path.join(args.output_dir, f"eval_results_{args.eval_split}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    summary_path = os.path.join(args.output_dir, f"eval_summary_{args.eval_split}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print results
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS ({args.eval_split})")
    print(f"{'='*60}")
    print(f"  Execution Accuracy: {ex_correct}/{total} = {ex_score}%")
    print(f"  Exact Match:        {em_correct}/{total} = {em_score}%")

    print(f"\n  Component scores:")
    for comp, scores in component_scores.items():
        print(f"    {comp:12s}: {scores['accuracy']}% ({scores['correct']}/{scores['total']})")

    print(f"\n  Difficulty breakdown:")
    for diff, stats in difficulty_breakdown.items():
        print(f"    {diff:10s}: EX={stats['ex_accuracy']}% EM={stats['em_accuracy']}% (n={stats['total']})")

    print(f"\n  Eval time: {eval_time / 60:.1f} min")
    print(f"  Results: {results_path}")
    print(f"  Summary: {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Spider Text-to-SQL accuracy"
    )
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="Path to the LoRA adapter checkpoint")
    parser.add_argument("--model_type", type=str, required=True,
                        choices=["bitnet", "qwen_4bit"],
                        help="Model type: bitnet or qwen_4bit")
    parser.add_argument("--data_dir", type=str, default=cfg.DEFAULT_DATA_DIR)
    parser.add_argument("--eval_split", type=str, default="dev",
                        choices=["val", "dev"],
                        help="Evaluation split: val (for sweeps) or dev (final)")
    parser.add_argument("--spider_db_dir", type=str,
                        default="/kaggle/input/spider/database",
                        help="Directory containing Spider SQLite databases")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: same as checkpoint parent)")
    parser.add_argument("--max_examples", type=int, default=300,
                        help="Max examples to evaluate (default: 300 for speed). Use 0 for all.")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max new tokens for generation (default: from config)")
    parser.add_argument("--max_seq_length", type=int, default=None,
                        help="Override max input sequence length (default: from config = 2048). "
                             "Use 512 for faster evaluation on T4.")

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = str(Path(args.checkpoint_dir).parent)

    evaluate(args)


if __name__ == "__main__":
    main()
