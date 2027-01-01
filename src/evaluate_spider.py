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

from sql_logic import normalize_sql, extract_sql, classify_difficulty  # noqa: F401

import torch
from peft import PeftModel
from peft_torchao_guard import apply_guard as _apply_peft_torchao_guard

_apply_peft_torchao_guard()   # findings-v2 E11: peft 0.21 hard-raises on Colab's torchao 0.10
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

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def execution_match(pred_sql: str, gold_sql: str, db_path: str):
    """Execute both queries and compare result sets. Timeout after 5 seconds.

    Returns True / False, or None on timeout (E17 B#7) — callers must treat
    None as its own category, never as a plain incorrect answer.
    """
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
    if t.is_alive():
        # E17 B#7: distinguish timeout from a genuine wrong result — a
        # timed-out query is scored separately (never silently "incorrect").
        return None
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

        # Both absent → None: vacuous match, excluded from accuracy (E17 B#8)
        if not pred_clause and not gold_clause:
            components[clause_key] = None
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
# Model Loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_dir: str, model_type: str, zero_shot=False, engine="eager",
               base_model_dir=None, adapter_quant_bits=None):
    """Load base model + LoRA adapter.

    base_model_dir overrides the HF model id for the base weights (used by
    escape path A2, a merged BF16 directory). adapter_quant_bits fake-quantizes
    the LoRA A/B matrices after loading (escape path A4).
    """
    print(f"\nLoading {model_type} model with LoRA from {checkpoint_dir}...")

    # T4 (Turing, compute 7.5) does NOT support bfloat16 in hardware.
    # Using bfloat16 causes GPU driver-level stalls during generation.
    # Use float16 on T4; bfloat16 only on Ampere+ (A100, L4, etc.)
    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype  = torch.bfloat16 if bf16_supported else torch.float16
    print(f"  bf16 supported: {bf16_supported} → using {compute_dtype}")

    if model_type == "bitnet":
        model_id = base_model_dir or cfg.BITNET_MODEL_ID
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True)
    elif model_type == "qwen_4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.QWEN_MODEL_ID, quantization_config=bnb_config,
            dtype=torch.bfloat16, device_map="auto",
            attn_implementation="eager", trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.QWEN_MODEL_ID, trust_remote_code=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    if not zero_shot:
        model = PeftModel.from_pretrained(model, checkpoint_dir)
        if adapter_quant_bits:
            from escape_paths import apply_adapter_quantization
            qstats = apply_adapter_quantization(model, int(adapter_quant_bits))
            print(f"  [A4] adapter fake-quantized to int{adapter_quant_bits}: "
                  f"{qstats}")
    model.eval()
    if engine == "compile" and torch.cuda.is_available():
        try:
            model = torch.compile(model, dynamic=True)
            print("  torch.compile ENABLED for evaluation")
        except Exception as e:  # noqa: BLE001
            print(f"  [WARN] torch.compile failed ({e}); staying eager")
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

    model, tokenizer = load_model(
        args.checkpoint_dir, args.model_type,
        zero_shot=getattr(args, "zero_shot", False), engine=args.engine,
        base_model_dir=getattr(args, "base_model_dir", None),
        adapter_quant_bits=getattr(args, "adapter_quant_bits", None),
    )

    # Escape-path subset evaluation (A1-A4): a fixed JSONL file overrides the
    # split; output artifacts are labelled with eval_split_label (e.g.
    # subset300) so they never collide with full-dev summaries.
    if getattr(args, "eval_jsonl", None):
        with open(args.eval_jsonl, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]
        args.eval_split = getattr(args, "eval_split_label", None) or "subset300"
        print(f"  Escape subset: {len(examples)} examples from "
              f"{args.eval_jsonl} (label={args.eval_split})")
        db_map = build_db_path_map([args.spider_db_dir])
        return _run_evaluation(args, model, tokenizer, examples, db_map)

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

    # v2 sampling discipline (spec §5.1/5.2):
    #   --max_examples 0        → full split (full-dev finals)
    #   --use_sample_manifest   → the locked 100-example selection file (val!)
    #   --max_examples N        → first N in file order (smoke runs only)
    if getattr(args, "use_sample_manifest", False):
        sample_path = os.path.join(args.data_dir, "val_sample_100.jsonl")
        with open(sample_path) as f:
            examples = [json.loads(l) for l in f if l.strip()]
        # E17 B#1: the manifest is the VAL sample — force the split label so
        # artifacts are named/evaluated as val, never mislabeled as dev.
        args.eval_split = "val"
        print(f"  Locked val sample: {len(examples)} examples "
              f"from {sample_path}")
    elif args.max_examples and args.max_examples < len(examples):
        examples = examples[: args.max_examples]
        print(f"  [SMOKE] first {len(examples)} examples — NOT for paper "
              f"numbers (spec 5.1)")
    else:
        print(f"  Evaluating on FULL split: {len(examples)} examples "
              f"({args.eval_split})")

    # Build database path map
    db_map = build_db_path_map([args.spider_db_dir])
    print(f"  Found {len(db_map)} databases")
    return _run_evaluation(args, model, tokenizer, examples, db_map)


def _run_evaluation(args, model, tokenizer, examples, db_map):
    """Generate + score `examples` with an already loaded model.

    E122: each completed row is appended to
    ``eval_results_<split>.partial.jsonl`` and reloaded on restart so a long
    full-dev evaluation survives a Colab runtime reclaim without starting over.
    """
    # Generate + evaluate
    results = []
    ex_correct = 0
    em_correct = 0
    timeouts = 0          # E17 B#7: 5-second execution timeouts (own category)
    db_missing = 0        # E17 B#6: rows whose db could not be resolved
    component_totals = defaultdict(lambda: {"correct": 0, "total": 0, "vacuous": 0})
    difficulty_stats = defaultdict(lambda: {"total": 0, "ex": 0, "em": 0})
    os.makedirs(args.output_dir, exist_ok=True)
    partial_path = os.path.join(
        args.output_dir, f"eval_results_{args.eval_split}.partial.jsonl")
    if os.path.isfile(partial_path):
        with open(partial_path, encoding="utf-8") as pf:
            for line in pf:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001 - truncated trailing line
                    break
                idx = row.get("idx")
                if idx != len(results) or idx >= len(examples):
                    break
                if examples[idx].get("gold_sql") != row.get("gold_sql"):
                    break
                results.append(row)
        if results:
            for r in results:
                is_ex = bool(r.get("execution_match"))
                is_em = bool(r.get("exact_match"))
                ex_correct += int(is_ex)
                em_correct += int(is_em)
                timeouts += int(bool(r.get("ex_timeout")))
                db_missing += int(not r.get("db_path_resolved", True))
                for comp, match in (r.get("components") or {}).items():
                    component_totals[comp]["total"] += 1
                    if match is True:
                        component_totals[comp]["correct"] += 1
                    elif match is None:
                        component_totals[comp]["vacuous"] += 1
                diff = r.get("difficulty", "") or "unknown"
                difficulty_stats[diff]["total"] += 1
                if is_ex:
                    difficulty_stats[diff]["ex"] += 1
                if is_em:
                    difficulty_stats[diff]["em"] += 1
            print(f"  [resume] loaded {len(results)}/{len(examples)} "
                  f"partial rows from {partial_path}")
    resumed_n = len(results)

    t_start = time.time()
    stopping_criteria = get_sql_stopping_criteria(tokenizer)
    for i, ex in enumerate(examples):
        if i < len(results):
            continue
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t_start
            done_now = max(1, i + 1 - len(results))
            rate = done_now / elapsed if elapsed > 0 else 0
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
        # Metrics
        gold_sql = ex["gold_sql"]
        # E17 B#6: prefer a resolvable path — the baked-in db_path is
        # machine-specific (Kaggle/local) and silently scored EX=0 on Colab.
        db_path = ex.get("db_path", "")
        if not (db_path and os.path.exists(db_path)):
            db_path = db_map.get(db_id, "")
        ex_result = execution_match(pred_sql, gold_sql, db_path)
        # E17 B#7: None == 5-second execution timeout — its own category,
        # counted separately and never silently folded into "incorrect"
        ex_timeout = ex_result is None
        is_ex = ex_result is True
        if not db_path:
            db_missing += 1
        is_em = exact_match(pred_sql, gold_sql)

        if is_ex:
            ex_correct += 1
        if is_em:
            em_correct += 1
        if ex_timeout:
            timeouts += 1

        # Component analysis
        components = analyze_sql_components(pred_sql, gold_sql)
        for comp, match in components.items():
            component_totals[comp]["total"] += 1
            if match:
                component_totals[comp]["correct"] += 1
            elif match is None:
                # E17 B#8: clause in neither query — vacuous, report separately
                component_totals[comp]["vacuous"] += 1

        # Difficulty analysis
        difficulty = ex.get("difficulty", "") or classify_difficulty(gold_sql)
        difficulty_stats[difficulty]["total"] += 1
        if is_ex:
            difficulty_stats[difficulty]["ex"] += 1
        if is_em:
            difficulty_stats[difficulty]["em"] += 1

        row = {
            "idx": i,
            "question": ex.get("question", "")[:200],
            "prompt_chars": len(ex["prompt"]),
            "db_id": db_id,
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "generated_raw": generated,
            "execution_match": is_ex,
            "ex_timeout": ex_timeout,
            "exact_match": is_em,
            "difficulty": difficulty,
            "db_path_resolved": bool(db_path),
            "components": components,
        }
        results.append(row)
        with open(partial_path, "a", encoding="utf-8") as pf:
            pf.write(json.dumps(row) + "\n")

    eval_time = time.time() - t_start
    total = len(examples)

    # Aggregate
    ex_score = round(ex_correct / total * 100, 2) if total > 0 else 0
    em_score = round(em_correct / total * 100, 2) if total > 0 else 0

    component_scores = {}
    vacuous_counts = {}
    for comp, stats in sorted(component_totals.items()):
        n = stats["total"]
        vac = stats.get("vacuous", 0)
        vacuous_counts[comp] = vac
        # E17 B#8: accuracy over non-vacuous rows only — "having 99% correct"
        # was an artifact of clauses present in NEITHER query.
        denom = n - vac
        component_scores[comp] = {
            "correct": stats["correct"],
            "total": n,
            "vacuous": vac,
            "accuracy": round(stats["correct"] / denom * 100, 2) if denom > 0 else 0,
        }

    # E17 B#14: reconcile tiers to the full example count — non-canonical
    # labels (this Spider copy ships none; heuristic fills in) land in
    # "unknown" instead of vanishing from the table.
    difficulty_breakdown = {}
    for diff in list(difficulty_stats.keys()):
        s = difficulty_stats[diff]
        n = s["total"]
        difficulty_breakdown[diff] = {
            "total": n,
            "ex_correct": s["ex"],
            "ex_accuracy": round(s["ex"] / n * 100, 2) if n > 0 else 0,
            "em_correct": s["em"],
            "em_accuracy": round(s["em"] / n * 100, 2) if n > 0 else 0,
        }
    tier_total = sum(s["total"] for s in difficulty_breakdown.values())
    if tier_total != total:
        raise RuntimeError(
            f"difficulty tiers cover {tier_total}/{total} examples — "
            f"unreconciled label set"
        )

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
        "component_vacuous_counts": vacuous_counts,
        "difficulty_breakdown": difficulty_breakdown,
        # E17 B#3: this Spider copy has no gold difficulty labels; tiers are
        # the documented heuristic — state it in the artifact.
        "difficulty_source": "heuristic classify_difficulty (Spider copy ships no gold labels)",
        "eval_time_sec": round(eval_time, 1),
        "resumed_rows": resumed_n,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    summary.update({
        "engine": args.engine,
        "zero_shot": bool(getattr(args, "zero_shot", False)),
        "base_model_dir": getattr(args, "base_model_dir", None),
        "adapter_quant_bits": getattr(args, "adapter_quant_bits", None),
        "eval_jsonl": getattr(args, "eval_jsonl", None),
        "seed": getattr(args, "seed", None),
        "run_label": args.run_label,
        "checkpoint": args.checkpoint_dir,
        "torch_version": torch.__version__,
        # E17 B#1/B#7 provenance
        "used_sample_manifest": bool(getattr(args, "use_sample_manifest", False)),
        "sample_size": total if getattr(args, "use_sample_manifest", False) else None,
        "ex_timeouts": timeouts,
        "db_missing": db_missing,
    })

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
    parser.add_argument("--max_examples", type=int, default=0,
                        help="Max examples to evaluate (default: 300 for speed). Use 0 for all.")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max new tokens for generation (default: from config)")
    parser.add_argument("--max_seq_length", type=int, default=None,
                        help="Override max input sequence length (default: from config = 2048). "
                             "Use 512 for faster evaluation on T4.")
    parser.add_argument("--use_sample_manifest", action="store_true",
                        help="evaluate on the locked val_sample_100.jsonl")
    parser.add_argument("--engine", default="eager",
                        choices=["eager", "compile"],
                        help="inference engine for generation (spec §6)")
    parser.add_argument("--zero_shot", action="store_true",
                        help="evaluate base model WITHOUT LoRA adapter")
    parser.add_argument("--seed", type=int, default=None,
                        help="recorded into summary for multi-seed bookkeeping")
    parser.add_argument("--run_label", default="",
                        help="free-form label recorded into summary")
    parser.add_argument("--base_model_dir", default=None,
                        help="escape path A2: load base weights from this local "
                             "merged BF16 directory instead of the HF id")
    parser.add_argument("--adapter_quant_bits", type=int, default=None,
                        help="escape path A4: fake-quantize LoRA A/B to this "
                             "bit width after loading the adapter")
    parser.add_argument("--eval_jsonl", default=None,
                        help="evaluate this JSONL file instead of a split "
                             "(used for the seed-locked escape subset)")
    parser.add_argument("--eval_split_label", default=None,
                        help="artifact label used with --eval_jsonl")

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = str(Path(args.checkpoint_dir).parent)

    evaluate(args)


if __name__ == "__main__":
    main()
