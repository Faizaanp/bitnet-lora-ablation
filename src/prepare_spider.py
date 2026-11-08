"""
Spider dataset preparation for the BitNet LoRA ablation study.

Key differences from the old data_preparation.py:
    - Spider ONLY (BIRD is out of scope per §26 of the plan)
    - Creates a deterministic 80/20 train/validation split from Spider train
    - Spider dev is reserved for final-only evaluation
    - Saves split metadata for reproducibility

Usage:
    python prepare_spider.py \\
        --spider_dir /kaggle/input/spider \\
        --output_dir /kaggle/working/data

Output:
    spider_train.jsonl    — 80% of Spider train (for training)
    spider_val.jsonl      — 20% of Spider train (for hyperparameter selection)
    spider_dev.jsonl      — Spider official dev (final evaluation only)
    split_info.json       — split metadata, sizes, seed, indices
    stats.json            — token length statistics
"""

import argparse
import json
import os
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

import config as cfg


# ---------------------------------------------------------------------------
# Schema Extraction (reused from existing data_preparation.py)
# ---------------------------------------------------------------------------

def extract_schema_from_sqlite(db_path: str) -> str:
    """Extract CREATE TABLE DDL from a SQLite database."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND sql IS NOT NULL "
            "ORDER BY name;"
        )
        statements = []
        for (sql,) in cursor.fetchall():
            sql = sql.strip()
            if not sql.endswith(";"):
                sql += ";"
            statements.append(sql)
        conn.close()
        return "\n\n".join(statements)
    except Exception as e:
        print(f"  [WARN] Failed to extract schema from {db_path}: {e}")
        return ""


def extract_schema_from_tables_json(tables_json: list, db_id: str) -> str:
    """Fallback: reconstruct DDL from Spider tables.json metadata."""
    db_entry = None
    for entry in tables_json:
        if entry["db_id"] == db_id:
            db_entry = entry
            break
    if db_entry is None:
        return ""

    table_names = db_entry["table_names_original"]
    column_names = db_entry["column_names_original"]
    column_types = db_entry["column_types"]
    primary_keys = set(db_entry.get("primary_keys", []))
    foreign_keys = db_entry.get("foreign_keys", [])

    table_columns = defaultdict(list)
    for i, (table_idx, col_name) in enumerate(column_names):
        if table_idx == -1:
            continue
        col_type = column_types[i] if i < len(column_types) else "TEXT"
        is_pk = i in primary_keys
        table_columns[table_idx].append((col_name, col_type.upper(), is_pk))

    ddl_parts = []
    for table_idx, table_name in enumerate(table_names):
        cols = table_columns.get(table_idx, [])
        col_defs = []
        for col_name, col_type, is_pk in cols:
            line = f"  {col_name} {col_type}"
            if is_pk:
                line += " PRIMARY KEY"
            col_defs.append(line)
        ddl = f"CREATE TABLE {table_name} (\n"
        ddl += ",\n".join(col_defs)
        ddl += "\n);"
        ddl_parts.append(ddl)

    fk_lines = []
    for col_idx_a, col_idx_b in foreign_keys:
        if col_idx_a < len(column_names) and col_idx_b < len(column_names):
            tidx_a, cname_a = column_names[col_idx_a]
            tidx_b, cname_b = column_names[col_idx_b]
            if tidx_a >= 0 and tidx_b >= 0:
                tname_a = table_names[tidx_a]
                tname_b = table_names[tidx_b]
                fk_lines.append(
                    f"-- {tname_a}.{cname_a} REFERENCES {tname_b}.{cname_b}"
                )

    schema = "\n\n".join(ddl_parts)
    if fk_lines:
        schema += "\n\n-- Foreign Keys:\n" + "\n".join(fk_lines)
    return schema


# ---------------------------------------------------------------------------
# Database File Discovery
# ---------------------------------------------------------------------------

def find_database_file(db_id: str, search_dirs: list):
    """Recursively search for {db_id}.sqlite."""
    for d in search_dirs:
        p = Path(d)
        if not p.exists():
            continue
        candidate = p / db_id / f"{db_id}.sqlite"
        if candidate.exists():
            return str(candidate)
        for match in p.rglob(f"{db_id}.sqlite"):
            return str(match)
    return None


def find_json_file(base_dir: str, candidates: list):
    """Find first existing file from candidate relative paths."""
    for c in candidates:
        full = os.path.join(base_dir, c)
        if os.path.isfile(full):
            return full
    return None


# ---------------------------------------------------------------------------
# Prompt Formatting
# ---------------------------------------------------------------------------

def format_prompt(schema: str, question: str) -> str:
    """Build the instruction prompt (without target SQL)."""
    return (
        "### Task: Generate SQL query for the given question.\n\n"
        f"### Database Schema:\n{schema}\n\n"
        f"### Question:\n{question}\n\n"
        "### SQL:\n"
    )


def format_full_example(schema: str, question: str, sql: str) -> str:
    """Build the full training text (prompt + target SQL)."""
    return format_prompt(schema, question) + sql.strip()


def stratified_sample_indices(examples: list, k: int, seed: int) -> list:
    """Deterministic, difficulty-stratified index selection (spec §5.1).

    Quota per difficulty tier = round(k * tier_share), redistributed so the
    total equals k EXACTLY (E17 B#13: the old single-tier drift fix could
    not always reach k). Selection within a tier uses seeded RNG over the
    tier's positional indices. Returns POSITIONS into `examples`.

    NOTE (E17 B#3): this Spider copy ships no gold `difficulty` labels, so
    every row lands in one tier and this degrades — by design and visibly,
    via the data_audit tier report — to a seeded random sample.
    """
    by_tier = {}
    for pos, ex in enumerate(examples):
        tier = ex.get("difficulty") or "unknown"
        by_tier.setdefault(tier, []).append(pos)

    total = len(examples)
    tiers = sorted(by_tier.keys())
    quotas = {}
    assigned = 0
    for tier in tiers:
        q = int(round(k * len(by_tier[tier]) / total))
        quotas[tier] = min(q, len(by_tier[tier]))
        assigned += quotas[tier]

    # Redistribute rounding drift across tiers with head-room until exact.
    # (round() can overshoot when tier shares don't divide k cleanly.)
    guard = 0
    while assigned != k and guard < 10 * len(tiers) + 10:
        guard += 1
        progressed = False
        for tier in tiers:
            if assigned == k:
                break
            if assigned < k:
                room = len(by_tier[tier]) - quotas[tier]
                if room > 0:
                    quotas[tier] += 1
                    assigned += 1
                    progressed = True
            else:
                if quotas[tier] > 0:
                    quotas[tier] -= 1
                    assigned -= 1
                    progressed = True
        if not progressed:
            break
    if assigned != k:
        raise RuntimeError(
            f"cannot draw exactly k={k} from tiers {by_tier} — quotas "
            f"sum to {assigned}"
        )

    rng = random.Random(seed)
    picked = []
    for tier in tiers:
        tier_positions = sorted(by_tier[tier])
        picked.extend(rng.sample(tier_positions, quotas[tier]))
    assert len(picked) == k, f"sample drew {len(picked)}, expected {k}"
    return sorted(picked)


# ---------------------------------------------------------------------------
# Spider Loading
# ---------------------------------------------------------------------------

def load_spider(spider_dir: str):
    """Load Spider dataset from local directory."""
    print(f"\n{'='*60}")
    print(f"Loading Spider from: {spider_dir}")
    print(f"{'='*60}")

    # Find tables.json
    tables_path = find_json_file(spider_dir, [
        "tables.json",
        "spider/tables.json",
    ])
    tables_json = []
    if tables_path:
        print(f"  Found tables.json: {tables_path}")
        with open(tables_path) as f:
            tables_json = json.load(f)
    else:
        print("  [WARN] tables.json not found — will extract schemas from SQLite")

    # Find train/dev JSON
    train_path = find_json_file(spider_dir, [
        "train_spider.json",
        "train.json",
        "spider/train_spider.json",
        "spider/train.json",
    ])
    dev_path = find_json_file(spider_dir, [
        "dev.json",
        "spider/dev.json",
    ])

    if not train_path:
        raise FileNotFoundError(
            f"Cannot find Spider training data in {spider_dir}. "
            f"Expected train_spider.json or train.json"
        )
    if not dev_path:
        raise FileNotFoundError(
            f"Cannot find Spider dev data in {spider_dir}. "
            f"Expected dev.json"
        )

    print(f"  Train file: {train_path}")
    print(f"  Dev file:   {dev_path}")

    with open(train_path) as f:
        train_data = json.load(f)
    with open(dev_path) as f:
        dev_data = json.load(f)

    print(f"  Raw train examples: {len(train_data)}")
    print(f"  Raw dev examples:   {len(dev_data)}")

    # Database search directories
    db_search_dirs = [
        os.path.join(spider_dir, "database"),
        os.path.join(spider_dir, "spider", "database"),
        spider_dir,
    ]

    schema_cache = {}

    def get_schema(db_id):
        if db_id in schema_cache:
            return schema_cache[db_id], find_database_file(db_id, db_search_dirs)
        db_file = find_database_file(db_id, db_search_dirs)
        if db_file:
            schema = extract_schema_from_sqlite(db_file)
            if schema:
                schema_cache[db_id] = schema
                return schema, db_file
        if tables_json:
            schema = extract_schema_from_tables_json(tables_json, db_id)
            schema_cache[db_id] = schema
            return schema, db_file
        schema_cache[db_id] = ""
        return "", db_file

    def process_examples(raw_data, split_name):
        examples = []
        missing_schema = 0
        for item in raw_data:
            db_id = item["db_id"]
            question = item["question"]
            sql = item.get("query", item.get("SQL", ""))
            schema, db_path = get_schema(db_id)
            if not schema:
                missing_schema += 1
                continue
            examples.append({
                "text": format_full_example(schema, question, sql),
                "prompt": format_prompt(schema, question),
                "db_id": db_id,
                "gold_sql": sql.strip(),
                "difficulty": item.get("difficulty", ""),
                "dataset": "spider",
                "db_path": db_path or "",
            })
        if missing_schema > 0:
            print(f"  [WARN] {split_name}: {missing_schema} examples skipped (missing schema)")
        return examples

    train_examples = process_examples(train_data, "train")
    dev_examples = process_examples(dev_data, "dev")
    print(f"  Processed train: {len(train_examples)}")
    print(f"  Processed dev:   {len(dev_examples)}")
    return train_examples, dev_examples


# ---------------------------------------------------------------------------
# Train/Validation Split
# ---------------------------------------------------------------------------

def create_train_val_split(all_train: list, val_ratio: float, seed: int):
    """
    Create a fixed 80/20 train/validation split.

    The split is deterministic: same seed always produces the same split.
    This is critical — every experiment must use the identical split.
    """
    print(f"\nCreating train/validation split...")
    print(f"  Total examples: {len(all_train)}")
    print(f"  Validation ratio: {val_ratio}")
    print(f"  Seed: {seed}")

    # Shuffle indices (not the data itself, so we can record which indices went where)
    indices = list(range(len(all_train)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_point = int(len(indices) * (1 - val_ratio))
    train_indices = sorted(indices[:split_point])
    val_indices = sorted(indices[split_point:])

    train_split = [all_train[i] for i in train_indices]
    val_split = [all_train[i] for i in val_indices]

    # Verify no overlap
    assert len(set(train_indices) & set(val_indices)) == 0, "Train/val overlap detected!"
    assert len(train_split) + len(val_split) == len(all_train), "Split size mismatch!"

    # Count unique db_ids in each split
    train_dbs = set(ex["db_id"] for ex in train_split)
    val_dbs = set(ex["db_id"] for ex in val_split)

    print(f"  Train: {len(train_split)} examples, {len(train_dbs)} unique databases")
    print(f"  Val:   {len(val_split)} examples, {len(val_dbs)} unique databases")
    print(f"  Databases in both: {len(train_dbs & val_dbs)}")

    split_info = {
        "total_examples": len(all_train),
        "train_size": len(train_split),
        "val_size": len(val_split),
        "val_ratio": val_ratio,
        "seed": seed,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "train_db_ids": sorted(train_dbs),
        "val_db_ids": sorted(val_dbs),
    }

    return train_split, val_split, split_info


# ---------------------------------------------------------------------------
# Token Statistics
# ---------------------------------------------------------------------------

def compute_token_stats(examples: list, tokenizer_name: str, max_seq_length: int):
    """Compute token length distribution."""
    from transformers import AutoTokenizer

    print(f"\nComputing token statistics (tokenizer: {tokenizer_name})...")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, trust_remote_code=True, fix_mistral_regex=True
    )

    lengths = []
    truncated = 0
    for ex in examples:
        token_ids = tokenizer.encode(ex["text"], add_special_tokens=True)
        length = len(token_ids)
        lengths.append(length)
        if length > max_seq_length:
            truncated += 1

    if not lengths:
        return {"count": 0}

    lengths_sorted = sorted(lengths)
    n = len(lengths_sorted)
    return {
        "count": n,
        "min": lengths_sorted[0],
        "max": lengths_sorted[-1],
        "mean": round(sum(lengths) / n, 1),
        "median": lengths_sorted[n // 2],
        "p90": lengths_sorted[int(n * 0.9)],
        "p95": lengths_sorted[int(n * 0.95)],
        "p99": lengths_sorted[int(n * 0.99)],
        "truncated": truncated,
        "truncated_pct": round(truncated / n * 100, 2),
        "max_seq_length": max_seq_length,
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def save_jsonl(examples: list, filepath: str):
    """Save examples as JSONL."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"  Saved {len(examples)} examples to {filepath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Spider dataset for BitNet LoRA ablation study"
    )
    parser.add_argument(
        "--spider_dir", type=str, default=cfg.DEFAULT_SPIDER_DIR,
        help="Root directory of the Spider dataset",
    )
    parser.add_argument(
        "--output_dir", type=str, default=cfg.DEFAULT_DATA_DIR,
        help="Output directory for processed JSONL files",
    )
    parser.add_argument(
        "--val_ratio", type=float, default=cfg.VALIDATION_RATIO,
        help="Fraction of Spider train to hold out for validation (default: 0.20)",
    )
    parser.add_argument(
        "--val_seed", type=int, default=cfg.VALIDATION_SEED,
        help="Random seed for train/val split (default: 42, NEVER change after first run)",
    )
    parser.add_argument(
        "--max_seq_length", type=int, default=cfg.DEFAULT_MAX_SEQ_LENGTH,
        help="Max sequence length for token statistics",
    )
    parser.add_argument(
        "--tokenizer", type=str, default=cfg.BITNET_MODEL_ID,
        help="Tokenizer for computing token length stats",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load Spider
    all_train, dev = load_spider(args.spider_dir)

    # Create train/val split
    train, val, split_info = create_train_val_split(
        all_train, args.val_ratio, args.val_seed
    )

    # Save splits
    save_jsonl(train, os.path.join(args.output_dir, "spider_train.jsonl"))
    save_jsonl(val, os.path.join(args.output_dir, "spider_val.jsonl"))
    save_jsonl(dev, os.path.join(args.output_dir, "spider_dev.jsonl"))

    # Save split info (for reproducibility)
    split_path = os.path.join(args.output_dir, "split_info.json")
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"  Split info saved to {split_path}")

    # Fixed hyperparameter-selection sample (spec §5.1) — NEVER regenerate
    val_examples = []
    with open(os.path.join(args.output_dir, "spider_val.jsonl")) as f:
        for line in f:
            if line.strip():
                val_examples.append(json.loads(line))

    picked = stratified_sample_indices(
        val_examples, cfg.VAL_SAMPLE_SIZE, seed=cfg.VAL_SAMPLE_SEED
    )
    # E17 B#3: make stratification REALITY visible — this Spider copy ships
    # no gold difficulty labels, so the sample is a seeded random draw, not
    # a stratified one. Record tier counts so the paper can't claim more.
    tiers_seen = {}
    for ex in val_examples:
        tiers_seen[ex.get("difficulty") or "unknown"] = \
            tiers_seen.get(ex.get("difficulty") or "unknown", 0) + 1
    sample_tiers = {}
    for i in picked:
        t = val_examples[i].get("difficulty") or "unknown"
        sample_tiers[t] = sample_tiers.get(t, 0) + 1
    sample_path = os.path.join(args.output_dir, "val_sample_100.jsonl")
    with open(sample_path, "w", encoding="utf-8") as f:
        for i in picked:
            f.write(json.dumps(val_examples[i], ensure_ascii=False) + "\n")

    manifest = {
        "source_split": "val",
        "size": len(picked),
        "seed": cfg.VAL_SAMPLE_SEED,
        "indices": picked,
        "stratified": len(tiers_seen) > 1,
        "note": "fixed once; NEVER regenerate — comparability (spec 5.1)",
    }
    with open(os.path.join(args.output_dir, "sample_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Fixed eval sample: {len(picked)} -> {sample_path}")
    print(f"  Manifest: sample_manifest.json")
    if len(tiers_seen) > 1:
        print(f"  Val tiers: {tiers_seen} -> sample tiers: {sample_tiers}")
    else:
        print(f"  [WARN] no gold difficulty labels in this Spider copy — "
              f"sample is a seeded random draw, NOT stratified (findings-v2 "
              f"B#3); difficulty tables in the paper are heuristic")

    dev_count = 0
    with open(os.path.join(args.output_dir, "spider_dev.jsonl")) as f:
        for line in f:
            if line.strip():
                dev_count += 1
    audit = {
        "train": len(train), "val": len(val), "dev": dev_count,
        "sample": len(picked),
        "dev_size_matches_constant": dev_count == cfg.FULL_DEV_SIZE,
        "val_tiers": tiers_seen,
        "sample_tiers": sample_tiers,
        "stratified": len(tiers_seen) > 1,
    }
    with open(os.path.join(args.output_dir, "data_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(f"  Data audit: {json.dumps(audit)}")

    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"  Spider train (full): {len(all_train)}")
    print(f"  → Training set:      {len(train)} ({100 - args.val_ratio*100:.0f}%)")
    print(f"  → Validation set:    {len(val)} ({args.val_ratio*100:.0f}%)")
    print(f"  Spider dev (final):  {len(dev)}")

    # Token statistics
    all_stats = {}
    for name, examples in [
        ("spider_train", train),
        ("spider_val", val),
        ("spider_dev", dev),
    ]:
        if examples:
            stats = compute_token_stats(examples, args.tokenizer, args.max_seq_length)
            all_stats[name] = stats
            print(f"\n  {name}:")
            print(f"    Examples: {stats['count']}")
            print(f"    Token lengths: min={stats['min']}, max={stats['max']}, "
                  f"mean={stats['mean']}, median={stats['median']}")
            print(f"    P90={stats['p90']}, P95={stats['p95']}, P99={stats['p99']}")
            print(f"    Truncated (>{args.max_seq_length}): "
                  f"{stats['truncated']} ({stats['truncated_pct']}%)")

    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n  Stats saved to {stats_path}")

    print(f"\n{'='*60}")
    print("Data preparation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
