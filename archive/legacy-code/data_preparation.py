"""
Dataset preparation for NL2SQL Efficiency Benchmarking.
Processes Spider and BIRD datasets into a unified JSONL format with CREATE TABLE
DDL schema serialization, ready for fine-tuning all four model configurations.

Usage:
    python data_preparation.py \
        --spider_dir /kaggle/input/spider \
        --bird_dir /kaggle/input/bird-bench \
        --output_dir /kaggle/working/data

Output files:
    - spider_train.jsonl, spider_dev.jsonl
    - bird_train.jsonl, bird_dev.jsonl
    - combined_train.jsonl  (Spider train + BIRD train, shuffled)
    - stats.json            (token length distributions, truncation counts)
"""

import argparse
import json
import os
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Schema Extraction
# ---------------------------------------------------------------------------

def extract_schema_from_sqlite(db_path: str) -> str:
    """
    Extract CREATE TABLE DDL statements directly from a SQLite database.
    This is the most reliable method — it returns the exact DDL used to create
    the tables, including column types, constraints, and foreign keys.
    """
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
            # Clean up the DDL: normalize whitespace, ensure semicolon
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
    """
    Fallback: reconstruct DDL from Spider/BIRD tables.json metadata.
    Used when the SQLite database file isn't available.
    """
    db_entry = None
    for entry in tables_json:
        if entry["db_id"] == db_id:
            db_entry = entry
            break
    if db_entry is None:
        return ""

    table_names = db_entry["table_names_original"]
    column_names = db_entry["column_names_original"]  # [[table_idx, col_name], ...]
    column_types = db_entry["column_types"]
    primary_keys = set(db_entry.get("primary_keys", []))
    foreign_keys = db_entry.get("foreign_keys", [])

    # Group columns by table
    table_columns = defaultdict(list)
    for i, (table_idx, col_name) in enumerate(column_names):
        if table_idx == -1:  # skip the special "*" column
            continue
        col_type = column_types[i] if i < len(column_types) else "TEXT"
        is_pk = i in primary_keys
        table_columns[table_idx].append((col_name, col_type.upper(), is_pk))

    # Generate DDL per table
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

    # Foreign key comments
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

def find_database_file(db_id: str, search_dirs: list) -> str | None:
    """Recursively search for {db_id}.sqlite in the given directories."""
    for d in search_dirs:
        p = Path(d)
        if not p.exists():
            continue
        # Try exact match first (fast)
        candidate = p / db_id / f"{db_id}.sqlite"
        if candidate.exists():
            return str(candidate)
        # Recursive glob (slower fallback)
        for match in p.rglob(f"{db_id}.sqlite"):
            return str(match)
    return None


# ---------------------------------------------------------------------------
# Prompt Formatting
# ---------------------------------------------------------------------------

def format_prompt(schema: str, question: str, evidence: str = "") -> str:
    """Build the instruction prompt (without the target SQL)."""
    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = f"### Evidence:\n{evidence.strip()}\n\n"

    return (
        "### Task: Generate SQL query for the given question.\n\n"
        f"### Database Schema:\n{schema}\n\n"
        f"{evidence_section}"
        f"### Question:\n{question}\n\n"
        "### SQL:\n"
    )


def format_full_example(schema: str, question: str, sql: str,
                         evidence: str = "") -> str:
    """Build the full training text (prompt + target SQL)."""
    return format_prompt(schema, question, evidence) + sql.strip()


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------

def find_json_file(base_dir: str, candidates: list) -> str | None:
    """Find the first existing file from a list of relative path candidates."""
    for c in candidates:
        full = os.path.join(base_dir, c)
        if os.path.isfile(full):
            return full
    return None


def load_spider(spider_dir: str):
    """
    Load Spider dataset.

    Expected layout (flexible — the script searches for these files):
        spider_dir/
        ├── tables.json
        ├── train_spider.json   (or train.json)
        ├── dev.json
        └── database/
            ├── concert_singer/
            │   └── concert_singer.sqlite
            └── ...
    """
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

    # Find train/dev JSON files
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

    # Identify database directories
    db_search_dirs = [
        os.path.join(spider_dir, "database"),
        os.path.join(spider_dir, "spider", "database"),
        spider_dir,
    ]

    # Build schema cache
    schema_cache = {}

    def get_schema(db_id):
        if db_id in schema_cache:
            return schema_cache[db_id], find_database_file(db_id, db_search_dirs)
        # Try SQLite first
        db_file = find_database_file(db_id, db_search_dirs)
        if db_file:
            schema = extract_schema_from_sqlite(db_file)
            if schema:
                schema_cache[db_id] = schema
                return schema, db_file
        # Fallback to tables.json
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


def load_bird(bird_dir: str = "", bird_train_dir: str = "", bird_dev_dir: str = ""):
    """
    Load BIRD dataset.

    Expected layout (flexible):
        bird_dir/
        ├── train/
        │   ├── train.json
        │   └── train_databases/
        │       └── {db_id}/{db_id}.sqlite
        └── dev/
            ├── dev.json
            └── dev_databases/
                └── {db_id}/{db_id}.sqlite
    """
    # Resolve effective search roots for train and dev separately.
    # Priority: explicit --bird_train_dir / --bird_dev_dir > --bird_dir fallback.
    train_search_root = bird_train_dir or bird_dir
    dev_search_root   = bird_dev_dir   or bird_dir

    print(f"\n{'='*60}")
    print(f"Loading BIRD")
    print(f"  Train root: {train_search_root}")
    print(f"  Dev root:   {dev_search_root}")
    print(f"{'='*60}")

    # Find train JSON
    train_path = find_json_file(train_search_root, [
        "train/train.json",
        "train.json",
        "train/train_bird.json",
    ]) if train_search_root else None

    # Find dev JSON
    dev_path = find_json_file(dev_search_root, [
        "dev/dev.json",
        "dev.json",
        "dev/dev_bird.json",
    ]) if dev_search_root else None

    if not train_path:
        raise FileNotFoundError(
            f"Cannot find BIRD training data in {train_search_root!r}. "
            f"Expected train.json or train/train.json"
        )
    if not dev_path:
        print(f"  [WARN] BIRD dev data not found in {dev_search_root!r}.")
        print(f"  [WARN] bird_dev.jsonl will be empty — add dev data later for evaluation.")

    print(f"  Train file: {train_path}")
    if dev_path:
        print(f"  Dev file:   {dev_path}")

    with open(train_path) as f:
        train_data = json.load(f)
    dev_data = []
    if dev_path:
        with open(dev_path) as f:
            dev_data = json.load(f)

    print(f"  Raw train examples: {len(train_data)}")
    print(f"  Raw dev examples:   {len(dev_data)}")

    # Database search directories — cover both train and dev roots,
    # plus common nested layout variants used by different BIRD uploads.
    def _bird_search_candidates(root):
        """Return all plausible db subdirectory paths under a given root."""
        if not root:
            return []
        return [
            os.path.join(root, "train_databases"),
            os.path.join(root, "dev_databases"),
            os.path.join(root, "databases"),
            os.path.join(root, "train", "train_databases"),
            os.path.join(root, "dev", "dev_databases"),
            root,
        ]

    db_search_dirs = (
        _bird_search_candidates(train_search_root) +
        _bird_search_candidates(dev_search_root)
    )
    # Deduplicate while preserving order
    seen = set()
    db_search_dirs = [d for d in db_search_dirs if not (d in seen or seen.add(d))]

    # Find tables.json — check both roots, train tables first
    tables_json = []
    for root in [train_search_root, dev_search_root]:
        if not root:
            continue
        tables_path = find_json_file(root, [
            "train_tables.json",
            "dev_tables.json",
            "tables.json",
            "train/train_tables.json",
            "dev/dev_tables.json",
        ])
        if tables_path:
            print(f"  Found tables.json: {tables_path}")
            with open(tables_path) as f:
                tables_json = json.load(f)
            break  # one tables.json covers all databases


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
            sql = item.get("SQL", item.get("query", ""))
            evidence = item.get("evidence", "")
            schema, db_path = get_schema(db_id)
            if not schema:
                missing_schema += 1
                continue
            examples.append({
                "text": format_full_example(schema, question, sql, evidence),
                "prompt": format_prompt(schema, question, evidence),
                "db_id": db_id,
                "gold_sql": sql.strip(),
                "dataset": "bird",
                "db_path": db_path or "",
                "evidence": evidence,
                "difficulty": item.get("difficulty", ""),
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
# Token Statistics
# ---------------------------------------------------------------------------

def compute_token_stats(examples: list, tokenizer_name: str, max_seq_length: int):
    """Compute token length distribution and count truncated examples."""
    from transformers import AutoTokenizer

    print(f"\nComputing token statistics (tokenizer: {tokenizer_name})...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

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
    stats = {
        "count": n,
        "min": lengths_sorted[0],
        "max": lengths_sorted[-1],
        "mean": sum(lengths) / n,
        "median": lengths_sorted[n // 2],
        "p90": lengths_sorted[int(n * 0.9)],
        "p95": lengths_sorted[int(n * 0.95)],
        "p99": lengths_sorted[int(n * 0.99)],
        "truncated": truncated,
        "truncated_pct": round(truncated / n * 100, 2),
        "max_seq_length": max_seq_length,
    }
    return stats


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
        description="Prepare Spider + BIRD datasets for NL2SQL fine-tuning"
    )
    parser.add_argument(
        "--spider_dir", type=str, default="/kaggle/input/spider",
        help="Root directory of the Spider dataset",
    )
    # BIRD can be one combined dir OR two separate dirs (train + dev)
    parser.add_argument(
        "--bird_dir", type=str, default="",
        help="Root directory of the BIRD dataset (if train and dev are in the same place)",
    )
    parser.add_argument(
        "--bird_train_dir", type=str, default="",
        help="Root directory of the BIRD train split (overrides --bird_dir for train)",
    )
    parser.add_argument(
        "--bird_dev_dir", type=str, default="",
        help="Root directory of the BIRD dev split (overrides --bird_dir for dev)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="/kaggle/working/data",
        help="Output directory for processed JSONL files",
    )
    parser.add_argument(
        "--max_seq_length", type=int, default=2048,
        help="Max sequence length for token statistics",
    )
    parser.add_argument(
        "--tokenizer", type=str, default="Qwen/Qwen2.5-3B",
        help="Tokenizer for computing token length stats",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for shuffling combined training data",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    # Load datasets
    spider_train, spider_dev = load_spider(args.spider_dir)
    bird_train, bird_dev = load_bird(
        bird_dir=args.bird_dir,
        bird_train_dir=args.bird_train_dir,
        bird_dev_dir=args.bird_dev_dir,
    )

    # Save per-dataset splits
    save_jsonl(spider_train, os.path.join(args.output_dir, "spider_train.jsonl"))
    save_jsonl(spider_dev, os.path.join(args.output_dir, "spider_dev.jsonl"))
    save_jsonl(bird_train, os.path.join(args.output_dir, "bird_train.jsonl"))
    save_jsonl(bird_dev, os.path.join(args.output_dir, "bird_dev.jsonl"))

    # Combined training set (shuffled)
    combined_train = spider_train + bird_train
    random.shuffle(combined_train)
    save_jsonl(combined_train, os.path.join(args.output_dir, "combined_train.jsonl"))

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"  Spider train: {len(spider_train)}")
    print(f"  Spider dev:   {len(spider_dev)}")
    print(f"  BIRD train:   {len(bird_train)}")
    print(f"  BIRD dev:     {len(bird_dev)}")
    print(f"  Combined train: {len(combined_train)}")

    # Compute token statistics
    all_stats = {}
    for name, examples in [
        ("spider_train", spider_train),
        ("spider_dev", spider_dev),
        ("bird_train", bird_train),
        ("bird_dev", bird_dev),
        ("combined_train", combined_train),
    ]:
        if examples:
            stats = compute_token_stats(examples, args.tokenizer, args.max_seq_length)
            all_stats[name] = stats
            print(f"\n  {name}:")
            print(f"    Examples: {stats['count']}")
            print(f"    Token lengths: min={stats['min']}, max={stats['max']}, "
                  f"mean={stats['mean']:.0f}, median={stats['median']}")
            print(f"    P90={stats['p90']}, P95={stats['p95']}, P99={stats['p99']}")
            print(f"    Truncated (>{args.max_seq_length}): "
                  f"{stats['truncated']} ({stats['truncated_pct']}%)")

    # Save stats
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n  Stats saved to {stats_path}")
    print(f"\n{'='*60}")
    print("Data preparation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
