"""Pure SQL parsing/normalization/classification logic.

Import-light on purpose: no torch/transformers — unit-testable on any
machine. evaluate_spider.py re-exports these names; all callers unchanged.
"""
import re


def normalize_sql(sql: str) -> str:
    """Normalize SQL for exact-match comparison.

    E17 B#12: quoted string literals are compared CASE-SENSITIVELY (masked
    out before lowercasing) — v1's blanket .lower() credited 'FRANCE' as a
    match for gold 'France' on every row containing a literal (~12% of dev),
    inflating EM and the EX-EM gap.
    """
    if sql is None:
        return ""
    sql = sql.strip()
    literals = []

    def _mask(m):
        literals.append(m.group(0))
        return f"\x00{len(literals) - 1}\x00"

    masked = re.sub(r"'[^']*'", _mask, sql)
    masked = masked.lower()
    for i, lit in enumerate(literals):
        masked = masked.replace(f"\x00{i}\x00", lit)
    masked = masked.rstrip(";").strip()
    masked = re.sub(r"\s+", " ", masked)
    return masked


def extract_sql(generated_text: str) -> str:
    """Extract SQL from generated text, handling extra output."""
    if not generated_text:
        return ""
    text = generated_text.strip()
    # strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if ";" in text:
        text = text.split(";")[0].strip()
    sql_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("###") or line.startswith("--"):
            # E17 B#18: break on ANY comment line, not only "explanation"
            # comments — a plain "-- note" line would otherwise comment out
            # the remainder of the query when re-executed.
            break
        sql_lines.append(line)
    return " ".join(sql_lines).strip()


def classify_difficulty(gold_sql: str) -> str:
    """Approximate Spider difficulty from SQL structure."""
    sql = gold_sql.upper()
    has_join = " JOIN " in sql
    from_pos = sql.find("FROM")
    has_subquery = "SELECT" in sql[from_pos:] if from_pos != -1 else False
    complexity = 0
    if has_join:
        complexity += 1
    if has_subquery:
        complexity += 1
    if "GROUP BY" in sql:
        complexity += 1
    if "HAVING" in sql:
        complexity += 1
    if "ORDER BY" in sql:
        complexity += 0.5
    if any(op in sql for op in ["INTERSECT", "UNION", "EXCEPT"]):
        complexity += 2
    if sql.count("SELECT") >= 3:
        complexity += 2
    if sql.count(" JOIN ") >= 2:
        complexity += 1
    if complexity <= 0.5:
        return "easy"
    if complexity <= 2:
        return "medium"
    if complexity <= 4:
        return "hard"
    return "extra"
