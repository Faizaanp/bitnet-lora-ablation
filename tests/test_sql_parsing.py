"""Tests for pure SQL parsing logic in evaluate_spider (no GPU needed)."""
from evaluate_spider import extract_sql, normalize_sql, classify_difficulty


class TestExtractSql:
    def test_plain_select(self):
        assert extract_sql("SELECT name FROM student;") == "SELECT name FROM student"

    def test_semicolon_terminates(self):
        assert extract_sql("SELECT id FROM t; extra junk") == "SELECT id FROM t"

    def test_stops_at_heading(self):
        out = extract_sql("SELECT a FROM b\n### Task: next thing")
        assert out == "SELECT a FROM b"

    def test_strips_markdown_fence(self):
        out = extract_sql("```sql\nSELECT 1\n```")
        assert out == "SELECT 1"

    def test_empty(self):
        assert extract_sql("") == ""

    def test_multiline_joins_lines(self):
        out = extract_sql("SELECT name\nFROM student\nWHERE id = 1")
        assert out == "SELECT name FROM student WHERE id = 1"

    def test_comment_break_after_content(self):
        out = extract_sql("SELECT a FROM t\n-- explanation\nSELECT b")
        assert out == "SELECT a FROM t"

    def test_E17_any_comment_line_breaks(self):
        """E17 B#18: ANY '--' line breaks extraction — a plain comment must
        not swallow the rest of the query (SQLite would comment it out)."""
        out = extract_sql("SELECT a FROM t\n-- plain note\nWHERE a = 1")
        assert out == "SELECT a FROM t"


class TestNormalizeSqlLiterals:
    """E17 B#12: string-literal case is semantically meaningful in SQL."""

    def test_literal_case_matters(self):
        assert normalize_sql("SELECT a FROM t WHERE n = 'France'") == \
               normalize_sql("SELECT A FROM T WHERE n = 'France'")
        assert normalize_sql("SELECT a FROM t WHERE n = 'FRANCE'") != \
               normalize_sql("SELECT a FROM t WHERE n = 'France'")

    def test_keyword_and_identifier_case_still_ignored(self):
        assert normalize_sql("SELECT A FROM T") == normalize_sql("select a from t")

    def test_escaped_quote_literals(self):
        a = normalize_sql("SELECT a FROM t WHERE n = 'O''Brien'")
        b = normalize_sql("SELECT a FROM t WHERE n = 'O''Brien'")
        assert a == b
        assert a != normalize_sql("SELECT a FROM t WHERE n = 'O''brien'")


class TestAnalyzeSqlComponents:
    """E17 B#8: vacuously-absent clauses are None, not True."""

    def test_both_absent_is_none(self):
        from evaluate_spider import analyze_sql_components
        comps = analyze_sql_components(
            "SELECT name FROM singer",          # no ORDER BY
            "SELECT name FROM singer",          # no ORDER BY
        )
        assert comps["order_by"] is None

    def test_present_in_gold_missing_in_pred_is_false(self):
        from evaluate_spider import analyze_sql_components
        comps = analyze_sql_components(
            "SELECT name FROM singer",
            "SELECT name FROM singer ORDER BY name",
        )
        assert comps["order_by"] is False

    def test_matching_clause_is_true(self):
        from evaluate_spider import analyze_sql_components
        comps = analyze_sql_components(
            "SELECT name FROM singer ORDER BY name",
            "SELECT name FROM singer ORDER BY name",
        )
        assert comps["order_by"] is True


class TestNormalizeSql:
    def test_lowercase_and_ws(self):
        assert normalize_sql("SELECT  A\nFROM  t ;") == "select a from t"

    def test_strips_trailing_semicolon(self):
        assert normalize_sql("select 1;") == "select 1"

    def test_symmetry(self):
        assert normalize_sql("SELECT A FROM T") == normalize_sql("select a from t;")


class TestClassifyDifficulty:
    def test_easy(self):
        assert classify_difficulty("SELECT name FROM singer") == "easy"

    def test_join_is_not_easy(self):
        d = classify_difficulty(
            "SELECT t1.name FROM singer AS t1 JOIN concert AS t2 "
            "ON t1.id = t2.singer_id"
        )
        assert d in ("medium", "hard")

    def test_set_op_is_hard_plus(self):
        d = classify_difficulty(
            "SELECT a FROM t1 INTERSECT SELECT b FROM t2"
        )
        assert d in ("hard", "extra")
