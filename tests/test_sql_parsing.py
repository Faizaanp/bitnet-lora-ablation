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
