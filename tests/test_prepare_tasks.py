"""Tests for Phase-3 multi-task data prep (src/prepare_tasks.py).

Covers the pure conversion and scoring logic — no dataset download, no GPU.
These pin the two facts the transfer study depends on: the prompt skeleton is
byte-compatible with the trainers' response template, and the metrics are
exact (entity F1 on span+type, classification on normalised label equality).
"""
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import prepare_tasks as pt


class TestSpanConversion:
    def test_bio_spans_merge(self):
        ents = pt.spans_to_entities(
            ["John", "Smith", "works", "at", "Google", "."],
            ["B-PER", "I-PER", "O", "O", "B-ORG", "O"])
        assert ents == [{"type": "PER", "text": "John Smith"},
                       {"type": "ORG", "text": "Google"}]

    def test_adjacent_same_type_b_restarts(self):
        ents = pt.spans_to_entities(["A", "B"], ["B-PER", "B-PER"])
        assert [e["text"] for e in ents] == ["A", "B"]

    def test_i_without_b_opens_span(self):
        ents = pt.spans_to_entities(["Paris"], ["I-LOC"])
        assert ents == [{"type": "LOC", "text": "Paris"}]

    def test_all_o_is_empty(self):
        assert pt.spans_to_entities(["a", "b"], ["O", "O"]) == []


class TestDetok:
    def test_punctuation_attaches(self):
        assert pt._tokens_to_text(["Hello", ",", "world", "."]) == "Hello, world."

    def test_open_paren_attaches_forward(self):
        assert pt._tokens_to_text(["(", "a", ")"]) == "(a)"


class TestExtractionExample:
    def test_prompt_ends_with_output_template(self):
        ex = pt.format_extraction_example(["Paris", "is", "big"],
                                          ["B-LOC", "O", "O"])
        assert ex["prompt"].endswith(pt.RESPONSE_TEMPLATE)
        assert ex["text"] == ex["prompt"] + ex["gold"]
        # trainers receive this marker via --response_template (E25); the
        # template must be findable inside text for completion-only masking
        assert pt.RESPONSE_TEMPLATE in ex["text"]

    def test_gold_is_valid_json(self):
        ex = pt.format_extraction_example(["Paris"], ["B-LOC"])
        assert json.loads(ex["gold"]) == {"entities": [{"type": "LOC", "text": "Paris"}]}


class TestExtractionParsing:
    def test_parses_code_fenced_json(self):
        gen = 'Sure:\n```json\n{"entities": [{"type":"loc","text":"Paris"}]}\n```'
        assert pt.parse_extraction_prediction(gen) == [
            {"type": "LOC", "text": "Paris"}]

    def test_invalid_returns_none(self):
        assert pt.parse_extraction_prediction("no json here") is None
        assert pt.parse_extraction_prediction("") is None

    def test_drops_malformed_items(self):
        gen = '{"entities": [{"type":"PER","text":"A"}, {"bad":1}]}'
        assert pt.parse_extraction_prediction(gen) == [{"type": "PER", "text": "A"}]


class TestEntityPRF:
    def test_perfect(self):
        g = [{"type": "PER", "text": "John Smith"}]
        r = pt.entity_prf(g, g)
        assert (r["precision"], r["recall"], r["f1"]) == (1.0, 1.0, 1.0)

    def test_type_mismatch_is_not_a_match(self):
        g = [{"type": "PER", "text": "X"}]
        p = [{"type": "ORG", "text": "X"}]
        r = pt.entity_prf(g, p)
        assert r["tp"] == 0 and r["f1"] == 0.0

    def test_partial_boundary_is_not_a_match(self):
        g = [{"type": "PER", "text": "John Smith"}]
        p = [{"type": "PER", "text": "John"}]
        assert pt.entity_prf(g, p)["tp"] == 0

    def test_none_prediction_scores_zero_without_crash(self):
        r = pt.entity_prf([{"type": "PER", "text": "A"}], None)
        assert r["f1"] == 0.0 and r["n_pred"] == 0

    def test_whitespace_normalised(self):
        g = [{"type": "PER", "text": "John  Smith"}]
        p = [{"type": "PER", "text": "John Smith"}]
        assert pt.entity_prf(g, p)["tp"] == 1


class TestSampling:
    def test_seeded_indices_deterministic_unique_bounded(self):
        a = pt._seeded_indices(100, 20, 42)
        b = pt._seeded_indices(100, 20, 42)
        assert a == b and len(a) == 20 and len(set(a)) == 20
        assert min(a) >= 0 and max(a) < 100 and a == sorted(a)
        assert pt._seeded_indices(100, 20, 43) != a

    def test_seeded_indices_none_or_large_returns_full_range(self):
        assert pt._seeded_indices(10, None, 42) == list(range(10))
        assert pt._seeded_indices(10, 99, 42) == list(range(10))

    def test_seeded_sample_covers_ordered_labels(self):
        # E110: Banking77 is ordered by label; a seeded random 5000 sample
        # must cover all 77 labels whereas the old [:5000] slice covers <77.
        labels = [f"l{i}" for i in range(77) for _ in range(130)]
        idx = pt._seeded_indices(len(labels), 5000, 42)
        assert len({labels[i] for i in idx}) == 77
        assert len({labels[i] for i in range(5000)}) < 77
        assert pt._seeded_indices(3080, None, 42) == list(range(3080))

    def test_seeded_indices_rejects_negative(self):
        with pytest.raises(ValueError):
            pt._seeded_indices(10, -1, 42)


class TestClassification:
    LABELS = ["card_arrival", "card_not_working", "lost_or_stolen_card"]

    def test_example_uses_response_template(self):
        ex = pt.format_classification_example("my card is late",
                                              "card_arrival", self.LABELS)
        assert ex["prompt"].endswith(pt.RESPONSE_TEMPLATE)
        assert all(l in ex["prompt"] for l in self.LABELS)

    def test_parse_exact_label(self):
        assert pt.parse_classification_prediction(
            "card_not_working", self.LABELS) == "card_not_working"

    def test_parse_prefers_longest_match(self):
        # "card_not_working" contains no longer label; ensure specificity
        assert pt.parse_classification_prediction(
            "The answer is card_not_working.", self.LABELS) == "card_not_working"

    def test_unparseable_returns_none(self):
        assert pt.parse_classification_prediction("???", self.LABELS) is None

    def test_accuracy(self):
        r = pt.classification_accuracy([("a b", "a_b"), ("c", "d"), ("e", None)])
        assert r["correct"] == 1 and r["total"] == 3
        assert abs(r["accuracy"] - 0.3333) < 1e-3


class TestTrainerTemplateParam:
    """E25: Phase-3 tasks must be trainable with their own marker."""

    def test_trainers_expose_response_template_flag(self):
        src = (REPO / "src" / "train_bitnet.py").read_text()
        assert "--response_template" in src
        assert "response_template = getattr(args" in src

    def test_spider_marker_is_the_default(self):
        import config as cfg
        assert cfg.RESPONSE_TEMPLATE == "\n### SQL:\n"
        assert pt.RESPONSE_TEMPLATE != cfg.RESPONSE_TEMPLATE

    def test_conll_tries_parquet_mirror_before_script_repos(self):
        """E46: datasets>=3 dropped script loading; the canonical repo fails."""
        first_name, first_kw = pt.CONLL_CANDIDATES[0]
        assert "trust_remote_code" not in first_kw
        assert "/" in first_name, "first candidate must not be the script repo"
        # the script-based repo may only appear as a last resort
        assert pt.CONLL_CANDIDATES[-1][0] == "conll2003"

    def test_all_o_sentences_kept_by_default(self):
        """E53: dropping them changes what F1 means and teaches no empty answer."""
        import random
        examples = [
            {"tokens": ["a", "b"], "ner_tags": [0, 0]},          # all O
            {"tokens": ["John"], "ner_tags": [1]},               # entity
        ]
        names = ["O", "B-PER"]
        rows, dropped = pt.extraction_rows(
            examples, names, 2, random.Random(0))
        assert dropped == 0 and len(rows) == 2
        golds = [json.loads(r["gold"])["entities"] for r in rows]
        assert [] in golds, "the all-O sentence must survive as an empty answer"

    def test_drop_all_o_opt_in_reproduces_old_behaviour(self):
        import random
        examples = [
            {"tokens": ["a", "b"], "ner_tags": [0, 0]},
            {"tokens": ["John"], "ner_tags": [1]},
        ]
        rows, dropped = pt.extraction_rows(
            examples, ["O", "B-PER"], 2, random.Random(0), drop_all_o=True)
        assert dropped == 1 and len(rows) == 1


def test_entity_micro_prf_perfect_prediction_scores_one():
    """E84: macro averaging gave ~0.5 for a perfect model on mixed sentences."""
    golds = [[], [{"type": "PER", "text": "John"}], [{"type": "ORG", "text": "ACME"}]]
    preds = [[], [{"type": "PER", "text": "John"}], [{"type": "ORG", "text": "ACME"}]]
    m = pt.entity_micro_prf(golds, preds)
    assert m["entity_f1"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0


def test_entity_micro_counts_false_positives_on_empty_gold():
    m = pt.entity_micro_prf([[]], [[{"type": "PER", "text": "X"}]])
    assert m["fp"] == 1 and m["entity_f1"] == 0.0
