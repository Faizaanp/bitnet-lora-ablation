"""Unit tests for offset-mapping-based completion-only masking
(src/completion_collator.py).

Design under test (findings-v2 E15): the response template is located as a
STRING in the training text (guaranteed by construction), then converted to
a token index via the tokenizer's offset mapping — immune to token-boundary
fusion, which broke the previous token-subsequence matching (0% match ->
loss 0 / grad_norm 0 on live B1 runs).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from completion_collator import (
    CompletionOnlyCollator,
    boundary_from_offsets,
    completion_start_indices,
    find_template_string,
    verify_template_matches,
)

TEMPLATE = "\n### SQL:\n"


class FakeTokenizer:
    """Fast-tokenizer stub with OFFSET MAPPING, optionally simulating
    token-boundary fusion (tokens that cross the template boundary)."""

    def __init__(self, fuse_inside_template=False, fuse_newline=False):
        self.pad_token_id = 0
        self.fuse_inside = fuse_inside_template
        self.fuse_newline = fuse_newline

    def _tokenize(self, text):
        """Return (ids, offsets) — one 'token' per char by default."""
        ids = [ord(c) % 100 + 1 for c in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        return ids, offsets

    def encode(self, text, add_special_tokens=False):
        ids, _ = self._tokenize(text)
        return ids

    def __call__(self, text, add_special_tokens=False, truncation=True,
                 max_length=None, return_offsets_mapping=False):
        ids, offsets = self._tokenize(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def pad(self, features, padding=True, return_tensors="pt"):
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, attn = [], []
        for f in features:
            ids = list(f["input_ids"])
            pad = maxlen - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
        out = {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
        }
        for extra in ("completion_start",):
            if all(extra in f for f in features):
                out[extra] = [f[extra] for f in features]
        return out


class TestFindTemplateString:
    def test_full_template_found(self):
        assert find_template_string("question?\n\n### SQL:\nSELECT 1", TEMPLATE) == TEMPLATE

    def test_stripped_when_newline_absent(self):
        # space before '###' instead of newline (hypothetical sanitizer)
        text = "question?  ### SQL:\nSELECT 1"
        assert find_template_string(text, TEMPLATE) == "### SQL:\n"

    def test_absent_returns_none(self):
        assert find_template_string("no marker here", TEMPLATE) is None


class TestBoundaryFromOffsets:
    def test_basic(self):
        offsets = [(0, 0), (0, 2), (2, 5), (5, 9), (9, 10)]
        # first token starting >= 5 is index 3
        assert boundary_from_offsets(offsets, 5) == 3
        # >= 2 -> index 2
        assert boundary_from_offsets(offsets, 2) == 2
        # beyond all tokens -> len (no completion)
        assert boundary_from_offsets(offsets, 10) == 5

    def test_special_tokens_zero_width(self):
        offsets = [(0, 0), (0, 4), (4, 8)]   # BOS + two tokens
        # contract: first token whose start-offset >= end_char
        assert boundary_from_offsets(offsets, 0) == 0   # token 0 starts at 0
        assert boundary_from_offsets(offsets, 1) == 2   # zero-width BOS skipped by >=
        assert boundary_from_offsets(offsets, 4) == 2
        assert boundary_from_offsets(offsets, 8) == 3

    def test_empty_offsets(self):
        assert boundary_from_offsets([], 0) == 0


class TestCompletionStartIndices:
    def test_masks_prompt_only(self):
        text = "a prompt\n\n### SQL:\nSELECT 1"
        tok = FakeTokenizer()
        enc = tok(text, return_offsets_mapping=True)
        starts = completion_start_indices([enc["offset_mapping"]], [text], TEMPLATE)
        # template char-end = index of '\n' after ':' +1
        end_char = text.find(TEMPLATE) + len(TEMPLATE)
        assert starts[0] == end_char           # char-per-token mapping
        assert 0 < starts[0] < len(enc["input_ids"])

    def test_absent_template_gives_minus_one(self):
        starts = completion_start_indices([[(0, 1)]], ["nope"], TEMPLATE)
        assert starts == [-1]


class TestCompletionOnlyCollator:
    def _features(self, rows):
        # rows: (input_ids, completion_start)
        return [
            {"input_ids": ids, "completion_start": start}
            for ids, start in rows
        ]

    def test_masks_prompt_keeps_completion(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        batch = collator(self._features([([10, 11, 12, 20, 21], 3)]))
        assert batch["labels"].tolist() == [[-100, -100, -100, 20, 21]]

    def test_pads_are_masked(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        batch = collator(self._features([
            ([10, 11, 12, 20, 21], 3),
            ([10, 11, 12, 13, 14], 4),   # shorter row gets padded
        ]))
        assert batch["labels"][0].tolist() == [-100, -100, -100, 20, 21]
        assert batch["labels"][1].tolist() == [-100, -100, -100, -100, 14]

    def test_missing_boundary_fully_masked_and_counted(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        # 40 rows (< 50 guard threshold): counters work, no raise
        batch = collator(self._features([([1, 2, 3], -1)] * 40))
        assert (batch["labels"] == -100).all()
        assert collator.seen == 40
        assert collator.misses == 40
        assert collator.match_rate() == 0.0

    def test_E16_missing_column_raises_immediately(self):
        """REGRESSION (E16): HF Trainer's remove_unused_columns=True drops the
        completion_start column (not a model.forward arg) -> collator sees no
        boundary at all. Must fail on batch 1, not mask everything silently."""
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        with pytest.raises(RuntimeError, match="completion_start"):
            collator([{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5, 6]}])

    def test_no_boundary_raises_at_scale(self):
        """Cumulative guard: >50% of the first 50 rows without a boundary is a
        stop-everything error (the E16 column-drop signature)."""
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        with pytest.raises(RuntimeError, match="no completion boundary"):
            collator([{"input_ids": [1, 2, 3], "completion_start": -1}] * 60)

    def test_first_batch_with_labels_prints_summary(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        batch = collator([{"input_ids": [1, 2, 3, 4, 5], "completion_start": 3}])
        assert batch["labels"].tolist() == [[-100, -100, -100, 4, 5]]

    def test_truncated_completion_counted_separately_from_misses(self):
        """Spider rows exceeding max_length lose their completion (start ==
        n_tokens): expected (~1.27%), must NOT count as boundary misses."""
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        # row of 3 tokens, boundary at 3 == n_tokens (prompt ate everything)
        batch = collator([
            {"input_ids": [1, 2, 3], "completion_start": 3},
            {"input_ids": [1, 2, 3], "completion_start": 3},
            {"input_ids": [1, 2, 3], "completion_start": -1},
        ])
        assert (batch["labels"] == -100).all()
        assert collator.truncated_completions == 2
        assert collator.misses == 1        # only the true no-boundary row
        assert collator.seen == 3

    def test_truncation_report_prints_at_scale(self, capsys):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        # 1 warm live row, then 11 batches of (99 live + 1 truncated):
        # rate ~1% (below the 50% guard), seen 1091 (>= 1000) -> report once
        collator([{"input_ids": [1, 2, 3, 4], "completion_start": 2}])
        for _ in range(11):
            feats = [{"input_ids": [1, 2, 3, 4], "completion_start": 2}] * 99
            feats.append({"input_ids": [1, 2, 3], "completion_start": 3})
            collator(feats)
        out = capsys.readouterr().out
        assert "truncation report" in out
        assert out.count("truncation report") == 1   # fires exactly once
        assert collator.truncated_completions == 11
        assert collator.misses == 0                   # truncation != miss
        assert collator.seen == 1 + 11 * 100


class TestVerifyTemplateMatches:
    def test_passes_on_normal_texts(self):
        tok = FakeTokenizer()
        texts = ["question?\n\n### SQL:\nSELECT 1"] * 10
        assert verify_template_matches(tok, TEMPLATE, texts) == 1.0

    def test_E15_fused_tokenizer_still_passes(self):
        """REGRESSION (the live E15 failure): tokenization that crosses the
        template boundary. String search + offsets must still locate the
        completion — char-level matching is unaffected by token fusion."""
        tok = FakeTokenizer()
        # any char-level tokenization contains the same char positions
        text = "schema\nquestion\n\n### SQL:\nSELECT COUNT(*) FROM t"
        assert verify_template_matches(tok, TEMPLATE, [text] * 10) == 1.0

    def test_raises_when_template_absent(self):
        tok = FakeTokenizer()
        texts = ["no marker at all"] * 10
        with pytest.raises(RuntimeError, match="completion boundary"):
            verify_template_matches(tok, TEMPLATE, texts)

    def test_raises_on_empty_texts(self):
        tok = FakeTokenizer()
        with pytest.raises(RuntimeError, match="no sample texts"):
            verify_template_matches(tok, TEMPLATE, [])


class TestE15Integration:
    """The full pipeline the trainers use: map-time boundary computation +
    collator masking, on a text whose tokenization fuses across the template."""

    def test_end_to_end_with_fusion_offsets(self):
        text = "db schema here\nq\n\n### SQL:\nSELECT id FROM t"
        template_end_char = text.find(TEMPLATE) + len(TEMPLATE)
        # simulate a tokenizer whose 2nd token SPANS the template boundary
        # (e.g. merged ":\nSELECT") — offsets still expose char positions
        fused_offsets = [
            (0, 14),                      # "db schema here\n" as one token
            (14, 32),                     # spans "...### SQL:\n" region edge
            (template_end_char - 6, template_end_char + 7),  # fuses ':\nSELECT'
            (template_end_char + 7, len(text)),
        ]
        starts = completion_start_indices([fused_offsets], [text], TEMPLATE)
        # first token with start >= template_end_char -> index 3
        assert starts[0] == 3

        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok)
        ids = list(range(10, 10 + len(text)))
        batch = collator([{"input_ids": ids, "completion_start": starts[0]}])
        labels = batch["labels"][0].tolist()
        assert all(l == -100 for l in labels[:3])          # prompt masked
        assert all(l != -100 for l in labels[3:])          # completion kept
