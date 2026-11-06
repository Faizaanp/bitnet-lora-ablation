"""Unit tests for completion-only loss masking (src/completion_collator.py).

Includes the findings-v2 E15 regression: after the mistral regex fix, the
standalone full template can fail to match in-context text (leading newline
fusion) — the collator must fall back to stripped template variants instead
of silently masking the entire sequence (loss == 0 signature).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from completion_collator import (
    CompletionOnlyCollator,
    build_candidate_token_ids,
    find_template_start,
    mask_completion_only,
    verify_template_matches,
)


class FakeTokenizer:
    """Minimal tokenizer stub: encode maps chars to ids; pad stacks with zeros."""

    def __init__(self):
        self.pad_token_id = 0

    @staticmethod
    def _cid(ch):
        return ord(ch) % 100 + 1

    def encode(self, text, add_special_tokens=False):
        return [self._cid(c) for c in text]

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=None):
        return {"input_ids": self.encode(text, add_special_tokens)}

    def pad(self, features, padding=True, return_tensors="pt"):
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, attn = [], []
        for f in features:
            ids = list(f["input_ids"])
            pad = maxlen - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
        }


TEMPLATE_IDS = [7, 8, 9]


class TestFindTemplateStart:
    def test_found(self):
        assert find_template_start([1, 2, 3, 7, 8, 9, 4], TEMPLATE_IDS) == 3

    def test_first_occurrence(self):
        assert find_template_start([7, 8, 9, 1, 7, 8, 9], TEMPLATE_IDS) == 0

    def test_not_found(self):
        assert find_template_start([1, 2, 3, 4], TEMPLATE_IDS) is None

    def test_partial_not_matched(self):
        assert find_template_start([1, 7, 8], TEMPLATE_IDS) is None


class TestMaskCompletionOnly:
    def test_masks_everything_up_to_and_including_template(self):
        labels = torch.tensor([[10, 11, 12, 13, 7, 8, 9, 20, 21]])
        out = mask_completion_only(labels, TEMPLATE_IDS)
        assert out[0].tolist() == [-100, -100, -100, -100, -100, -100, -100, 20, 21]

    def test_uses_first_occurrence(self):
        labels = torch.tensor([[7, 8, 9, 1, 7, 8, 9, 2]])
        out = mask_completion_only(labels, TEMPLATE_IDS)
        assert out[0].tolist() == [-100, -100, -100, 1, 7, 8, 9, 2]

    def test_template_not_found_masks_row(self):
        labels = torch.tensor([[1, 2, 3, 4]])
        out = mask_completion_only(labels, TEMPLATE_IDS)
        assert out[0].tolist() == [-100, -100, -100, -100]

    def test_multirow(self):
        labels = torch.tensor([
            [1, 2, 7, 8, 9, 3],
            [4, 5, 6, 7, 8, 9],
        ])
        out = mask_completion_only(labels, TEMPLATE_IDS)
        assert out[0].tolist() == [-100, -100, -100, -100, -100, 3]
        assert out[1].tolist() == [-100, -100, -100, -100, -100, -100]

    def test_empty_template_raises(self):
        try:
            mask_completion_only(torch.tensor([[1, 2]]), [])
            assert False, "should raise"
        except ValueError:
            pass


class TestBuildCandidateTokenIds:
    def test_variants_ordered_longest_first(self):
        tok = FakeTokenizer()
        cands = build_candidate_token_ids(tok, "\n### SQL:\n")
        names = [v for v, _ in cands]
        assert names[0] == "\n### SQL:\n"
        # leading-stripped and trailing-stripped variants must be present
        assert any(v == "### SQL:\n" for v in names)
        assert any(v == "### SQL:" for v in names)
        # every variant after the first must be at least as short (fallback)
        assert len(cands[0][1]) >= len(cands[1][1])

    def test_full_template_ids_first(self):
        tok = FakeTokenizer()
        cands = build_candidate_token_ids(tok, "\n### SQL:\n")
        assert cands[0][1] == tok.encode("\n### SQL:\n")


class TestCompletionOnlyCollator:
    def test_masks_prompt_and_template(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="###")
        # encode("###") == [ord('#')%100+1]*3 == [36,36,36]
        features = [
            {"input_ids": [1, 2, 36, 36, 36, 40, 41]},   # prompt + template + completion
            {"input_ids": [5, 36, 36, 36, 50]},
        ]
        batch = collator(features)
        assert batch["labels"][0].tolist() == [-100, -100, -100, -100, -100, 40, 41]
        assert batch["labels"][1].tolist() == [-100, -100, -100, -100, 50, -100, -100]

    def test_no_completion_row_fully_masked(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="###")
        features = [{"input_ids": [1, 2, 36, 36, 36]}]
        batch = collator(features)
        assert batch["labels"].tolist() == [[-100] * 5]

    def test_E15_fusion_fallback(self):
        """REGRESSION (E15): full template "\n### SQL:\n" absent because the
        leading newline fused with preceding text; the collator must still
        find "### SQL:\n" and mask only the prompt — NOT zero out the row."""
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="\n### SQL:\n")
        # in-context: prompt token, fused "\n\n"-ish token (id 99), then
        # "### SQL:\n" WITHOUT its own leading newline token, then completion
        fused_newline = 99
        stripped = tok.encode("### SQL:\n")
        row = [10, 11, fused_newline] + stripped + [40, 41]
        assert find_template_start(row, tok.encode("\n### SQL:\n")) is None  # full absent
        features = [{"input_ids": row}]
        batch = collator(features)
        labels = batch["labels"][0].tolist()
        assert labels[: 3 + len(stripped)] == [-100] * (3 + len(stripped))
        assert labels[-2:] == [40, 41]                    # completion survives
        assert collator.match_rate() == 1.0

    def test_miss_rate_warns_above_threshold(self):
        """If NO candidate matches, miss counting + warning fire (no silent
        all-mask training — findings-v2 E15)."""
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="%%%UNIQUE%%%")
        features = [{"input_ids": [1, 2, 3, 4]}] * 120
        collator(features)
        assert collator.seen == 120
        assert collator.misses == 120
        assert collator.match_rate() == 0.0


class TestVerifyTemplateMatches:
    def test_passes_when_template_present(self):
        tok = FakeTokenizer()
        texts = ["prompt text\n### SQL:\nSELECT 1" for _ in range(10)]
        rate = verify_template_matches(tok, "\n### SQL:\n", texts)
        assert rate == 1.0

    def test_E15_passes_via_stripped_variant(self):
        """Full template absent in text, stripped variant present -> verify
        must still pass (this is the fast-fail that must NOT false-alarm)."""
        tok = FakeTokenizer()
        # space before "###" means full "\n### SQL:\n" is NOT a char-substring
        texts = ["q\n\nQ: ### SQL:\nSELECT 1"] * 5
        rate = verify_template_matches(tok, "\n### SQL:\n", texts)
        assert rate == 1.0

    def test_raises_when_template_absent(self):
        tok = FakeTokenizer()
        texts = ["some text without any template marker" for _ in range(10)]
        with pytest.raises(RuntimeError, match="matched only"):
            verify_template_matches(tok, "\n### SQL:\n", texts)

    def test_raises_on_empty_texts(self):
        tok = FakeTokenizer()
        with pytest.raises(RuntimeError, match="no sample texts"):
            verify_template_matches(tok, "\n### SQL:\n", [])
