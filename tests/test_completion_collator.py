"""Unit tests for completion-only loss masking (src/completion_collator.py).

These mask the exact failure that occurred on Colab: trl import failure →
silent full-sequence loss. Tests run on CPU, no model download.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from completion_collator import CompletionOnlyCollator, mask_completion_only


class FakeTokenizer:
    """Minimal tokenizer stub: encode splits chars; pad stacks with zeros."""

    def __init__(self):
        self.pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        # deterministic char->id (1-based so 0 can be padding)
        return [ord(c) % 100 + 1 for c in text]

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


class TestMaskCompletionOnly:
    TEMPLATE = [7, 8, 9]  # ids of the response template marker

    def test_masks_everything_up_to_and_including_template(self):
        # prompt(4 tokens) + template(3) + completion(2)
        labels = torch.tensor([[10, 11, 12, 13, 7, 8, 9, 20, 21]])
        out = mask_completion_only(labels, self.TEMPLATE)
        # positions 0..6 masked, 7..8 kept
        assert out[0].tolist() == [-100, -100, -100, -100, -100, -100, -100, 20, 21]

    def test_uses_first_occurrence(self):
        # template appears twice; only the first should be masked through
        labels = torch.tensor([[7, 8, 9, 1, 7, 8, 9, 2]])
        out = mask_completion_only(labels, self.TEMPLATE)
        assert out[0].tolist() == [-100, -100, -100, 1, 7, 8, 9, 2]

    def test_template_not_found_masks_row(self):
        labels = torch.tensor([[1, 2, 3, 4]])
        out = mask_completion_only(labels, self.TEMPLATE)
        assert out[0].tolist() == [-100, -100, -100, -100]

    def test_multirow(self):
        labels = torch.tensor([
            [1, 2, 7, 8, 9, 3],
            [4, 5, 6, 7, 8, 9],
        ])
        out = mask_completion_only(labels, self.TEMPLATE)
        assert out[0].tolist() == [-100, -100, -100, -100, -100, 3]
        assert out[1].tolist() == [-100, -100, -100, -100, -100, -100]

    def test_empty_template_raises(self):
        try:
            mask_completion_only(torch.tensor([[1, 2]]), [])
            assert False, "should raise"
        except ValueError:
            pass


class TestCompletionOnlyCollator:
    def test_collator_end_to_end(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="###")
        # encode("###") == [ord('#')%100+1]*3 == [36,36,36]
        assert collator.response_token_ids == [36, 36, 36]
        features = [
            {"input_ids": [1, 2, 36, 36, 36, 40, 41]},   # prompt + template + completion
            {"input_ids": [5, 36, 36, 36, 50]},
        ]
        batch = collator(features)
        # padded to maxlen=7; mask == through template end
        assert batch["labels"][0].tolist() == [-100, -100, -100, -100, -100, 40, 41]
        assert batch["labels"][1].tolist() == [-100, -100, -100, -100, 50, -100, -100]
        # padding positions masked too (pad_token_id=0 was not completed)
        assert torch.equal(batch["labels"][1][5:], torch.tensor([-100, -100]))

    def test_prompt_only_completion_empty_row(self):
        tok = FakeTokenizer()
        collator = CompletionOnlyCollator(tok, response_template="###")
        # no completion after template -> all masked (contributes zero loss)
        features = [{"input_ids": [1, 2, 36, 36, 36]}]
        batch = collator(features)
        assert batch["labels"].tolist() == [[-100, -100, -100, -100, -100]]
