"""Completion-only loss masking — trl-independent.

Why this exists: trl 1.17.1 restructured `DataCollatorForCompletionOnlyLM`
and its import failed on Colab, causing train_*.py to silently fall back to
full-sequence loss (gradients through prompt/schema tokens) — that corrupts
the training semantics of this study (loss must be SQL-tokens-only, v1
behaviour, workaround documented in docs/problems.md era). Rather than
depending on trl's internal API again, this module ports the same masking
semantics with a pure, unit-tested core.

Semantics (identical to trl): labels = input_ids with -100 everywhere up to
and including the end of the FIRST occurrence of the response template;
loss is computed only on tokens after it.
"""
import torch


def mask_completion_only(labels: torch.Tensor, response_token_ids: list) -> torch.Tensor:
    """Pure masking function on a 2-D label tensor.

    Returns labels with -100 for all positions that are NOT part of a
    completion. Rows where the template is not found are masked entirely
    (safer than crashing mid-training on one malformed example; the caller
    logs the count via mask_completion_only_stats if desired).
    """
    n = len(response_token_ids)
    if n == 0:
        raise ValueError("response_token_ids must be non-empty")
    for i in range(labels.shape[0]):
        row = labels[i].tolist()
        start = None
        for idx in range(len(row) - n + 1):
            if row[idx: idx + n] == response_token_ids:
                start = idx
                break
        if start is None:
            labels[i, :] = -100
            continue
        labels[i, : start + n] = -100
    return labels


class CompletionOnlyCollator:
    """Data collator that masks the prompt (and response template) out of
    the loss — drop-in replacement for trl's DataCollatorForCompletionOnlyLM.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizer(ish)
        Any tokenizer exposing ``encode(str, add_special_tokens=False)``
        and ``pad(list_of_feature_dicts, padding=True, return_tensors="pt")``.
    response_template : str
        The literal template marking the start of the completion,
        e.g. "\\n### SQL:\\n".
    """

    def __init__(self, tokenizer, response_template: str):
        self.tokenizer = tokenizer
        self.response_token_ids = tokenizer.encode(
            response_template, add_special_tokens=False
        )

    def __call__(self, features):
        # tokenizer.pad handles padding/attention masks
        batch = self.tokenizer.pad(
            features, padding=True, return_tensors="pt"
        )
        labels = batch["input_ids"].clone()
        labels = mask_completion_only(labels, self.response_token_ids)
        # never train on padding positions (strictly more correct than trl,
        # which leaves them in labels; pads are duplicates of token 0)
        if "attention_mask" in batch:
            labels = labels.masked_fill(batch["attention_mask"] == 0, -100)
        batch["labels"] = labels
        return batch
