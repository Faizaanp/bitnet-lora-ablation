"""Completion-only loss masking — trl-independent, fusion-immune.

History: trl 1.17.1 renamed its collator (E12: silent full-sequence-loss
fallback). Then `fix_mistral_regex=True` (E13) changed in-context
tokenization so the STANDALONE token-encoding of the response template no
longer appears in tokenized training text — token-boundary fusion (inside
or around the template) makes token-subsequence matching fail on 100% of
rows: every row fully masked -> transformers returns logits.sum()*0.0 ->
loss 0 / grad_norm 0 (E15, observed live). Token-variant fallbacks were the
wrong fix: SentencePiece can fuse inside the template itself.

Correct approach used here: the response template is guaranteed to be a
SUBSTRING of every training text (builders concatenate prompt + SQL), so we
locate it as a string and convert the character end position to a token
index via the fast tokenizer's offset mapping. No token-sequence matching,
no fusion sensitivity.

Public surface:
  find_template_string(text, response_template)    -> matched variant or None
  boundary_from_offsets(offsets, end_char)         -> token index (pure)
  completion_start_indices(offset_maps, texts, tmpl)-> per-row token indices
  verify_template_matches(tokenizer, tmpl, texts)  -> pre-training fast-fail
  CompletionOnlyCollator(tokenizer)                -> Trainer collator
"""
import torch


# ---------------------------------------------------------------------------
# String-level template location
# ---------------------------------------------------------------------------

def find_template_string(text: str, response_template: str):
    """Find which template variant occurs in text. Returns the variant that
    was found, or None. The full template is in the text by construction;
    variants exist only for pathological prompt formats (e.g. the template
    terminator stripped by a sanitizer)."""
    variants = [response_template]
    stripped_lead = response_template.lstrip("\n")
    if stripped_lead != response_template:
        variants.append(stripped_lead)
    stripped_both = stripped_lead.rstrip("\n")
    if stripped_both not in variants:
        variants.append(stripped_both)
    for v in variants:
        if v and v in text:
            return v
    return None


def boundary_from_offsets(offsets, end_char: int) -> int:
    """First token index whose character start-offset is >= end_char.

    `offsets` is one row of a fast tokenizer's `offset_mapping`:
    a list of (start, end) char spans, one per token (special tokens are
    (0, 0) and never trigger). Pure — no tokenizer needed.
    """
    for i, (start, _end) in enumerate(offsets):
        if start >= end_char:
            return i
    return len(offsets)


def completion_start_indices(offset_maps, texts, response_template: str):
    """Per-row token index just past the response template.

    `offset_maps`: batched offset_mapping (list of rows).
    `texts`: the raw strings the encodings came from (same order).
    Returns list of ints; -1 where the template string is absent.
    """
    starts = []
    for offsets, text in zip(offset_maps, texts):
        variant = find_template_string(text, response_template)
        if variant is None:
            starts.append(-1)
            continue
        end_char = text.find(variant) + len(variant)
        starts.append(boundary_from_offsets(offsets, end_char))
    return starts


# ---------------------------------------------------------------------------
# Pre-training fast-fail
# ---------------------------------------------------------------------------

def verify_template_matches(tokenizer, response_template: str, texts: list,
                            max_check: int = 50, min_rate: float = 0.9,
                            max_length: int = 2048) -> float:
    """Fast-fail BEFORE training: the completion mask must remove only the
    prompt, i.e. every sampled text must yield a completion boundary that
    sits strictly inside the token sequence. Returns the match rate; raises
    RuntimeError below min_rate (turns the E15 silent no-op into a 5-second
    loud failure)."""
    check = texts[:max_check]
    if not check:
        raise RuntimeError("verify_template_matches: no sample texts provided")
    hits = 0
    for text in check:
        variant = find_template_string(text, response_template)
        if variant is None:
            continue
        enc = tokenizer(text, truncation=True, max_length=max_length,
                        add_special_tokens=False,
                        return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        start = boundary_from_offsets(offsets, text.find(variant) + len(variant))
        if 0 < start < len(ids):        # prompt masked, completion survives
            hits += 1
    rate = hits / len(check)
    if rate < min_rate:
        raise RuntimeError(
            f"response_template {response_template!r} resolved to a usable "
            f"completion boundary in only {100 * rate:.0f}% of {len(check)} "
            f"training texts. Completion-only masking would remove the "
            f"learning signal (findings-v2 E15). Check RESPONSE_TEMPLATE "
            f"and the prompt builder in prepare_spider.py."
        )
    return rate


# ---------------------------------------------------------------------------
# Trainer collator
# ---------------------------------------------------------------------------

class CompletionOnlyCollator:
    """Pads batches and masks prompts out of the loss using pre-computed
    per-row `completion_start` token indices (produced at map time via
    offset mapping — immune to token-boundary fusion).

    Features come from the dataset map: {"input_ids", "attention_mask",
    "completion_start"}. Rows with completion_start == -1 are fully masked
    (no completion found) and counted as misses.
    """

    def __init__(self, tokenizer, warn_miss_rate: float = 0.01):
        self.tokenizer = tokenizer
        self.warn_miss_rate = warn_miss_rate
        self.seen = 0
        self.misses = 0
        self._warned = False

    def __call__(self, features):
        # Guard: if the ENTIRE training pipeline dropped the boundary column
        # (findings-v2 E16: HF Trainer's remove_unused_columns=True deletes it
        # because it is not a model.forward argument), fail on batch 1 instead
        # of silently training on nothing.
        if features and "completion_start" not in features[0]:
            raise RuntimeError(
                "CompletionOnlyCollator: features lack 'completion_start' — "
                "HF Trainer removed it (remove_unused_columns must be False "
                "in TrainingArguments, findings-v2 E16). Every row would be "
                "fully masked -> loss 0 / grad_norm 0."
            )
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        self.seen += labels.shape[0]
        for i, feature in enumerate(features):
            start = feature.get("completion_start", -1)
            if start is not None and start >= 0:
                labels[i, :start] = -100
            else:
                labels[i, :] = -100
                self.misses += 1
        if "attention_mask" in batch:
            labels = labels.masked_fill(batch["attention_mask"] == 0, -100)
        batch["labels"] = labels
        if (not self._warned and self.seen >= 100
                and self.misses / self.seen > self.warn_miss_rate):
            self._warned = True
            print(
                f"[FATAL-WARN] CompletionOnlyCollator: only "
                f"{100 * (1 - self.misses / self.seen):.1f}% of rows have a "
                f"completion boundary — training is learning almost nothing "
                f"(findings-v2 E15)."
            )
        return batch

    def match_rate(self) -> float:
        return 1.0 - self.misses / max(1, self.seen)
