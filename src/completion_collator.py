"""Completion-only loss masking — trl-independent, fusion-robust.

Why this exists: trl 1.17.1 renamed `DataCollatorForCompletionOnlyLM` and the
import failed on Colab, previously causing a silent fallback to full-sequence
loss (findings-v2 E12). Additionally, `fix_mistral_regex=True` (E13, needed
for correct tokenization) changes how "\\n\\n" tokenizes in-context: it can
fuse with the following "###", so the STANDALONE encoding of the full
response template no longer appears inside tokenized training text — the
template match fails on every row and the mask silently eats the entire
sequence (loss == 0, grad_norm == 0 — the exact signature observed in
findings-v2 E15). v1's trl path had the identical latent flaw.

Design: match against progressively stripped template variants (longest,
most specific first) — robust to leading-newline fusion and trailing-newline
fusion — and expose a pre-training verification that fails LOUDLY instead of
training on nothing.
"""
import torch


def find_template_start(row: list, token_ids: list):
    """First index where token_ids occurs in row; None if absent."""
    n = len(token_ids)
    if n == 0:
        raise ValueError("token_ids must be non-empty")
    for idx in range(len(row) - n + 1):
        if row[idx: idx + n] == token_ids:
            return idx
    return None


def mask_completion_only(labels: torch.Tensor, response_token_ids: list) -> torch.Tensor:
    """Pure masking function on a 2-D label tensor.

    Returns labels with -100 for all positions that are NOT part of a
    completion. Rows where the template is not found are masked entirely
    (safer than crashing mid-training; the caller counts misses and warns).
    """
    n = len(response_token_ids)
    if n == 0:
        raise ValueError("response_token_ids must be non-empty")
    for i in range(labels.shape[0]):
        row = labels[i].tolist()
        start = find_template_start(row, response_token_ids)
        if start is None:
            labels[i, :] = -100
            continue
        labels[i, : start + n] = -100
    return labels


def build_candidate_token_ids(tokenizer, response_template: str):
    """Ordered (variant, token_ids) candidates; longest/most specific first.

    Handles the two token-boundary fusion cases observed after the mistral
    regex fix: a leading newline merging with the preceding text, and a
    trailing newline merging with the completion's first token.
    """
    variants = [response_template]
    stripped_lead = response_template.lstrip("\n")
    if stripped_lead != response_template:
        variants.append(stripped_lead)
    stripped_both = stripped_lead.rstrip("\n")
    if stripped_both not in variants:
        variants.append(stripped_both)
    compact = " ".join(stripped_both.split())
    if compact not in variants:
        variants.append(compact)
    return [(v, tokenizer.encode(v, add_special_tokens=False)) for v in variants]


class CompletionOnlyCollator:
    """Data collator that masks the prompt (and response template) out of
    the loss — drop-in replacement for trl's DataCollatorForCompletionOnlyLM,
    robust to token-boundary fusion (findings-v2 E15).

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizer(ish)
        Any tokenizer exposing ``encode(str, add_special_tokens=False)``
        and ``pad(list_of_feature_dicts, padding=True, return_tensors="pt")``.
    response_template : str
        The literal template marking the start of the completion,
        e.g. "\\n### SQL:\\n".
    """

    def __init__(self, tokenizer, response_template: str, warn_miss_rate: float = 0.01):
        self.tokenizer = tokenizer
        self.candidates = build_candidate_token_ids(tokenizer, response_template)
        self.candidate_ids = [ids for _, ids in self.candidates]
        self.warn_miss_rate = warn_miss_rate
        self.seen = 0
        self.misses = 0
        self._warned = False

    def _resolve_row(self, row: torch.Tensor):
        """Index just past the first matching candidate, or None."""
        row_list = row.tolist()
        for ids in self.candidate_ids:
            start = find_template_start(row_list, ids)
            if start is not None:
                return start + len(ids)
        return None

    def __call__(self, features):
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        self.seen += labels.shape[0]
        for i in range(labels.shape[0]):
            end = self._resolve_row(labels[i])
            if end is not None:
                labels[i, :end] = -100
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
                f"[FATAL-WARN] CompletionOnlyCollator match rate "
                f"{100 * (1 - self.misses / self.seen):.1f}% over {self.seen} rows — "
                f"training is learning almost nothing! response_template vs "
                f"tokenizer mismatch (findings-v2 E15)."
            )
        return batch

    def match_rate(self) -> float:
        return 1.0 - self.misses / max(1, self.seen)


def verify_template_matches(tokenizer, response_template: str, texts: list,
                            max_check: int = 50, min_rate: float = 0.9) -> float:
    """Pre-training fast-fail: tokenize sample texts and confirm the template
    is findable in at least min_rate of them. Raises RuntimeError otherwise —
    converts a silent 74-minute no-op run into a 5-second failure.

    Returns the observed match rate.
    """
    candidate_ids = [ids for _, ids in build_candidate_token_ids(tokenizer, response_template)]
    check = texts[:max_check]
    if not check:
        raise RuntimeError("verify_template_matches: no sample texts provided")
    hits = 0
    for t in check:
        ids = tokenizer(t, add_special_tokens=False, truncation=True,
                        max_length=2048)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        if any(find_template_start(ids, c) is not None for c in candidate_ids):
            hits += 1
    rate = hits / len(check)
    if rate < min_rate:
        raise RuntimeError(
            f"response_template {response_template!r} matched only "
            f"{100 * rate:.0f}% of {len(check)} training texts "
            f"(tried {len(candidate_ids)} tokenization variants). "
            f"Completion-only masking would remove the learning signal. "
            f"Check cfg.RESPONSE_TEMPLATE vs the tokenizer (findings-v2 E15)."
        )
    return rate
