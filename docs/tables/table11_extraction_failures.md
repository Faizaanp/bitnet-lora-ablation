## Table 11 — Extraction failure modes (winner configs, seed 42/123/456)

| model | seeds | examples | exact | JSON parse failure | type error | span-boundary error | other error | parse failure rate |
|---|---|---|---|---|---|---|---|---|
| bitnet | 3 | 600 | 406 | 0 | 53 | 111 | 30 | 0.0% |
| qwen_4bit | 3 | 600 | 520 | 0 | 38 | 36 | 6 | 0.0% |

_Failure categories are assigned per example in priority order: JSON parse failure (no parseable entity list) > same surface text with wrong entity type > overlapping span boundary (substring or shared leading/trailing token) > other error. A perfect prediction is counted as exact. Counts aggregate the val-selected winner configs across all available seeds._
