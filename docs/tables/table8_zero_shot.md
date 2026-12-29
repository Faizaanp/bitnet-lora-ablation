## Table 8 - Zero-shot baselines (full Spider dev)

| model (no adapters) | full-dev EX (strict) | full-dev EX (fence-aware) | full-dev EM (fence-aware) | n |
|---|---|---|---|---|
| BitNet b1.58-2B (base) | 20.6% | 23.9% | 4.1% | 1034 |
| Qwen2.5-3B 4-bit (base) | 51.7% | 51.7% | 10.2% | 1034 |

_BitNet base generations are markdown-fenced (214 strict/fence-aware SQL extractions differ; 1023/1034 rows contain fences): strict 20.60% EX -> fence-aware 23.89% EX (EM 3.87% -> 4.06%). On the 300-row subset: strict 56/300 -> fence-aware 72/300. Qwen base has 0 fences and is unchanged; all finalist outputs have 0 fences._
