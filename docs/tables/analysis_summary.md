## Per-example analysis (auto-generated from full-dev results)

_Gain vs zero-shot uses the strict 20.60% BitNet baseline; fence-aware zero-shot is 23.89% (fine-tuned outputs have 0 fences and are unchanged by fence-aware rescoring)._

### bitnet

| seed | n | EX | EM | empty preds | gain vs zero-shot (strict) | finalist-only / base-only |
|---|---:|---:|---:|---:|---|---|
| 42 | 1034 | 35.49% | 22.82% | 0 | 14.89 pp | 250 / 96 |
| 123 | 1034 | 35.11% | 22.73% | 0 | 14.51 pp | 245 / 95 |
| 456 | 1034 | 34.82% | 22.15% | 0 | 14.22 pp | 247 / 100 |

Seed stability: solved by k seeds {'1': 83, '2': 73, '3': 287}; oracle any-seed EX 42.84%

Structural strata (seed 42): join n=412 EX=17.0%, group_by n=277 EX=37.5%, order_by n=241 EX=43.1%, having n=79 EX=29.1%, set_op n=82 EX=9.8%, subquery n=83 EX=14.5%

### qwen_4bit

| seed | n | EX | EM | empty preds | gain vs zero-shot (strict) | finalist-only / base-only |
|---|---:|---:|---:|---:|---|---|
| 42 | 1034 | 63.44% | 41.10% | 0 | 11.7 pp | 207 / 86 |
| 123 | 1034 | 65.96% | 41.97% | 0 | 14.22 pp | 228 / 81 |
| 456 | 1034 | 63.93% | 42.75% | 0 | 12.19 pp | 203 / 77 |

Seed stability: solved by k seeds {'1': 93, '2': 110, '3': 562}; oracle any-seed EX 73.98%

Structural strata (seed 42): join n=412 EX=42.5%, group_by n=277 EX=52.0%, order_by n=241 EX=61.0%, having n=79 EX=51.9%, set_op n=82 EX=39.0%, subquery n=83 EX=44.6%
