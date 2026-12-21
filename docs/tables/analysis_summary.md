## Per-example analysis (auto-generated from full-dev results)

### bitnet

| seed | n | EX | EM | empty preds | gain vs zero-shot | finalist-only / base-only |
|---|---:|---:|---:|---:|---|---|
| 42 | 1034 | 35.49% | 22.82% | 0 | 14.89 pp | 250 / 96 |
| 123 | 1034 | 35.11% | 22.73% | 0 | 14.51 pp | 245 / 95 |

Seed stability: solved by k seeds {'1': 100, '2': 315}; oracle any-seed EX 40.14%

Structural strata (seed 42): join n=412 EX=17.0%, group_by n=277 EX=37.5%, order_by n=241 EX=43.1%, having n=79 EX=29.1%, set_op n=82 EX=9.8%, subquery n=83 EX=14.5%
