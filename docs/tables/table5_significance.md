## Table 5 — Paired significance tests

| comparison | Δ EX | 95% CI | bootstrap p | randomization p |
|---|---|---|---|---|
| BitNet vs Qwen (seed 42 pair) | -27.95 pp | [-31.24 pp, -24.66 pp] | 0.0000 | 0.0000 |
| All seeds (hierarchical bootstrap, 3 pairs) | -29.30 pp | [-32.11 pp, -26.43 pp] | 0.0000 | per-seed all <1e-4 |
| A3 TQ2_0 vs HF finalist (300 subset, cross-runtime †) | +9.33 pp | [4.67 pp, 14.00 pp] | <1e-4 | <1e-4 |

_† Cross-runtime descriptive comparison (qvac TQ2_0 CPU vs HF AutoBitLinear on the same 300 rows); no base-only TQ2_0 control, so not an adapter-superiority claim._
