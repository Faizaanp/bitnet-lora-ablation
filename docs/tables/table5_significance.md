## Table 5 — Paired significance tests

| comparison | Δ EX | 95% CI | bootstrap p | randomization p |
|---|---|---|---|---|
| BitNet vs Qwen (seed 42 pair) | -27.95 pp | [-31.24 pp, -24.66 pp] | 0.0000 | 0.0000 |
| All seeds (hierarchical bootstrap, 3 pairs) | -29.30 pp | [-32.11 pp, -26.43 pp] | 0.0000 | per-seed all <1e-4 |
| A3 TQ2_0 vs HF finalist (300 subset, cross-runtime †) | +9.33 pp | [4.67 pp, 14.00 pp] | <1e-4 | <1e-4 |
| A3 LoRA vs TQ2_0 base (same runtime, 300 subset) | +19.67 pp | [14.00 pp, 25.33 pp] | <1e-4 | <1e-4 |

_A3 LoRA vs base is a same-runtime paired comparison on the identical 300 rows (qvac TQ2_0 CPU, patched ReLU² FFN), isolating the adapter effect from the engine; base zero-shot raw outputs are markdown-fenced (300/300) so scores use fence-aware extraction (A3 LoRA emits bare SQL, 0/300 fenced, unchanged; strict-parser base is 9.7%, sensitivity in artifact). † Cross-runtime descriptive comparison (qvac TQ2_0 CPU vs HF AutoBitLinear on the same 300 rows)._
