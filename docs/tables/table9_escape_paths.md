## Table 9 - Deployment escape paths (A1-A4, n=300 subset)

| path | format | EX (n=300) | Δ vs finalist | artifact bytes | e2e ms/ex | peak mem | TQ2_0 eligible | notes |
|---|---|---|---|---|---|---|---|---|
| A1_naive_ternary_merge | ternary | 0.0% | -35.7 pp | 4834.8 MB | 27145.3 ms | 5.00 GB | yes (merged) | not exact: 60858422/2084044800 entries changed (2.92%); empirical eval of merged model |
| A1b_ternary_grid_merge | ternary grid | 18.7% | -17.0 pp | base GGUF | n/a (derived) | n/a (derived) | yes | 0 symbol flips: merge into dequantized ternary base (0 changed entries; margin<1); equals zero-shot base predictions |
| A2_dequant_merge_bf16 | BF16 | 36.7% | 1.0 pp | 4842.9 MB | 3059.7 ms | 4.98 GB | no | adapter merged into BF16 weights |
| A3_runtime_lora_llamacpp | TQ2_0 + LoRA GGUF | 45.0% | 9.3 pp | 86536992 B | 17186.5 ms | n/a (CPU) | yes | runtime adapter on optimized ternary base; e2e includes per-example process start/model load; see Table 6 decode tok/s |
| A4_adapter_quant_int8 | int8 adapter | 35.0% | -0.7 pp | 43.3 MB | 13504.3 ms | 5.17 GB | via A3 | relative adapter error 0.0075; bytes = theoretical packed size (fake-quant eval) |
| A4_adapter_quant_int4 | int4 adapter | 35.0% | -0.7 pp | 21.6 MB | 13296.0 ms | 5.17 GB | via A3 | relative adapter error 0.1369; bytes = theoretical packed size (fake-quant eval) |

_Subset: 300 Spider dev examples, seed 42 (manifest sha256 894e1a4a8b77…). Finalist subset EX: 35.7%. A1 latent merge is not bit-exact for this finalist (empirical merged-model row); A1b merges into the dequantized ternary grid with 0 flips and equals the zero-shot base; A3 is reported only if adapter→GGUF conversion is verified, otherwise unavailable (spec §12 fallback A2+A4)._
