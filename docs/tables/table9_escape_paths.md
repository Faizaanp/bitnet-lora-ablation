## Table 9 - Deployment escape paths (A1-A4, n=300 subset)

| path | format | EX (n=300) | Δ vs finalist | artifact bytes | e2e ms/ex | peak mem | TQ2_0 eligible | notes |
|---|---|---|---|---|---|---|---|---|
| A1_naive_ternary_merge | ternary | 0.0% | -35.7 pp | 4834.8 MB | 27145.3 ms | 5.00 GB | yes (merged) | not exact: 60858422/2084044800 entries changed (2.92%); empirical merged-model eval (corrected online WeightQuant scale) |
| A1b_ternary_grid_merge | ternary grid (analytic) | 18.7% †derived | — | base GGUF | n/a (derived) | n/a (derived) | yes (derived) | analytic endpoint, not a measured run: 0 symbol flips (0 changed entries; margin<1) means merged model equals base by construction; EX = zero-shot base on same 300 rows |
| A2_dequant_merge_bf16 | BF16 | 36.7% | 1.0 pp | 4842.9 MB | 3059.7 ms | 4.98 GB | no | adapter merged into BF16 weights |
| A3_runtime_lora_llamacpp | TQ2_0 + LoRA GGUF | 45.0% | n/r † | 86536992 B | 17186.5 ms | n/a (CPU) | yes | runtime adapter on optimized ternary base; cross-runtime vs HF finalist (different activation quantization/stopping); e2e includes per-process start/model load; see Table 6 |
| A4_adapter_quant_int8 | HF fake-quant int8 adapter | 35.0% | -0.7 pp | 43.3 MB | 13504.3 ms | 5.17 GB | no (HF only) | HF fake-quantized adapter (not TQ2_0 runtime); relative error 0.0075; bytes = theoretical packed size |
| A4_adapter_quant_int4 | HF fake-quant int4 adapter | 35.0% | -0.7 pp | 21.6 MB | 13296.0 ms | 5.17 GB | no (HF only) | HF fake-quantized adapter (not TQ2_0 runtime); relative error 0.1369; bytes = theoretical packed size |

_Subset: 300 Spider dev examples, seed 42 (manifest sha256 894e1a4a8b77…). Finalist subset EX: 35.7%. A1 latent merge is not bit-exact for this finalist (empirical merged-model row); A1b merges into the dequantized ternary grid with 0 flips and equals the zero-shot base. † A3 is cross-runtime (qvac TQ2_0 CPU, patched ReLU² FFN, different activation quantization/stopping) so its Δ is descriptive and not an adapter effect; no base-only TQ2_0 control on the 300 rows was run. A4 is HF fake-quantization, not a TQ2_0 runtime measurement._
