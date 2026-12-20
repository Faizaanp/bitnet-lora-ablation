## Table 6 — Engine matrix (same checkpoints)

| path | model | decode tok/s | prefill tok/s | TTFT | peak mem | J/prompt | tok/J | n |
|---|---|---|---|---|---|---|---|---|
| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

_Note: `llamacpp_bitnet` is a CPU-only TQ2_0 path; the benchmark artifact times the base GGUF without an adapter (timing only) unless an A3 runtime-LoRA artifact is present. llama.cpp rows use greedy decoding (`--temp 0 --seed 42`) and fixed-length generation without SQL stop strings, so their e2e latency is not task latency; CPU peak memory is not measured (n/a). NVML energy is sampled only for GPU/HF paths and includes warmup prompts (and compile warmup for torch.compile); CPU energy is recorded as not sampled._
