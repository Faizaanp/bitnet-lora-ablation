## Table 6 — Engine matrix (HF fine-tuned checkpoints; llama.cpp TQ2_0 base ± runtime LoRA)

| path | model | decode tok/s | prefill tok/s | TTFT | peak mem | J/prompt | tok/J | n |
|---|---|---|---|---|---|---|---|---|
| hf_compile_bitnet | bitnet | 6.5 | 1697.3 | 161 ms | 4.96 GB | 498.47 J | 0.113 | 200 |
| hf_eager_bitnet | bitnet | 6.3 | 1651.4 | 165 ms | 4.96 GB | 485.76 J | 0.116 | 200 |
| hf_eager_qwen_4bit | qwen_4bit | 8.8 | 1882.9 | 145 ms | 2.11 GB | 168.33 J | 0.203 | 200 |
| llamacpp_bitnet | bitnet | 11.1 | 30.3 | 8386 ms | n/a (CPU) | n/a (CPU) | n/a (CPU) | 200 (184 valid TTFT) |
| llamacpp_bitnet_lora | bitnet | 9.4 | 27.3 | 3294 ms | n/a (CPU) | n/a (CPU) | n/a (CPU) | 200 (135 valid TTFT) |

_llama.cpp TTFT/prefill means exclude rows where the prompt perf line was missing (zero prompt tokens/TTFT); valid rows: llamacpp_bitnet: 184/200, llamacpp_bitnet_lora: 135/200. Decode means use all rows._

_Note: `llamacpp_bitnet` and `llamacpp_bitnet_lora` are CPU-only TQ2_0 paths (base GGUF and base + runtime LoRA GGUF respectively). llama.cpp rows use greedy decoding (`--temp 0 --seed 42`) and fixed-length generation without SQL stop strings, so their e2e latency is not task latency; CPU peak memory is not measured (n/a). NVML energy is sampled only for GPU/HF paths and includes warmup prompts (and compile warmup for torch.compile); CPU energy is recorded as not sampled._
