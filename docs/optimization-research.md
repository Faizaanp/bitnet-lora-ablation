# Throughput Research — what can be cut from the ~5 h/run, and what cannot

> Commissioned mid-sweep (2026-12-12) while 7 of 9 B1 configs remained. **Decision:
> no training-setting changes mid-sweep.** The levers below are documented so the
> paper can state them and a future run can adopt them safely. All claims carry a
> source; items marked *estimate* are arithmetic, not measurement.

## Measured baseline (run 1, verified)

| Quantity | Value |
|---|---|
| Steps | 2100 (3 epochs × 700) |
| Step time | ~6.2–6.9 s |
| Training wall | ~3.6 h |
| Validation EX (3×, n=100) | 986 / 940 / 1105 s ≈ 0.85 h |
| Loss-eval + overhead | ~0.35 h |
| **Total** | **4.99 h** |
| Peak GPU mem | 14.25 GB of 24 |
| Achieved MFU | ~8% of L4 BF16 peak (121 TFLOPS) — *estimate from shapes* |

## Diagnosis

Attention is **not** the bottleneck: the QKᵀ/AV core is ~3% of forward FLOPs at
the mean sequence length (483) and ~7% even at 2048. `torch.nn.functional.
scaled_dot_product_attention` is already the default backend for BitNet in
transformers 5.21+ (`_supports_sdpa=True`; `get_correct_attn_implementation`
defaults to SDPA), so explicit FlashAttention-2 buys ≈0–3% for real install risk.

The cost is **memory-bandwidth and launch overhead in `AutoBitLinear`**: every
forward re-derives the ternary quantisation of weights and activations with
several pointwise kernels, over 210 linear projections × 30 layers, and gradient
checkpointing replays the forward once more. Because LoRA freezes the base
weights, that weight quantisation is recomputing a **constant** ~16,800 times per
run.

Sources: `modeling_bitnet.py` (v5.21) attention dispatch; `integrations/bitnet.py`
`WeightQuant`/`ActQuant`/`AutoBitLinear`; HF BitNet doc's own warning that the
transformers path lacks specialised kernels.

## Levers, ranked (comparability risk in brackets)

| # | Lever | Expected saving | Numerics | Risk |
|---|---|---|---|---|
| 1 | Disable gradient checkpointing | 20–33% of step time (~0.8–1.2 h/run) | **identical** — recompute reproduces the forward | memory: est. 17–22 GB at S=2048; must be measured at the longest real example |
| 2 | Micro-batch 2 × accum 4 (effective batch 8 unchanged) | +10–45% step | same objective: HF token-normalises loss across the accumulation window | low; with `group_by_length` the batch *composition* changes (disclose) |
| 3 | Batched greedy EX generation (B=8) | 60–75% of the 16-min eval (~0.5 h/run) | greedy argmax can flip on near-ties → needs a parity gate | low if gated |
| 4 | `torch.compile` for training | 15–35% *estimate* | ~1e-6 kernel-order drift | variable seq lengths → recompiles; engineering risk |
| 5 | Cache quantised frozen weights | 15–30% *estimate* | **exact** (deterministic function of a frozen tensor) | +4.2 GB; custom patch vs PEFT; only if a profiler shows ≥15% |
| 6 | Raise `per_device_eval_batch_size` (loss eval) | ~0.2–0.35 h/run | loss only, not the selection metric | low |
| — | fp16 instead of bf16 | **0%** (L4 FP16 = BF16 throughput) | worse range; this project already hit an fp16 collapse | reject |
| — | FlashAttention-2 package | **0–3%** (SDPA already active) | — | reject |
| — | torchao INT8 training prototype | — | **changes accumulation numerics**; PEFT/torchao conflict already documented (E11) | reject mid-sweep |
| — | vLLM / llama.cpp for eval | — | unsupported for this arch / merging then re-quantising is a different function | reject for selection evals |

Realistic combined target if every probe passed: **5.0 h → 2.6–3.2 h/run**.

## Why nothing was changed mid-sweep

1. Runs 1–2 are trained; changing batch size or checkpointing mid-ablation makes
   the 9-run comparison depend on a disclosure argument rather than identity.
2. Every probe (memory at S=2048, batched-generation parity) needs the GPU, which
   the chained runner occupies continuously.
3. The research's own recommendation: apply one probe-gated change at a time,
   never two unvalidated ones.

## If adopted later (minimum defensible protocol)

- Record `config._attn_implementation` per run (now logged; see below).
- Parity probe on the completed r4 config: same seed, N steps, old vs new
  settings; report loss closeness and LoRA-gradient cosine similarity.
- Re-run **all** selection evaluations with a single evaluator so no metric
  depends on when a setting changed.
- Disclose in Methods: "micro-batch size is an implementation detail under
  gradient accumulation; runs 1–2 used 1×8 and runs 3–9 used 2×4 at identical
  effective batch, token-normalised loss, schedule, epochs and seed."

## Latent bug found during this research (not yet triggered)

`SQLStoppingCriteria` inspects `input_ids[0, -1]` only. Correct at batch 1 (what
we use), but batched generation would stop **every** row when row 0 finishes.
Any move to batched decoding must switch to per-row stopping (stop-token ids in
`generation_config.eos_token_id`) and truncate each row at its first stop token.

## Corrections to our own records

- `metrics.json` field `"engine": "eager"` refers to the **evaluation** engine,
  not the attention backend — it must never be cited as evidence about SDPA.
- `docs/specs/...` states effective batch 16; the implemented and executed value
  is **8** (`BITNET_MICRO_BATCH=1 × GRAD_ACCUM=8 × 1 GPU`). The paper must say 8.
