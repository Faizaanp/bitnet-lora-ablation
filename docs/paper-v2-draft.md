# BitNet b1.58 LoRA for Text-to-SQL: A Deployment-Aware Study of Ternary Adaptation

> **Status: DRAFT.** Methods and protocol are complete and match the code in
> `src/`. Results sections are intentionally marked **PENDING** — no v2 numbers
> exist yet (B1 sweep in flight). Nothing in this draft may be quoted as a
> result until those sections are filled from `results/v2/` artifacts.
>
> Prior work: `docs/paper-icincds2026.md` (accepted, ICINCDS 2026). This v2
> addresses the five ISCMI 2026 review concerns and adds four new contributions.
> Design: `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`.
> Engineering log: `docs/findings-v2.md` (E1–E24).

---

## Abstract (PENDING numbers)

We study Low-Rank Adaptation of a natively ternary (1.58-bit) language model,
BitNet b1.58-2B-4T, for cross-domain Text-to-SQL on Spider, and compare it with
a matched 4-bit Qwen2.5-3B baseline under identical data, decoding and
statistics. Beyond a hyperparameter ablation (rank × target modules × learning
rate), we contribute: (i) a quantification of the **adapter–kernel gap** — the
degree to which continuous LoRA deltas are destroyed by ternary re-quantization,
plus the accuracy/speed cost of each escape path; (ii) a **same-hardware engine
matrix** (PyTorch eager, `torch.compile`, `llama.cpp` TQ2_0) with energy
measured by NVML; and (iii) a **multi-task transfer** test of the ternary LoRA
recipe. All accuracy comparisons use the full Spider dev split (n = 1034), three
seeds and paired significance tests. <RESULTS PENDING>

## 1. Introduction

Text-to-SQL systems built on large language models are accurate but expensive:
state-of-the-art accuracy relies on multi-billion-parameter models. Extreme
quantization promises to change that cost structure, and natively ternary models
— whose weights are constrained to {−1, 0, +1} (≈1.58 bits) — are the most
aggressive point on that spectrum. The practical question for a deployment
engineer is not whether a ternary model can be *represented* cheaply, but
whether it can be *adapted* to a structured generation task and *served* on
commodity hardware at a cost advantage over mature 4-bit pipelines.

We answer that question empirically for one task family (cross-domain
Text-to-SQL) on one commodity GPU class (NVIDIA L4), with a matched 4-bit
baseline and a pre-registered analysis protocol.

Our contributions are:

1. **A variance-aware ablation** of LoRA rank, target modules and learning rate
   for a ternary base model, evaluated on a locked 100-example validation
   sample for selection and the full 1034-example dev split for reporting,
   with three seeds per finalist and paired bootstrap / approximate
   randomization tests.
2. **The adapter–kernel gap.** LoRA produces continuous deltas
   ΔW = (α/r)·BA; ternary kernels require weights in {−1, 0, +1}. We quantify
   analytically and empirically how much of the adaptation survives
   re-quantization, and measure four escape paths: naive ternary merge,
   dequantize–merge–recast, runtime LoRA on a ternary base, and
   adapter quantization.
3. **A same-hardware engine matrix** covering PyTorch eager, `torch.compile`,
   `llama.cpp` (TQ2_0), with decode/prefill throughput, time-to-first-token,
   end-to-end latency, peak memory and GPU energy (tokens/joule via NVML).
4. **A multi-task transfer test** of the selected ternary LoRA recipe on
   structured extraction and classification, distinguishing a
   ternary-model property from a Text-to-SQL artifact.

We also report an engineering finding that materially affects reproducibility:
the standard HuggingFace/PyTorch path cannot execute ternary weights with
fused kernels, and several common defaults (`remove_unused_columns`,
epoch-only checkpointing, tokenizer regex handling) silently corrupt or waste
training on this model class. Each is documented with its failure signature.

## 2. Related Work

**Text-to-SQL.** Spider established cross-domain evaluation over 166 databases
with disjoint train/dev schemas. Neural approaches (IRNet, RAT-SQL) added
schema encoders; grammar-constrained decoding (PICARD) improved validity;
prompted proprietary models dominate leaderboards but are not deployable
offline. Fine-tuned small models in the 50–70% EX range remain the practical
baseline for on-premises deployment.

**Extreme quantization.** PTQ (GPTQ, AWQ) and QLoRA-style 4-bit finetuning are
well studied. BitNet b1.58 introduced native ternary training with absmean
quantization and reported perplexity parity at matched parameter counts, with
large theoretical energy savings on specialized kernels.

**Ternary adaptation.** Concurrent work establishes that continuous adapters
do not compose with ternary weights without care: BitLoRA constrains adapter
matrices to the ternary domain for on-device federated use; low-rank ternary
multiplicative adaptation expresses sign-flips and zeroing as merges into the
ternary base; BitDistill distils full-precision students into ternary weights
for tasks; QVAC Fabric provides a cross-platform LoRA finetuning path for
BitNet. Our contribution is complementary and, to our knowledge, the first
*deployment audit* on a structured generation task: we quantify what happens to
a standard (continuous) LoRA adapter when it meets production ternary kernels,
and we measure the resulting accuracy–latency–energy frontier against a 4-bit
baseline on identical hardware.

## 3. Methodology

### 3.1 Base models

- **BitNet b1.58-2B-4T** (`microsoft/bitnet-b1.58-2B-4T-bf16`): 2.4B
  parameters, ternary weights, BF16 activations. Loaded natively by
  `transformers` (verified on 5.21–5.24); the exact snapshot revision is
  recorded in every run's `metrics.json`.
- **Qwen2.5-3B, NF4 4-bit** (`bitsandbytes`, double quantization): the matched
  baseline. Same LoRA configuration, same data, same decoding.

### 3.2 Data and splits

Spider 1.0 (Kaggle mirror, verified 166 SQLite databases). The official train
split (7,000 examples) is divided 80/20 into 5,600 train / 1,400 validation
with a fixed seed; the official dev split (1,034 examples) is held out for all
reported numbers. A **locked 100-example sample** of the validation split,
generated once and archived with its index manifest and SHA-256, is used only
for hyperparameter selection.

*Documented limitation:* this Spider release ships **no gold difficulty
labels**. Difficulty strata in the paper therefore come from a documented
heuristic (`sql_logic.classify_difficulty`) and are reported as estimates, not
annotations; the locked sample is a seeded random draw of the validation split,
not a stratified one, and `data_audit.json` records this explicitly.

### 3.3 LoRA configuration and training

Frozen ternary base; continuous adapters on a subset of projections
(q,k,v,o = attention; gate,up,down = MLP; or all seven). Sweep: rank
r ∈ {4, 8, 16, 32} at all-modules; then target set ∈ {attention, MLP} at the
selected rank; then learning rate ∈ {5e-5, 1e-4, 2e-4, 5e-4} at the selected
rank and target set. α = 2r throughout, dropout 0.05, AdamW, cosine schedule,
50 warm-up steps, effective batch 8, max sequence length 2048, 3 epochs.

**Completion-only loss.** Gradients flow only through SQL tokens: the response
template is located in the raw training text and mapped to a token index via
the tokenizer's offset mapping, so token-boundary fusion cannot hide it (a
token-subsequence implementation silently masked 100% of rows and produced
zero loss — see findings E15/E16). The selected implementation is unit-tested
and asserts a non-empty loss signal on the first batch.

**Checkpointing.** Every 100 optimizer steps (~11 min on L4) plus per-epoch
adapter checkpoints; `--resume` continues from the latest numeric checkpoint.
For each run the reported model is the epoch checkpoint with the highest
validation EX on the locked sample (protocol recorded in
`results/selection.json`).

### 3.4 Evaluation

Execution Accuracy (EX) is primary: predicted and gold SQL are executed on the
same SQLite database and result sets compared, with a 5-second wall-clock
guard; timeouts are a separate category, never silently scored as incorrect.
Exact Match (EM) is secondary and compares normalized SQL with **case-sensitive
string literals**. Component scores exclude clauses absent from both queries
(vacuously-true clauses previously inflated clause accuracy to ~99%).

### 3.5 Finalists and statistics (PENDING)

Three seeds {42, 123, 456} for the selected ternary configuration and for the
Qwen baseline; all finalists evaluated on the full 1,034-example dev split;
zero-shot baselines reported for both models. Uncertainty: seed mean ± s.d.;
significance: paired bootstrap over examples (10k resamples) with approximate
randomization as a robustness check; paired vectors are asserted row-aligned
before testing.

### 3.6 Engine matrix and energy (PENDING execution)

Paths: PyTorch eager, `torch.compile`, `llama.cpp` with TQ2_0 (1024-token
context, flash-attention on — dev-eval-lossless since P99 dev prompt length is
890 tokens). Metrics: decode/prefill tokens/s, time-to-first-token, end-to-end
latency, peak memory, and GPU energy from NVML sampled at fixed intervals
(tokens/joule). CPU energy is not measurable on the host and is reported as
unavailable rather than estimated.

### 3.7 Adapter–kernel gap protocol (PENDING execution)

For each adapted layer we compute ‖ΔW‖ = ‖(α/r)·BA‖_F and the ternary
quantization scale γ = mean(|W|). The fraction of adapter entries lost under
re-quantization is the fraction with |ΔW| < γ/2 (they cannot cross a rounding
boundary). We then measure EX and latency for: (A1) naive merge + ternary
re-quantization; (A2) dequantize → merge → recast to BF16; (A3) runtime LoRA
on a TQ2_0 base; (A4) adapter quantization to int8/int4/ternary.

## 4. Results

**PENDING.** All numbers will be generated by `notebooks/b1_local_runner.py`
(9 ablation runs) and `notebooks/b2_pipeline.py` (selection, finalists,
full-dev evaluation, statistics), and mirrored to
`results/v2/colab_runs/`. No result may be reported before those artifacts
exist.

## 5. Limitations

Single task family for the primary claim (multi-task transfer is tested
separately); one GPU class (L4) for GPU paths, with CPU paths measured on the
same host class; Spider's difficulty labels are heuristic in this release;
LoRA only — ternary-native adapters are related work, not baselines we train.

## 6. Reproducibility

Code, protocol and tests are in this repository. `tools/setup_runtime.sh`
provisions a fresh runtime idempotently; `tools/supervisor.py` runs the study
unattended and survives runtime reclamation by mirroring checkpoints locally
and restoring them before `--resume`. Test suite: 132 tests covering masking
correctness, statistics, evaluation semantics, callback behaviour, engine/energy
parsers and the ablation→finalist handoff policy.
