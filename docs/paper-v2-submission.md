# BitNet b1.58 LoRA for Text-to-SQL: A Deployment-Aware Study of Ternary Adaptation

> **Status: complete (2026-12-31).** Methods and protocol match the code in
> `src/`. Section 4 reports all B1 selection runs, B2 finalists/statistics, the
> controlled engine/energy matrix, adapter-gap analysis, A1–A4 escape paths
> (including the A3 base-only TQ2_0 control and fence-aware parser audit), and
> the multi-task transfer results (Tables 10–11).
>
> Prior work: `docs/paper-icincds2026.md` (accepted at ICINCDS 2026; not yet
> published—must be disclosed as an accepted-not-published prior conference
> paper when submitting v2). This v2 addresses the five ISCMI 2026 review
> concerns and adds four new contributions.
> Design: `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`.
> Engineering log: `docs/findings-v2.md` (E1–E120).

---

## Abstract

We present a deployment audit of Low-Rank Adaptation (LoRA) on a natively
ternary (1.58-bit) language model, BitNet b1.58-2B-4T, for cross-domain
Text-to-SQL on Spider, compared with Qwen2.5-3B NF4 under shared data, decoding
and paired statistics. The study combines a rank/module/learning-rate ablation
with full-dev finalist evaluation (n=1034, three seeds, paired tests), an
adapter–kernel gap analysis with four escape paths, a controlled engine/energy
matrix (GPU HF vs CPU-only llama.cpp TQ2_0), and multi-task transfer (CoNLL-2003
extraction, Banking77 classification). LoRA lifts BitNet from 20.60% strict
(23.89% fence-aware) to 35.14±0.34% EX and Qwen from 51.74% to 64.44±1.34% EX;
the Qwen lead is 29.3 pp (hierarchical 95% CI [-32.1, -26.4] pp, p<1e-4), with
errors concentrated on compositional SQL. On a seed-42 300-example subset,
naive latent ternary merge collapses BitNet to 0.0% EX (2.92% symbol flips),
while BF16 dequantize-merge reaches 36.7%, HF fake-quantized int8/int4 adapters
retain 35.0%, and runtime LoRA on qvac TQ2_0 reaches 45.0% after a ReLU² FFN
fix. A base-only TQ2_0 control scores 25.3% (strict 9.7%, outputs
markdown-fenced), making the same-runtime adapter gain +19.7 pp (95% CI
[+14.0, +25.3], p<1e-4); the A3-vs-HF-finalist gap (+9.3 pp) remains
cross-runtime descriptive. r32 is the curve-selected configuration; an r16
Stage-A re-evaluation reverses the ranking (55 vs 49). Multi-task transfer
confirms the pattern: BitNet reaches 77.8±1.4% entity F1 on extraction and
57.8±2.5% accuracy on Banking77 (Qwen 90.5±0.9%, 91.2±0.8%), with large
adaptation gains on both.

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
Text-to-SQL on Spider [1]) on one commodity GPU class (NVIDIA L4), with a
Qwen2.5-3B NF4 reference baseline [20] and a spec-defined analysis protocol
with documented deviations.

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
3. **A controlled engine matrix** (same prompts and testbed; GPU HF vs
   CPU-only `llama.cpp` TQ2_0) covering PyTorch eager, `torch.compile`,
   and `llama.cpp` (TQ2_0), with decode/prefill throughput, time-to-first-token,
   end-to-end latency, peak memory and GPU energy (tokens/joule via NVML).
4. **A multi-task transfer test** of the selected ternary LoRA recipe on
   structured extraction and classification, distinguishing a
   ternary-model property from a Text-to-SQL artifact.

We also report an engineering finding that materially affects reproducibility:
the standard HuggingFace/PyTorch path cannot execute ternary weights with
fused kernels, and several common defaults (`remove_unused_columns`,
epoch-only checkpointing, tokenizer regex handling) silently corrupt or waste
training on this model class. Each is documented with its failure signature.

**Relation to our prior accepted paper (v1).** An earlier single-seed,
T4-based ablation study was accepted at ICINCDS 2026 and is not yet published
[22]. v2 retains the Spider task formulation [1], the prompt/schema pipeline,
and the general LoRA ablation axes [2], but its reported evidence is new: the
L4 three-epoch sweep (which reverses v1's rank, module and learning-rate
conclusions), the three-seed full-dev finalists and paired statistics, all
adapter-gap and escape-path experiments including the A3 base-only control and
fence-aware parser audit, the controlled engine/energy matrix, the corrected
CoNLL/Banking77 transfer study [18,19], and the artifact/test harness. The v1
paper reported single-seed r4/attention 33.0% EX vs Qwen 57.0% EX on T4; it is
cited as prior work and this overlap is disclosed in the cover letter for
journal submission.

## 2. Related Work

**Text-to-SQL.** Spider [1] established cross-domain evaluation over 166
databases with disjoint train/dev schemas. Neural approaches (IRNet [6],
RAT-SQL [5]) added schema encoders; grammar-constrained decoding (PICARD [7])
improved validity; prompted proprietary models dominate leaderboards but are
not deployable offline. Fine-tuned small models in the 50–70% EX range remain
the practical baseline for on-premises deployment.

**Extreme quantization.** PTQ (GPTQ [8], AWQ [9]), QLoRA-style 4-bit
finetuning [3], and 8-bit block-wise methods [10] are well studied. BitNet
[12] and BitNet b1.58 [4,13] introduced
native ternary training with absmean quantization and reported perplexity
parity at matched parameter counts, with large theoretical energy savings on
specialized kernels.

**Ternary adaptation.** Concurrent work establishes that continuous adapters
do not compose with ternary weights without care: BitLoRA [14] constrains
adapter matrices to the ternary domain for on-device federated use; low-rank
ternary multiplicative adaptation [15] expresses sign-flips and zeroing as
merges into the ternary base; BitDistill [16] distils full-precision students
into ternary weights for tasks; QVAC Fabric [17] provides a cross-platform
LoRA finetuning path for BitNet. Our contribution is complementary: we
quantify what happens to a standard (continuous) LoRA adapter when it meets
production ternary kernels on a structured generation task, and we measure the
resulting accuracy–latency–energy frontier relative to a 4-bit Qwen2.5-3B NF4
reference baseline [20] on the same testbed (GPU HF versus CPU-only TQ2_0).

## 3. Methodology

### 3.1 Base models

- **BitNet b1.58-2B-4T** (`microsoft/bitnet-b1.58-2B-4T-bf16`) [4,13]: 2.4B
  parameters, ternary weights, BF16 activations. Loaded natively by
  `transformers` (verified on 5.21–5.24); the exact snapshot revision is
  recorded in every run's `metrics.json`.
- **Qwen2.5-3B, NF4 4-bit** (`bitsandbytes`, double quantization) [20]: the
  reference baseline. "Reference" means identical data, splits, decoding and
  evaluation statistics; the LoRA recipe differs by design: Qwen uses the
  spec's canonical recipe (r = 4, attention-only, lr = 2e-4, α = 8) while
  BitNet uses the curve-selected instance (r = 32, all modules, lr = 1e-4;
  harness-sensitive vs r16, §4.2; r16 has no full-dev evaluation), so the
  tuning asymmetry favours BitNet. Effective batch is 8 for both (BitNet
  micro-batch 1 × grad-accum 8; Qwen micro-batch 2 × grad-accum 4).

### 3.2 Data and splits

Spider 1.0 [1] (Kaggle mirror, verified 166 SQLite databases). The official train
split (7,000 examples) is divided 80/20 into 5,600 train / 1,400 validation
with a fixed seed; the official dev split (1,034 examples) is held out for all
reported numbers. A **locked 100-example sample** of the validation split,
generated once and archived with its index manifest and SHA-256, is used only
for hyperparameter selection. Because this selection validation is a random
split of the official training set, it shares databases with training rather
than reproducing Spider's cross-domain dev shift; this is a winner's-curse
contributor noted in §4.5.

*Documented limitation:* this Spider release ships **no gold difficulty
labels**. Difficulty strata in the paper therefore come from a documented
heuristic (`sql_logic.classify_difficulty`) and are reported as estimates, not
annotations; the locked sample is a seeded random draw of the validation split,
not a stratified one, and `data_audit.json` records this explicitly.

### 3.3 LoRA configuration and training

Frozen ternary base; continuous LoRA [2] adapters (implemented with PEFT [11])
on a subset of projections
(q,k,v,o = attention; gate,up,down = MLP; or all seven). Sweep (nine runs):
rank r ∈ {4, 8, 16, 32} at all-modules; the target-set ablation ∈ {all,
attention, MLP} anchored at r = 4; and learning rate ∈ {5e-5, 1e-4, 2e-4, 5e-4}
at the r4-attn anchor. The module and learning-rate ablations stay at r = 4
by design so each contrast varies one factor at a time, and `r4/attn` at lr
1e-4 serves as both the attention row and the learning-rate baseline
(`docs/findings-v2.md` §9). α = 2r throughout, dropout 0.05, AdamW, cosine
schedule, 50 warm-up steps, effective batch 8, max sequence length 2048,
3 epochs.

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
same SQLite database and result sets are compared with set semantics (row
order and duplicate multiplicity are ignored; two empty results match), with a
5-second wall-clock guard. Execution timeouts are recorded separately
(`ex_timeout`) and never silently counted as correct (they score zero in paired
vectors); every reported finalist evaluation had zero `ex_timeouts` and zero
`db_missing`. Generation timeouts (120 s) yield an empty prediction, recorded
in the per-example results. Exact Match (EM) is secondary and compares
normalized SQL with **case-sensitive string literals**. Component scores
exclude clauses absent from both queries (vacuously-true clauses previously
inflated clause accuracy to ~99%).

### 3.5 Finalists and statistics

Three seeds {42, 123, 456} for the selected ternary configuration and for the
Qwen baseline; all finalists evaluated on the full 1,034-example dev split;
zero-shot baselines reported for both models. Uncertainty: seed mean ± s.d.;
significance: paired bootstrap over examples (10k resamples) with approximate
randomization as a robustness check. In the all-seed hierarchical bootstrap,
examples are resampled once per replicate and the fixed seed pair deltas are
averaged; the interval therefore reflects example-sampling uncertainty, not
seed-population variance (seed variance is reported separately as s.d.).
Paired vectors are asserted row-aligned before testing, keyed on the
evaluator's per-example index (unique by construction) rather than on question
text, which can repeat.

Each evaluated row records the checkpoint it loaded, and a row whose
best-epoch adapter is unavailable is reported with that provenance instead of
being labelled with an epoch it does not represent (see Limitation 6). All
Stage D/E/F evaluations are complete; finalist and paired-statistics results
are in §4.5 (Tables 4–5).

### 3.6 Engine matrix and energy

Paths: PyTorch eager, `torch.compile`, and `llama.cpp` [21] with TQ2_0 (1024-token
context, flash-attention on — dev-eval-lossless since P99 dev prompt length is
890 tokens) for both the base and the runtime-LoRA (A3) path. Metrics:
decode/prefill tokens/s, time-to-first-token, end-to-end latency, peak memory,
and GPU energy from NVML sampled at fixed intervals (tokens/joule). CPU energy
is not measurable on the host and is reported as unavailable rather than
estimated. All paths use the same 200 prompts, 3 warmup prompts and greedy
decoding (`--temp 0 --seed 42` for llama.cpp). The qvac BitNet graph required
two compatibility fixes: LoRA tensors must bypass ternary `weight_quant` during
conversion, and the FFN must use squared ReLU (`LLM_FFN_RELU_SQR`) rather than
SiLU, matching the HF config's `hidden_act: relu2`; both patches are
idempotent, committed, and applied during provisioning of QVAC Fabric [17]
(pinned to revision `6b83d227…` for the reported runs).

### 3.7 Adapter–kernel gap protocol (r32 finalist; r4 analytic check in §4.3)

For each adapted layer we compute ‖ΔW‖ = ‖(α/r)·BA‖_F and the ternary
quantization scale γ = mean(|W|). The fraction of adapter entries lost under
re-quantization is the fraction with |ΔW| < γ/2 (they cannot cross a rounding
boundary). Because that fraction is 1.0 for any realistic adapter, the reported
measurement is the margin max|ΔW| / (γ/2) against per-tensor γ (§4.3). We then
measure EX and latency for: (A1) naive merge + ternary re-quantization; (A2)
dequantize → merge → recast to BF16; (A3) runtime LoRA on a TQ2_0 base
(feasibility-gated: reported only if adapter→GGUF conversion and
`llama-cli --lora` are verified on the build; otherwise the spec fallback
records A3 as unavailable and covers A2+A4). On this build A3 requires a
one-line compatibility patch to the converter (`BitNet.modify_tensors` must
not ternary-quantize LoRA tensors) and greedy decoding (`--temp 0 --seed 42`);
both are recorded in the artifact and findings log. (A4) adapter quantization to
int8/int4. All escape paths are compared on the same seed-42 300-example
Spider dev subset (`escape_paths.json`, manifest + SHA-256). A3 also includes a
base-only TQ2_0 control on identical rows, binary, GGUF and decoding (no
`--lora`). Because base zero-shot outputs are markdown-fenced (300/300),
zero-shot and base-only rows use a fence-aware extractor (first fenced block,
then the existing strict cleanup) and report strict-parser sensitivity; all
fine-tuned/A3 outputs contain 0 fences and are unchanged. The analytic
margin (<1 in every layer) predicts zero symbol flips for a merge on the
dequantized ternary grid; because the HF base stores latent BF16 weights, the
latent-merge flip count (60.86M / 2.084B entries, 2.92%) is also measured and
both A1 variants are reported (Table 9).

## 4. Results

> **Status: complete (2026-12-31).** This section is written from committed
> artifacts, not from memory or intention. Every number below names the file or
> table it came from; multi-task results are in §4.7 and Tables 10–11.

### 4.1 What the evidence currently covers

| Block | Artifact | n | Seeds | Status |
|---|---|---|---|---|
| B1 rank sweep | `results/v2/b1_running_curves.json` | 100 (selection sample) | 42 | complete (4 ranks; r32 epoch-2 eval lost, §4.2) |
| B1 module ablation | `results/v2/b1_running_curves.json` | 100 | 42 | complete (all, attn, mlp) |
| B1 LR sweep | `results/v2/b1_running_curves.json` | 100 | 42 | complete (four LRs) |
| Adapter–kernel gap | `results/v2/adapter_gap.json` | 210 layers | 42 | **complete for r32 finalist** (210/210 collapse, margins 0.0095–0.1469) |
| Escape paths A1-A4 | `results/v2/escape_paths.json` + `escape_a3_base/*` | 300 (seed-42 subset) | 42 | **complete** (A1 0.0%, A1b 24.0%†, A2 36.7%, A3 45.0%, A3 base 25.3%, A4 35.0%; finalist subset 35.7%) |
| Finalists, full dev | `results/v2/b2/<label>/eval_summary_dev.json` | 1034 | {42,123,456} | **6/6 complete** (BitNet 35.14±0.34% EX; Qwen 64.44±1.34% EX) |
| Engine matrix, energy | `results/v2/benchmark_*.json` | 200 prompts | 42 | **complete** (3 HF / 2 llama.cpp rows in Table 6 — base TQ2_0 + A3 LoRA; 1 superseded SiLU-bug artifact excluded as provenance; CPU energy n/a) |
| Multi-task transfer | `results/v2/phase3/*` | 200 test rows/task; 100 val | {42,123,456} | **complete** (CoNLL extraction F1 and Banking77 accuracy; Tables 10–11; E110 sampling + E117 parser fixes) |
| Paired statistics | `results/v2/b2/stats_pairs_all.json` | 1034 | 3 seed-matched pairs | **complete** (seed42 Δ -27.95 pp; all-seed Δ -29.30 pp, CI [-32.11, -26.43], p<1e-4) |

Selection numbers come from the locked 100-example validation sample
(`val_sample_100.jsonl`, seed 42, `stratified: false`). They are selection
evidence only: they are *not* the paper's headline accuracy, which must come
from full Spider dev (n = 1034) with three seeds.

### 4.2 Rank sweep (selection evidence, complete)

| Rank | Epoch 1 | Epoch 2 | Epoch 3 | Best (epoch) | Train h | Adapter |
|---|---|---|---|---|---|---|
| 4 | 32.0 | 40.0 | 37.0 | 40.0 (2) | 4.99 | 20.7 MB |
| 8 | 36.0 | 48.0 | 44.0 | 48.0 (2) | 5.22 | 41.3 MB |
| 16 | 38.0 | 48.0 | 50.0 | 50.0 (3) | 4.62 | 82.6 MB |
| 32 | 41.0 | — | 52.0 | 52.0 (3) † | 3.02* | 165.1 MB |

All eleven evaluations that ran scored 100 examples with zero EX timeouts and
zero missing databases. Best-epoch EX on the B1 curve is monotone in rank —
40.0 < 48.0 < 50.0 < 52.0 — and so is the epoch-1 ordering (32.0 < 36.0 < 38.0
< 41.0). v1 reported the opposite (r4 29.0% > r8 23.0%) and concluded that
larger adapters overfit the ternary manifold; at this scale every larger rank
beats r4 at every scored epoch, so that conclusion is not supported under the
v2 selection protocol (magnitudes remain harness-sensitive; see below). Three
cautions keep it preliminary: the whole sweep is one seed at n = 100; adjacent
rank gaps are 2 points (two examples on the 100-example sample); and r16's and
r32's advantages appear only at the final epoch while r4 and r8 peak at epoch
2, so the gain looks late rather than broad.

Two provenance notes belong with the table. r16 was resumed from
`checkpoint-300` after a runtime stop, so its 4.62 h excludes the discarded
half-hour and its epoch-1 score came from a partially trained schedule. r32's
epoch-2 evaluation was killed mid-run when the runtime was stopped, and the
epoch adapter had not yet been written, so the cell is a genuine loss (—) rather
than an omission; its wall-clock (*) is estimated as 1.78 h measured after the
resume plus ~1.24 h before it, and is marked as estimated in the artifact.
† The r32 cell is the spec-defined curve-selected instance only; the standalone
Stage-A re-evaluation of the same exact epoch-3 adapters reverses the ordering
(r16 55.0 vs r32 49.0). r16 has no full-dev evaluation, so we do not claim r32
is definitively better.

The numbers in this table are B1's own per-epoch evaluations, i.e. each value
was produced by the model as it existed at that step. The later selection pass
re-evaluates each run from whatever adapter survived; Table 1 reports both
columns side by side (curve best EX = selection basis; Stage-A re-eval EX =
standalone re-evaluation). Where the two disagree, the spec-defined
selection basis is the B1 curve: r32 wins on the curve (52.0 vs r16 50.0) while
r16 wins on the standalone re-evaluation (55.0 vs r32 49.0). Both r16 and r32
were evaluated from their exact epoch-3 adapters, so this is harness variance
on identical checkpoints, not a checkpoint substitution; the ranking sensitivity
is reported explicitly and an exploratory r16 full-dev evaluation is the
cheapest way to settle it. Until such a comparison is run, r32 is the
curve-selected configuration, not a definitively superior rank. For r4 and r8
the epoch-level saves were lost with a
reclaimed runtime (Limitation 6), so their re-evaluated rows carry a † and name
the surviving substitute checkpoint used; those two rows are not directly
comparable to the exact-epoch rows.

The module and learning-rate ablations are anchored at rank 4 by design: the
module rows (`r4/all`, `r4/attn`, `r4/mlp`) vary one factor at a time, and
`r4/attn` at lr 1e-4 simultaneously serves as the learning-rate sweep's
baseline. Anchoring them at the selected rank instead would change rank and
modules (or rank and learning rate) together and make the contrasts
uninterpretable, so Table 2 and Table 3 are reported at the r4 anchor and are
not expected to track the winner of Table 1.

**Module ablation (complete at the r4 anchor).** Both single-module arms trail
all-modules at every epoch. Attention-only reaches 23.0 / 26.0 / 24.0 (best
26.0 at epoch 2) and MLP-only 27.0 / 31.0 / 34.0 (best 34.0 at epoch 3) against
32.0 / 40.0 / 37.0 (best 40.0) for all-modules. At best epoch that is a 14-point
deficit for attention and a 6-point deficit for MLP. Two readings follow: adapting
all projections is best, and within the single-module arms the MLP projections
carry more of the adaptation signal than attention. Both readings cut against v1,
which reported attention-only adaptation as the better choice; the same caveats
apply (one seed, n = 100, adjacent best-epoch gaps of 6 points), so the
learning-rate sweep at the r4-attn anchor and the 3-seed full-dev stage are what
turn this into a claim.

**Learning-rate sweep (complete at the r4-attn anchor).** Best-epoch EX rises monotonically with the learning rate: 5e-5 18.0 < 1e-4 26.0 < 2e-4 37.0 < 5e-4 49.0 (epoch curves 17/18/16, 23/26/24, 30/37/35, 31/46/49). Two readings follow. The default 1e-4 is badly under-tuned for attention-only adaptation — it is 23 points below 5e-4 at best epoch — so the low learning rate the v1 study called optimal is an artefact of evaluating too few epochs at a small rate. And 5e-4 is the only arm still improving at the last epoch (31 → 46 → 49) while the three lower rates all peak at epoch 2, so the optimum may lie at or above the top of the grid. Caveats: one seed and n = 100; the four LR arms span 18 to 49 points; and on the curve-best basis the best configuration in B1 overall is r32/all at 52.0, just above the 5e-4 attention-only arm at 49.0, while Stage-A re-evaluation ranks r16 above r32, so the two axes interact and the rank ordering is harness-sensitive.

### 4.3 Adapter–kernel gap and deployment escape paths (complete)

Ternary rounding at the model's absmean scale destroys the adapter rather than
degrading it. The r4 analytic check (`checkpoint-2100`) gave: over 210 adapted
projection matrices, γ = 2.1729 (element-weighted mean |W|), α/r = 2.0,
round-to-zero fraction 1.0000, 210/210 layers collapsing, margins
0.0065–0.0630 of the rounding boundary, mean ‖ΔW‖ 10.26. For the B2 finalist
r32 adapter (`checkpoint_epoch3`) the measured values are: round-to-zero
fraction 1.0000, **210/210 layers collapsing**, margins **0.0095–0.1469**,
mean ‖ΔW‖ **19.2332**, max per-tensor |ΔW| 0.168, global γ 2.1729 (per-tensor
γ 0.74–4.60); Table 7 lists the lowest-margin layers. The naive latent merge
is **not bit-exact** even though every ΔW entry is below γ/2 per tensor:
60,858,422 / 2,084,044,800 weight entries (2.92%) flip ternary symbol because
the HF base stores latent BF16 weights whose rounding residues sit near grid
boundaries.

On the locked 300-example Spider dev subset (seed 42, manifest SHA-256
`894e1a4a8b77…`; finalist runtime-LoRA reference **35.67% EX / 23.0% EM**,
107/300; HF zero-shot base **24.0% EX / 5.0% EM**, 72/300 under fence-aware
extraction, strict 18.67% / 4.67%, 56/300; all finalist/A3 outputs contain 0
fences and are unchanged), Table 9 reports the measured escape frontier:

- **A1 naive latent ternary merge:** **0.0% EX / 0.0% EM**. After correcting a
  harness representation bug (latent scaling so online BitNet quantization
  reconstructs `γ·merged_s`; weight-level probe on layer 0 matched to max abs
  difference 0.00123), all 300 outputs still collapse into comma repetitions
  of length 256; the 2.92% symbol flips are catastrophic for the ternary
  network. This is an empirical merged-model evaluation, not a harness
  artifact.
- **A1b ternary-grid merge:** **0.0 changed symbols** by the margin proof (<1
  in every layer). No merged-model inference was run: the merged model equals
  the base by construction, so its HF endpoint is the fence-aware HF zero-shot
  base on the same 300 rows (**24.0% EX / 5.0% EM**, 72/300; strict 18.67% /
  4.67%). On the qvac TQ2_0 runtime the corresponding base-only control scores
  25.33% EX (76/300), not 24.0%; the two are different model/runtime endpoints.
  This is a derived analytic endpoint, not an independent measurement.
- **A2 dense BF16 (dequantize ternary base → merge LoRA → dense run):**
  **36.67% EX / 22.0% EM**, 110/300, 4.98 GB VRAM, 15.5 min (4.84 GB checkpoint;
  ternary eligibility lost). Adaptation survives at finalist-level accuracy.
- **A3 runtime LoRA on TQ2_0 (patched qvac build) vs base-only control:**
  **45.0% EX / 30.33% EM**, 135/300, 0 timeouts, 0 errors, 86.5 MB adapter
  GGUF. The runtime path differs from HF evaluation (qvac BitNet graph lacks
  HF's 8-bit activation quantization and runs greedy with a fixed token
  budget); the adapter is verified to be applied (adapter GGUF tensors/α/r
  match the PEFT adapter, base TQ2_0 weights match HF online ternary
  quantization) and, after patching the qvac FFN activation SiLU→ReLU²,
  first-prompt output equals the gold SQL. The **base-only TQ2_0 control** on
  the same binary/GGUF/prompts and identical 300 rows (no `--lora`) scores
  **25.33% EX / 1.67% EM** (76/300, 0 timeouts/errors; raw outputs are
  markdown-fenced in 300/300 rows, so strict `extract_sql` gives 9.67%,
  29/300). Under the same fence-aware scorer the same-runtime paired A3-vs-base
  gain is **+19.67 pp** (95% CI [+14.00, +25.33], p<1e-4; discordant 73 vs 14),
  isolating the adapter effect from the engine; qvac base is statistically
  indistinguishable from HF zero-shot base (+1.33 pp, 95% CI [-3.00, +5.67],
  p=0.60) and below the HF finalist (-10.33 pp, 95% CI [-16.33, -4.33],
  p=0.0004). On the identical 300 rows A3 vs HF finalist is +9.33 pp (95% CI
  [+4.67, +14.00], p<1e-4; discordant 41 vs 13), still a cross-runtime
  descriptive comparison rather than an apples-to-apples engine claim.
- **A4 HF fake-quantization of the adapter:** int8 **35.0% EX / 23.33%
  EM** (105/300, 0.755% relative adapter error, 43.3 MB theoretical packed
  size) and int4 **35.0% / 23.33%** (105/300, 13.69% error, 21.6 MB). These
  are HF `evaluate_spider --adapter_quant_bits` fake-quantization runs, not a
  TQ2_0 runtime measurement; int8/int4 GGUF packaging was not benchmarked.
  Adapter precision is robust to int4 with no measured EX loss relative to
  the finalist reference.

The margin is the right measurement because the round-to-zero fraction is 1.0
for any realistic adapter. The practical deployment conclusion is that naive
latent merge (A1) collapses, grid merge (A1b) discards the adaptation
entirely, while BF16 dequant-merge (A2) preserves it and runtime LoRA (A3)
raises same-runtime TQ2_0 accuracy from 25.3% base to 45.0% (+19.7 pp, paired
p<1e-4; CPU-only, so its comparison to the GPU HF finalist remains
cross-runtime descriptive); HF adapter fake-quantization (A4) documents that
the adapter tolerates int4 precision loss, not that a TQ2_0 int4 runtime was
built.

### 4.4 Zero-shot full-dev baselines (complete)

Without any adapter, on the full 1034-example Spider dev set, under the same harness as the
finalists (zero timeouts, zero missing databases):

| base model (no adapters) | full-dev EX (strict) | full-dev EX (fence-aware) | full-dev EM (fence-aware) | n |
|---|---|---|---|---|
| BitNet b1.58-2B-4T (BF16 base) | 20.6% | **23.9%** | 4.06% | 1034 |
| Qwen2.5-3B 4-bit (NF4 base) | 51.7% | **51.7%** | 10.15% | 1034 |

BitNet base outputs are markdown-fenced (1023/1034 rows), so the strict
`extract_sql` understates them (20.60% EX / 3.87% EM); a post-hoc fence-aware
rescore of the stored generations gives **23.89% EX / 4.06% EM** (247/1034;
on the 300-row subset strict 56/300 -> fence-aware 72/300). Qwen base has 0
fences and is unchanged, and all fine-tuned finalists emit bare SQL (0
fences), so their reported scores are identical under both extractors. Under
the fence-aware numbers the un-adapted ternary base trails the 4-bit Qwen base
by 27.8 points of execution accuracy (31.1 points strict): whatever the
fine-tuned finalists achieve, closing that gap is the adaptation's job, and
the zero-shot numbers are the floor against which Tables 4-5 are read.

### 4.5 Finalists on full Spider dev and paired significance (complete)

On the full 1034-example dev split (three seeds {42,123,456}, best-epoch
checkpoints, 0 execution timeouts, 0 missing databases):

| Finalist | Best-epoch checkpoint | Full-dev EX | Full-dev EM |
|---|---|---:|---:|
| BitNet r32/all, seed 42 | `checkpoint_epoch3` | 35.49% | 22.82% |
| BitNet r32/all, seed 123 | `checkpoint_epoch2` | 35.11% | 22.73% |
| BitNet r32/all, seed 456 | `checkpoint_epoch3` | 34.82% | 22.15% |
| Qwen2.5-3B NF4, seed 42 | `checkpoint_epoch2` | 63.44% | 41.10% |
| Qwen2.5-3B NF4, seed 123 | `checkpoint_epoch3` | 65.96% | 41.97% |
| Qwen2.5-3B NF4, seed 456 | `checkpoint_epoch2` | 63.93% | 42.75% |
| **BitNet mean ± s.d.** | | **35.14 ± 0.34%** | **22.57 ± 0.36%** |
| **Qwen mean ± s.d.** | | **64.44 ± 1.34%** | **41.94 ± 0.83%** |

Both models improve substantially over their zero-shot bases: BitNet
23.89% (fence-aware; strict 20.60%) → 35.14% (+11.3 pp; +14.5 pp strict) and
Qwen 51.74% → 64.44% (+12.7 pp), so the adaptation gain is comparable
(+11-13 pp) and the base-capability gap persists. The seed-42 pair is 35.49% vs 63.44% EX: Δ = -27.95 pp
(paired-bootstrap 95% CI [-31.24, -24.66], p<1e-4; approximate randomization
p<1e-4). Across all three seed-matched pairs the hierarchical paired
bootstrap gives Δ = -29.30 pp (95% CI [-32.11, -26.43], p<1e-4; per-seed
-27.95 / -30.85 / -29.11; BitNet-only rows 45/38/43 vs Qwen-only 334/357/344).
Any-of-three-seeds oracle EX is 42.84% (BitNet) and 73.98% (Qwen), and the
selection-sample ordering (Qwen 69-82 vs BitNet 41-57) anticipates the
full-dev ordering; selection-best epochs overestimate full-dev accuracy by
~16–22 pp, a winner's-curse/selection-sample caveat reported rather than
hidden.

Per-example structure explains where the gap lives (seed 42; heuristic SQL
strata; strata are non-exclusive because a query can contain multiple clauses,
so counts sum to more than 1034): BitNet vs Qwen EX on JOIN prompts 17.0% vs
42.5% (n=412), GROUP BY
37.5% vs 52.0% (n=277), ORDER BY 43.1% vs 61.0% (n=241), HAVING 29.1% vs
51.9% (n=79), set operations 9.8% vs 39.0% (n=82), subqueries 14.5% vs
44.6% (n=83). BitNet's errors concentrate on compositional SQL; Qwen's lead
is broad rather than confined to one stratum.

### 4.6 Engine matrix and energy (complete)

On 200 fixed prompts (3 warmups; Table 6), PyTorch eager and `torch.compile`
BitNet both decode at ~6.3–6.5 tok/s with TTFT 161–165 ms, 4.96 GB peak VRAM
and NVML energy 485.8 / 498.5 J per prompt (0.113–0.116 tok/J); in this setup
`torch.compile` adds little latency at batch 1, and we did not profile the
kernel-level breakdown. Qwen2.5-3B NF4 eager decodes at 8.8 tok/s,
prefill 1883 tok/s, TTFT 145 ms, 2.11 GB VRAM, 168.3 J/prompt (0.203 tok/J).
The CPU-only `llama.cpp` TQ2_0 base path decodes at **11.1 tok/s** with no
measurable NVML energy/VRAM (n/a); its TTFT/prefill means over valid rows are
8.39 s / 30.3 tok/s (184/200 rows valid; 16 rows lacked prompt token counts and
are excluded), and the runtime-LoRA (A3) benchmark decodes at 9.4 tok/s,
TTFT/prefill 3.29 s / 27.3 tok/s (135/200 valid). These llama.cpp rows use
greedy decoding and fixed-length generation without SQL stop strings, so their
e2e latency is not task latency; CPU energy is unavailable rather than
estimated, and missing-perf rows are excluded from TTFT/prefill means in both
the artifact and Table 6. The qvac BitNet FFN activation must be squared ReLU
(patched; E108) for valid throughput/generation; the pre-patch SILU build's
benchmark is preserved only as provenance and excluded from Table 6.

### 4.7 Multi-task transfer (complete)

Phase-3 runs CoNLL-2003-as-JSON extraction [18] (micro entity F1) and Banking77
intent classification [19] (accuracy) across BitNet and Qwen2.5-3B NF4 [20]. The
seed-42 grid over rank {4,16} × modules {attn, all} is selected on a 100-example
validation subset; winners are retrained for seeds 42/123/456 and scored on
the seed-42 200-example subset of each task test split; zero-shot base models
are scored on the same test rows. Banking77 training uses a seed-locked random
5,000-row sample covering all 77 labels and test uses the full 3,080-row split
(all 77 labels), after an audit found the initial ordered prefix slice covered
only 40/77 train and 25/77 test labels (E110). Phase-3 reports the final
epoch-2 checkpoint; configuration selection uses the task validation split and
no best-val-epoch checkpoint is selected (no per-epoch task-EX callback). A
stop-criterion bug that truncated extraction JSON at the first inner `}` (all
validation F1 scores 0.0) was found and fixed before test evaluation
(balanced-brace check; E117); stale all-zero validation files are quarantined.

Validation choices (seed 42, n=100): extraction selects r16/all for both models
(BitNet F1 0.836, Qwen 0.971); classification selects r16/all for BitNet
(0.64) and r16/attn for Qwen (0.88, tied with r4/all 0.88 at n=100;
deterministic first-max order resolves the tie). Table 10 reports test results:
LoRA lifts BitNet extraction from 26.1% zero-shot to **77.8 ± 1.4%** entity F1
and classification from 14.0% to **57.8 ± 2.5%** accuracy; Qwen reaches
**90.5 ± 0.9%** F1 and **91.2 ± 0.8%** accuracy (zero-shot 25.3% / 28.5%).
Adaptation gains are **+51.7 pp** (BitNet extraction), **+65.2 pp** (Qwen
extraction), **+43.8 pp** (BitNet classification) and **+62.7 pp** (Qwen
classification). The Qwen lead persists on both tasks (~12.7 pp extraction,
~33.3 pp classification), mirroring the full Spider ordering. Table 11
classifies extraction failures over 600 test predictions per model: zero JSON
parse failures after E117, with span-boundary errors (111 vs 36) and other
errors (30 vs 6) dominating BitNet's gap; type errors are 53 vs 38. Paired
bootstrap statistics from the per-example records (`tools/phase3_paired_stats.py`,
`results/v2/phase3/phase3_paired_stats.json`; 10k resamples) confirm the
ordering on every seed: extraction micro-F1 differences (BitNet minus Qwen)
-0.107 (95% CI [-0.153, -0.062]), -0.152 [-0.200, -0.107] and -0.122 [-0.165,
-0.080]; classification accuracy differences -31.5 pp [-38.5, -24.5], -35.0 pp
[-42.0, -28.0] and -33.5 pp [-40.5, -26.5] (seeds 42/123/456); bootstrap and
randomization p<1e-4 throughout. Adaptation gains over zero-shot are also
significant on every seed: extraction BitNet +50.1 to +52.9 pp, Qwen +64.4 to
+66.2 pp; classification BitNet +41.5 to +46.5 pp, Qwen +62.0 to +63.5 pp.
On the 200-example Banking77 test subset 74/77 labels appear (1–7 examples per
covered label), so task accuracies are estimates over a seed-locked subset;
seed spread is also reported as s.d.

Regenerate: `python tools/make_paper_tables.py` (tables 1–9 + 5/8/9 updates),
`python tools/phase3_report.py` (tables 10–11 from Phase-3 artifacts),
`python tools/build_zip.py` (runtime snapshot).

## 5. Limitations

**Protocol deviations that a reader must know (recorded as they happened):**

1. **Effective batch is 8, not 16.** The design document specifies 16; the
   implemented and executed value is `micro-batch 1 × grad-accum 8 × 1 GPU = 8`.
   Every run's `metrics.json` records the executed value. The paper states 8.
2. **Per-epoch validation EX uses a single 100-example locked sample**
   (`val_sample_100.jsonl`, seed 42) for hyperparameter selection, while all
   reported accuracy comes from the full dev split (n=1034) with three seeds.
   Selection evidence is labelled as such throughout and is never mixed with
   reported numbers.
3. **Spider's difficulty labels are heuristic in this release.** The dataset
   ships no gold difficulty annotations, so all difficulty-stratified tables
   come from a documented `classify_difficulty` heuristic and are reported as
   estimates. The locked sample is therefore a seeded draw, not a stratified
   one; `data_audit.json` records `stratified: false`.
4. **Training configuration was held fixed across the nine sweep runs.** A
   measured throughput analysis (`docs/optimization-research.md`) identifies
   levers worth 20–45% (disabling gradient checkpointing, micro-batch 2×4,
   batched validation decoding), but none was applied mid-sweep because runs 1–2
   were already trained and a mid-ablation change would make the ranking depend
   on a disclosure argument rather than identical settings. The levers, their
   expected savings and their numerical risk are documented for replication.
5. **Long runs are subject to runtime reclamation.** Checkpoints are written
   every 100 optimizer steps and adapter weights are mirrored off-host; runs
   resume with `--resume`. This has occurred: a ~13 h outage killed the driver
   process and the runtime, costing ~17 compute units and ~2.5 h of one
   in-flight run, which was restarted from scratch. Runs that were already
   complete were restored from the local artifact mirror and were **not**
   repeated; the restarted run's stale validation entry was replaced rather
   than retained. Total budget consumed to date and remaining balance are
   tracked in `docs/findings-v2.md`.
6. **Two completed sweep runs cannot be evaluated at their best epoch.** The
   epoch callback writes `checkpoint_epoch{N}`, but the off-host mirror carried
   only Trainer's `checkpoint-N`, and `save_total_limit` retains the last three.
   When a runtime was reclaimed, the best-epoch adapters for the r4 and r8 runs
   were lost; only a later step checkpoint survived (step 2100 and step 1300
   respectively, against best epochs at step 1400). Any full-dev row for those
   two configurations is therefore measured on the surviving checkpoint and is
   labelled with the checkpoint it used, not with the epoch whose validation
   score is in the sweep table. The mirror now carries epoch saves, so r32
   onward and every B2 finalist keep their best-epoch adapter; the affected rows
   are reported with an explicit provenance note rather than silently.
7. **LoRA only.** Ternary-native adapters (BitLoRA, low-rank ternary
   adaptation) are discussed as related work, not trained as baselines.
8. **Engine and energy coverage is partial by construction.** CPU ternary
   paths are benchmarked at a 1024-token context, which is lossless for this
   evaluation set (dev P99 prompt = 890 tokens) but not for the training split.
   `llama.cpp` TQ2_0 is a CPU-only path: it reports wall-clock throughput and
   latency, and CPU energy is not measurable on the host (recorded as
   unavailable rather than estimated); NVML energy applies to the GPU/HF paths
   only. The TQ2_0 path required two qvac patches: LoRA tensors must bypass
   ternary `weight_quant` in conversion, and the BitNet FFN must use squared
   ReLU instead of SiLU (E92/E108). The engine matrix is same-prompt and
   same-testbed, not same-hardware for the CPU TQ2_0 rows. The runtime-LoRA path also differs from HF
   evaluation in that qvac's BitNet graph does not apply the HF 8-bit activation
   quantization and uses a fixed token budget. A base-only TQ2_0 control on the
   same qvac runtime/binary/GGUF and 300 rows scores 25.33% EX (strict 9.67%
   because base outputs are markdown-fenced in 300/300 rows; 0 timeouts/errors)
   versus A3 runtime LoRA 45.0% (0 fences, unchanged): the same-runtime paired
   gain is +19.67 pp (95% CI [+14.00, +25.33], p<1e-4), isolating adaptation
   from the engine. qvac base is statistically indistinguishable from the
   fence-aware HF zero-shot base (25.33% vs 24.0%, p=0.60), and the
   A3-vs-HF-finalist difference (+9.33 pp, 35.67% on the same subset) remains
   cross-runtime descriptive. Post-hoc fence-aware rescoring also raises the
   BitNet HF zero-shot full-dev baseline from 20.60% to 23.89% EX (EM 3.87% ->
   4.06%; 0 fences in all finalist/A3 outputs so their scores are unchanged).
   llama.cpp TTFT/prefill means exclude rows whose prompt perf line was missing
   (base 184/200, LoRA 135/200 valid); decode means use all rows.
9. **The adapter-kernel gap protocol measures escape paths on a 300-example
   subset**, not all possible deployment strategies; in particular it does not
   evaluate a ternary-native adapter merged into the ternary base, which is a
   different research direction (ternary-aware adapters such as BitLoRA-style
   constrained deltas are future work). For the r4 adapter, the margin proof
   shows 210/210 layers collapse under grid re-quantization; for the stronger
   r32 finalist the measured latent-merge flip count is 60,858,422 /
   2,084,044,800 entries (2.92%) across 210 layers. A1 latent merge empirically
   collapses to 0.0% EX; A1b grid merge is a derived analytic endpoint (0 flips
   by proof, not a merged-model run) equal to the fence-aware zero-shot base
   (24.0% EX; strict 18.67%); A2 BF16 gives 36.67%; A3 runtime LoRA gives 45.0%
   versus 25.33% for the same-runtime TQ2_0 base control (+19.67 pp, p<1e-4),
   with the A3-vs-HF-finalist comparison (35.67%) remaining cross-runtime
   descriptive; and A4 is HF fake-quantization (not TQ2_0 runtime) with
   int8/int4 both 35.0%. A2/A4 use the same seed-locked rows.
10. **Phase-3 task protocol.** Banking77 was regenerated with a seed-locked
   random 5,000-row training sample covering all 77 labels and the full
   3,080-row test split after the original ordered prefix slice was found to
   cover only 40/77 train and 25/77 test labels (E110). Task configuration
   selection uses the 100-example validation subset; Phase-3 evaluates the
   final epoch-2 checkpoint (no per-epoch task-EX callback), not a
   best-val-epoch checkpoint. Test evaluation scores the seed-42 200-example
   subset of each task test split (Banking77 subset covers 74/77 labels at
   1–7 examples per covered label; the full Banking77 file is 3,080 rows), so
   task metrics are subset estimates; paired seed-level bootstrap and
   randomization tests are reported in §4.7 (10k resamples; classification
   accuracy and extraction micro-F1), together with seed s.d. The extraction
   validation initially scored all-zero F1 because the stopping criterion
   halted at the first inner `}` of nested entity JSON; this was fixed before
   any test evaluation (balanced-brace check, E117), stale validation files are
   quarantined, and extraction test JSON parse failure rate is 0% (Table 11).
   Qwen's classification validation winner r16/attn tied r4/all at 0.88 on
   n=100 and was resolved by deterministic first-max order.
11. **Baseline and ablation scope.** Qwen receives a single canonical recipe
   (r4/attn, lr 2e-4) without a selection-sample sweep, and the BitNet sweep is
   factor-at-a-time (rank at lr 1e-4/all-modules; modules and LR anchored at
   r4), so learning-rate × rank/module interactions are not identified.
   Differences between the two models therefore describe these two pipelines,
   not a causal quantization effect; the asymmetry favours BitNet in tuning
   budget. Ternary-native adapters are not trained (Limitation 7).

**Threats to validity specific to this study:**

- *Replication of prior ablations.* The v1 study concluded that rank 4 is
  optimal and that larger adapters overfit the ternary manifold. In the v2
  selection sample the ordering reverses: rank 8 leads rank 4 at **every**
  epoch of the three-epoch schedule (36.0 vs 32.0 at epoch 1; 48.0 vs 40.0 at
  epoch 2; 44.0 vs 37.0 at epoch 3), i.e. +4, +8, +7 points, and +8 at the
  selected epoch. This is **preliminary** — one seed, n=100, all-modules only,
  and a single pair of configurations — and it is precisely the hypothesis the
  three-seed finalist stage tests. Note also that **both** v2 runs peak at
  epoch 2 of 3, so selecting the final checkpoint (v1's implicit behaviour)
  would have penalised both, independently of rank.
- *One run per sweep cell.* The nine sweep configurations are trained with a
  single seed (42) because they exist to select a hyperparameter set, not to
  support a claim about seed variance; only the finalists are trained with
  three seeds {42, 123, 456} and reported with standard deviations.
- *Hardware and stack change.* v1 ran on Tesla T4 with compilation disabled by
  hardware; v2 runs on L4 with the standard PyTorch path. Absolute numbers are
  therefore not directly comparable across versions, and the paper reports them
  separately with their hardware.
- *Statistical power.* With n=1034 dev examples, a paired test can resolve
  differences of roughly 2–3 points at conventional significance; smaller
  differences are reported with confidence intervals rather than as findings.

## 6. Reproducibility

Code, protocol and tests are in this repository. `tools/setup_runtime.sh`
provisions a fresh runtime idempotently; `tools/supervisor.py` runs the study
unattended and survives runtime reclamation by mirroring checkpoints locally
and restoring them before `--resume`. Test suite: 386 tests covering masking
correctness, statistics, evaluation semantics, callback behaviour, engine/energy
parsers and the ablation→finalist handoff policy. A reviewer-facing artifact
bundle (per-example JSONs, manifests/hashes, selection/statistics/paired JSONs,
and Phase-3 results; weights excluded for size) is assembled by
`tools/build_artifact_bundle.py` and documented in `docs/artifact-availability.md`;
qvac is pinned to revision `6b83d2277393ac288dedeaabbef0d143a05cffbf` and the
runtime environment pins are recorded there.

## 7. Conclusion

The completed blocks support five claims. First, on the locked selection
sample the curve-based v2 sweep reverses v1's rank and module conclusions:
curve-best EX is r4 40.0 < r8 48.0 < r16 50.0 < r32 52.0, all-modules beats
both single-module arms at rank 4 (40.0 vs 34.0 MLP and 26.0 attention), and
learning rate is monotone at the r4-attn anchor (5e-5 18.0 < 1e-4 26.0 <
2e-4 37.0 < 5e-4 49.0). However, on the identical epoch-3 adapters the
standalone Stage-A re-evaluation ranks r16 55.0 above r32 49.0; the rank
ordering is harness-sensitive, so we claim only the spec-defined curve
selection of r32 (and, if run, its full-dev comparison), not monotonic
superiority, and report both columns. Second, LoRA adaptation works on both
bases on full Spider dev (n=1034, 3 seeds): BitNet r32/all 35.14 ± 0.34% EX vs
23.89% fence-aware zero-shot (20.60% strict; +11.3 pp fence-aware / +14.5 pp
strict) and Qwen2.5-3B NF4 64.44 ± 1.34% EX vs 51.74% zero-shot (+12.7 pp).
Qwen's accuracy lead is 29.30 pp (hierarchical paired-bootstrap
95% CI [-32.11, -26.43], p<1e-4); adaptation does not close the base-capability
gap, and the errors concentrate on compositional SQL. Third, the
adapter–kernel gap is structural: for the r4 adapter every one of 210 layers
collapses under ternary re-quantization (margins 0.0065–0.0630), and for the
r32 finalist 60.86M / 2.084B weight entries (2.92%) flip under naive latent
merge, collapsing accuracy to 0.0% on the deployment subset; the derived
grid-merge endpoint (0 flips by proof; not a measured run) equals the
fence-aware 24.0% zero-shot base (strict 18.7%), while dense BF16 (36.67%)
preserves adaptation; HF fake-quantization of the adapter retains 35.0% at
int8/int4 (not a TQ2_0 runtime measurement), and runtime LoRA on TQ2_0 reaches
45.0% versus 25.33% for the same-runtime base control (+19.67 pp, p<1e-4)
after patching the qvac FFN activation to ReLU² (the A3-vs-HF-finalist
comparison remains cross-runtime descriptive). Fourth, the engine matrix puts
BitNet HF eager/compile at 6.3–6.5 decode tok/s and ~486–498 J/prompt (0.113–
0.116 tok/J), Qwen NF4 at 8.8 tok/s and 0.203 tok/J, and CPU TQ2_0 at 11.1
(base) / 9.4 (LoRA) tok/s with energy unmeasurable on the host and much higher
TTFT/prefill latency (seconds versus milliseconds), so the CPU path trades
latency for memory/portability rather than dominating. Fifth, the
ternary LoRA recipe transfers beyond Text-to-SQL (Tables 10–11, 200-example
test subsets, three seeds): BitNet reaches 77.8 ± 1.4% entity F1 on
CoNLL-2003 extraction and 57.8 ± 2.5% accuracy on Banking77 (zero-shot 26.1%
and 14.0%), while Qwen reaches 90.5 ± 0.9% and 91.2 ± 0.8% (zero-shot 25.3%
and 28.5%). Adaptation gains are large on both models (+43.8 to +65.2 pp),
with zero test JSON parse failures; the Qwen capability lead persists on both
tasks.

## Appendix A. Methods details (prompt, decoding, optimizer, benchmark setup)

**Prompt and schema serialization.** Spider examples use the template in
`src/prepare_spider.py`:
```
### Task: Generate SQL query for the given question.

### Database Schema:
{schema}

### Question:
{question}

### SQL:
```
The schema is extracted from each SQLite database (or `tables.json`) as
`CREATE TABLE ...` DDL with column types and `PRIMARY KEY` / `FOREIGN KEY`
constraints; if DDL extraction fails it is reconstructed from `tables.json` with
a trailing `-- Foreign Keys:` list. The response template is `\n### SQL:\n` and
completion-only loss masks all prompt tokens. Phase-3 task prompts use the
templates in `src/prepare_tasks.py` (CoNLL-2003 JSON entity list; Banking77
intent label enumeration).

**Decoding and evaluation.** HF spider/phase-3 generation is greedy
(`do_sample=False`, `num_beams=1`) with max new tokens 256 (Spider evaluation,
`src/config.py`) or 320/32 for Phase-3 extraction/classification
(`notebooks/phase3_runner.py`), and stopping criteria on `;`, `\n\n`, `###` for
SQL (Phase-3 extraction stops only when a balanced nested JSON object closes;
classification stops on newline). Prompt tokenization uses max length 2048 for Spider evaluation/training and
truncation at 1024 tokens for Phase-3; generation uses the evaluation prompt
unchanged. A3 escape-path calls used greedy `--temp 0 --seed 42` with
max new tokens 128, context 1024, flash-attention on, and `-t 2` threads
(`src/escape_paths.py`); benchmark llama.cpp calls use the same decoding flags
with 128 new tokens (no SQL stop strings), while benchmark HF calls use the SQL
stopping criteria (and 128 new tokens in the engine benchmark). Benchmark
prompts are the first 200 prompts from the Spider dev JSONL plus 3 warmup
prompts (`src/benchmark_engines.py`). CPU model/RAM were not recorded in the
Colab runtime; GPU was an NVIDIA L4 with 23,034 MiB; the benchmark's CPU/thread
details are a documented limitation (the host is ephemeral and CPU identity
varied across sessions). Byte-level CPU energy was not measurable, so CPU rows
report `n/a`.

**Optimization.** LoRA rank/modules as in §3.3 with α=2r, dropout 0.05,
`adamw_torch`, cosine schedule, 50 warmup steps, weight decay 0.01, max
gradient norm 1.0, learning rates 1e-4 (BitNet) / 2e-4 (Qwen; r4-attn anchor),
effective batch 8 (BitNet micro-batch 1 × grad-accum 8; Qwen micro-batch
2 × grad-accum 4), max sequence length 2048, 3 epochs for B1/B2 and 2 epochs
for Phase-3. Checkpoints every 100 optimizer steps (retain last 3) plus epoch
saves for B1/B2; resume uses the latest complete checkpoint. Phase-3 uses
final-epoch checkpoints and validation selection on a 100-example subset of
the 500-example task validation split. Full source is `src/train_bitnet.py`,
`src/train_qwen.py`, `src/config.py`, and `notebooks/phase3_runner.py`.

## Appendix B. Full generated tables

## Table 1 - LoRA rank sweep (all modules, lr 1e-4, seed 42)

| rank | curve best EX | Stage-A re-eval EX | re-eval EM | best epoch | n | run |
|---|---|---|---|---|---|---|
| r=4 † | 40.0% | 41.0% | 28.0% | 2 | 100 | bitnet_r4_all_lr1e4 |
| r=8 † | 48.0% | 44.0% | 30.0% | 2 | 100 | bitnet_r8_all_lr1e4 |
| r=16 | 50.0% | 55.0% | 34.0% | 3 | 100 | bitnet_r16_all_lr1e4 |
| r=32 | 52.0% | 49.0% | 33.0% | 3 | 100 | bitnet_r32_all_lr1e4 |

_Selection basis is the B1 per-epoch curve best EX (`selection_score`, locked n=100 sample); the Stage-A column is the standalone re-evaluation of the surviving checkpoint (harness variance is visible where the two disagree). Rows measured on a substitute checkpoint are daggered below._

_† measured on the newest surviving checkpoint, not the best epoch: `bitnet_r4_all_lr1e4` (checkpoint-2100), `bitnet_r8_all_lr1e4` (checkpoint-1300). The B1 per-epoch curve is the selection evidence for those ranks._

_val EX is the standalone B2 Stage-A re-evaluation (n=100). The selection decision uses `selection_score` — the B1 per-epoch curve best EX — so where the two harnesses disagree (r16 55.0 re-eval vs 50.0 curve; r32 49.0 vs 52.0) the curve is the selection basis and the winner here (r32) follows it._

## Table 2 - Target-module ablation at rank 4 (lr 1e-4, seed 42)

| target modules | rank | curve best EX | Stage-A re-eval EX | re-eval EM | best epoch | n | run |
|---|---|---|---|---|---|---|---|
| all † | r=4 | 40.0% | 41.0% | 28.0% | 2 | 100 | bitnet_r4_all_lr1e4 |
| attn | r=4 | 26.0% | 21.0% | 12.0% | 2 | 100 | bitnet_r4_attn_lr1e4 |
| mlp | r=4 | 34.0% | 33.0% | 23.0% | 3 | 100 | bitnet_r4_mlp_lr1e4 |

_† measured on the newest surviving checkpoint, not the best epoch: `bitnet_r4_all_lr1e4` (checkpoint-2100). The B1 per-epoch curve is the selection evidence for those runs._

_Anchor: r=4 by design, so modules vary one at a time. The selected configuration is Table 1's result, not this table's._

## Table 3 - Learning-rate sweep (r4-attn, seed 42)

| learning rate | curve best EX | Stage-A re-eval EX | re-eval EM | best epoch | n |
|---|---|---|---|---|---|
| 5e-5 | 18.0% | 14.0% | 6.0% | 2 | 100 |
| 1e-4 | 26.0% | 21.0% | 12.0% | 2 | 100 |
| 2e-4 | 37.0% | 32.0% | 18.0% | 2 | 100 |
| 5e-4 | 49.0% | 47.0% | 30.0% | 3 | 100 |

## Table 4 — Finalists on full Spider dev (n=1034)

| model | full-dev EX | full-dev EM | seeds |
|---|---|---|---|
| BitNet b1.58 (LoRA) | 35.1 ± 0.3 % | 22.6 ± 0.4 % | 3 |
| Qwen2.5-3B NF4 (LoRA) | 64.4 ± 1.3 % | 41.9 ± 0.8 % | 3 |

## Table 5 — Paired significance tests

| comparison | Δ EX | 95% CI | bootstrap p | randomization p |
|---|---|---|---|---|
| BitNet vs Qwen (seed 42 pair) | -27.95 pp | [-31.24 pp, -24.66 pp] | <1e-4 | <1e-4 |
| All seeds (hierarchical bootstrap, 3 pairs) | -29.30 pp | [-32.11 pp, -26.43 pp] | <1e-4 | per-seed all <1e-4 |
| A3 TQ2_0 vs HF finalist (300 subset, cross-runtime †) | +9.33 pp | [4.67 pp, 14.00 pp] | <1e-4 | <1e-4 |
| A3 LoRA vs TQ2_0 base (same runtime, 300 subset) | +19.67 pp | [14.00 pp, 25.33 pp] | <1e-4 | <1e-4 |

_A3 LoRA vs base is a same-runtime paired comparison on the identical 300 rows (qvac TQ2_0 CPU, patched ReLU² FFN), isolating the adapter effect from the engine; base zero-shot raw outputs are markdown-fenced (300/300) so scores use fence-aware extraction (A3 LoRA emits bare SQL, 0/300 fenced, unchanged; strict-parser base is 9.7%, sensitivity in artifact). † Cross-runtime descriptive comparison (qvac TQ2_0 CPU vs HF AutoBitLinear on the same 300 rows)._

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

## Table 7 - Adapter-kernel gap

| quantity | value |
|---|---|
| adapter | /content/runs/bitnet_r32_all_lr1e4/checkpoint_epoch3 |
| scaling (alpha/r) | 2.000 |
| gamma (ternary scale) | 2.17291 |
| rounding fraction (|ΔW| < γ/2) | 1.0000 |
| layers collapsing | 210/210 |
| margin min (max|ΔW| / (γ/2)) | 0.0095 |
| margin max (max|ΔW| / (γ/2)) | 0.1469 |
| mean ||ΔW|| | 19.233154 |
| layer (lowest margins) | gamma | max|ΔW| | margin |
|---|---|---|---|
| L14.k_proj | 3.0346 | 0.01447 | 0.0095 |
| L16.k_proj | 3.0555 | 0.01812 | 0.0119 |
| L2.k_proj | 1.4827 | 0.00961 | 0.0130 |
| L18.v_proj | 4.3377 | 0.02841 | 0.0131 |
| L14.v_proj | 4.2071 | 0.02877 | 0.0137 |

## Table 8 - Zero-shot baselines (full Spider dev)

| model (no adapters) | full-dev EX (strict) | full-dev EX (fence-aware) | full-dev EM (fence-aware) | n |
|---|---|---|---|---|
| BitNet b1.58-2B (base) | 20.6% | 23.9% | 4.1% | 1034 |
| Qwen2.5-3B 4-bit (base) | 51.7% | 51.7% | 10.2% | 1034 |

_BitNet base generations are markdown-fenced (214 strict/fence-aware SQL extractions differ; 1023/1034 rows contain fences): strict 20.60% EX -> fence-aware 23.89% EX (EM 3.87% -> 4.06%). On the 300-row subset: strict 56/300 -> fence-aware 72/300. Qwen base has 0 fences and is unchanged; all finalist outputs have 0 fences._

## Table 9 - Deployment escape paths (A1-A4, n=300 subset)

| path | format | EX (n=300) | Δ vs finalist | artifact bytes | e2e ms/ex | peak mem | TQ2_0 eligible | notes |
|---|---|---|---|---|---|---|---|---|
| A1_naive_ternary_merge | ternary | 0.0% | -35.7 pp | 4834.8 MB | 27145.3 ms | 5.00 GB | yes (merged) | not exact: 60858422/2084044800 entries changed (2.92%); empirical merged-model eval (corrected online WeightQuant scale) |
| A1b_ternary_grid_merge | ternary grid (analytic) | 24.0% †derived | — | base GGUF | n/a (derived) | n/a (derived) | yes (derived) | analytic endpoint, not a measured run: 0 symbol flips (0 changed entries; margin<1) means merged model equals base by construction; EX = fence-aware zero-shot base on same 300 rows (strict parser 18.7%) |
| A2_dequant_merge_bf16 | BF16 | 36.7% | 1.0 pp | 4842.9 MB | 3059.7 ms | 4.98 GB | no | adapter merged into BF16 weights |
| A3_runtime_lora_llamacpp | TQ2_0 + LoRA GGUF | 45.0% | n/r † | 86536992 B | 17186.5 ms | n/a (CPU) | yes | runtime adapter on optimized ternary base; cross-runtime vs HF finalist (different activation quantization/stopping); e2e includes per-process start/model load; see Table 6 |
| A3_base_only_llamacpp | TQ2_0 base (no adapter) | 25.3% | — | 1203.6 MB | 21146.9 ms | n/a (CPU) | yes (base only) | base-only control for A3 on identical qvac TQ2_0 CPU runtime/binary/GGUF, patched ReLU² FFN; same 300 rows without adapter; strict parser 9.7% because raw outputs are fenced; fence-aware EX shown; paired A3 LoRA vs base in Table 5 |
| A4_adapter_quant_int8 | HF fake-quant int8 adapter | 35.0% | -0.7 pp | 43.3 MB | 13504.3 ms | 5.17 GB | no (HF only) | HF fake-quantized adapter (not TQ2_0 runtime); relative error 0.0075; bytes = theoretical packed size |
| A4_adapter_quant_int4 | HF fake-quant int4 adapter | 35.0% | -0.7 pp | 21.6 MB | 13296.0 ms | 5.17 GB | no (HF only) | HF fake-quantized adapter (not TQ2_0 runtime); relative error 0.1369; bytes = theoretical packed size |

_Subset: 300 Spider dev examples, seed 42 (manifest sha256 894e1a4a8b77…). Finalist subset EX: 35.7%. A1 latent merge is not bit-exact for this finalist (empirical merged-model row); A1b merges into the dequantized ternary grid with 0 flips and equals the zero-shot base. A3 and A3-base were measured on the same qvac TQ2_0 CPU runtime (patched ReLU² FFN, same binary/GGUF/prompts) so the paired A3 LoRA vs base test in Table 5 isolates the adapter effect from the engine. Base-only and zero-shot rows use fence-aware extraction (qvac base raw 300/300 fenced: strict 9.7% vs 25.3% fence-aware; A3 LoRA and other fine-tuned rows emit bare SQL, 0 fences, unchanged). The Δ vs HF finalist remains cross-runtime (different activation quantization/stopping) and descriptive. A4 is HF fake-quantization, not a TQ2_0 runtime measurement._

## Table 10 — Multi-task transfer (CoNLL-2003-as-JSON and Banking77)

| task | metric | model | val-selected config | val (n=100) | test mean ± s.d. (3 seeds) | zero-shot | Δ vs zero-shot | test n | per-seed test |
|---|---|---|---|---|---|---|---|---|---|
| extraction | entity F1 | bitnet | r16/all | 83.6% | 77.8% ± 1.4 pp | 26.1% | +51.7 pp | 200 | 42: 79.0%, 123: 76.2%, 456: 78.2% |
| extraction | entity F1 | qwen_4bit | r16/all | 97.1% | 90.5% ± 0.9 pp | 25.3% | +65.2 pp | 200 | 42: 89.7%, 123: 91.5%, 456: 90.4% |
| classification | accuracy | bitnet | r16/all | 64.0% | 57.8% ± 2.5 pp | 14.0% | +43.8 pp | 200 | 42: 60.5%, 123: 55.5%, 456: 57.5% |
| classification | accuracy | qwen_4bit | r16/attn | 88.0% | 91.2% ± 0.8 pp | 28.5% | +62.7 pp | 200 | 42: 92.0%, 123: 90.5%, 456: 91.0% |

_Val-selected config = best seed-42 model on the 100-example validation split (`phase3_val_metrics.json`); test = same config retrained at seeds 42/123/456 on the 200-example task test subset (`phase3_metrics.json`). Zero-shot = base model with no adapters on the same 200-example test subset (`phase3_zero_shot.json`). Extraction reports micro entity F1; classification reports exact label accuracy after normalization._

## Table 11 — Extraction failure modes (winner configs, seed 42/123/456)

| model | seeds | examples | exact | JSON parse failure | type error | span-boundary error | other error | parse failure rate |
|---|---|---|---|---|---|---|---|---|
| bitnet | 3 | 600 | 406 | 0 | 53 | 111 | 30 | 0.0% |
| qwen_4bit | 3 | 600 | 520 | 0 | 38 | 36 | 6 | 0.0% |

_Failure categories are assigned per example in priority order: JSON parse failure (no parseable entity list) > same surface text with wrong entity type > overlapping span boundary (substring or shared leading/trailing token) > other error. A perfect prediction is counted as exact. Counts aggregate the val-selected winner configs across all available seeds._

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

Provenance: sweep tables are selection evidence on the locked 100-example validation sample (single seed, n=100); finalist tables are full Spider dev (n=1034) with 3 seeds {42,123,456}; significance is a paired bootstrap over examples with approximate randomization as a robustness check. Escape-path Table 9 uses a seed-42 300-example Spider dev subset. Hardware: 1x NVIDIA L4 (llama.cpp TQ2_0 is CPU-only; no NVML energy on that path). Difficulty strata in any accompanying table are heuristic (this Spider release ships no gold labels).

## Appendix C. Figures

![Figure 1. B1 selection curves on the locked 100-example sample.](figures/fig1_b1_rank_curves.svg)

*Figure 1. B1 selection curves on the locked 100-example sample.*

![Figure 2. Finalist seed curves on the locked validation sample.](figures/fig2_finalist_curves.svg)

*Figure 2. Finalist seed curves on the locked validation sample.*

![Figure 3. Per-layer adapter rounding margins (adapter-kernel gap).](figures/fig3_adapter_gap.svg)

*Figure 3. Per-layer adapter rounding margins (adapter-kernel gap).*

## References

1. T. Yu et al., "Spider: A Large-Scale Human-Labeled Dataset for Complex and
   Cross-Domain Semantic Parsing and Text-to-SQL Task," EMNLP 2018.
2. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models,"
   ICLR 2022.
3. T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs,"
   NeurIPS 2023.
4. S. Ma et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58
   Bits," arXiv:2402.17764, 2024.
5. B. Wang et al., "RAT-SQL: Relation-Aware Schema Encoding and Linking for
   Text-to-SQL Parsers," ACL 2020.
6. J. Guo et al., "Towards Complex Text-to-SQL in Cross-Domain Database with
   Intermediate Representation," ACL 2019.
7. V. Kelkar et al., "PICARD: Parsing Incrementally for Constrained
   Auto-Regressive Decoding from Language Models," EMNLP 2020.
8. E. Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative
   Pre-trained Transformers," ICLR 2023.
9. J. Lin et al., "AWQ: Activation-aware Weight Quantization for LLM
   Compression and Acceleration," MLSys 2024.
10. T. Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for
    Transformers at Scale," NeurIPS 2022.
11. S. Mangrulkar et al., "PEFT: State-of-the-art Parameter-Efficient
    Fine-Tuning methods," Hugging Face library (software).
12. H. Wang et al., "BitNet: Scaling 1-bit Transformers for Large Language
    Models," arXiv:2310.11453, 2023.
13. Microsoft, "BitNet b1.58-2B-4T-bf16 model card," Hugging Face
    (microsoft/bitnet-b1.58-2B-4T-bf16), 2025.
14. "BitLoRA: Quantization-Compatible Adapter Tuning for 1.58-bit LLM in
    Federated On-Device AI-Agent," Expert Systems with Applications (2026),
    article S0957417426003106.
15. A.-D. Manolache, Y. Li, and J. van Gemert, "Low-Rank Ternary Adaptation
    for Fine-Tuning Transformers," ECCV 2026; arXiv:2608.24469.
16. X. Wu et al., "BitNet Distillation (BitDistill)," arXiv:2510.13998, 2025.
17. S. SN et al., "LoRA Fine-Tuning BitNet b1.58 LLMs on Heterogeneous Edge
    GPUs via QVAC Fabric," Hugging Face Blog / qvac-fabric-llm.cpp
    (tetherto/qvac-fabric-llm.cpp), 2026; evaluated revision
    6b83d2277393ac288dedeaabbef0d143a05cffbf.
18. E. F. Tjong Kim Sang and F. De Meulder, "Introduction to the CoNLL-2003
    Shared Task: Language-Independent Named Entity Recognition," CoNLL 2003,
    pp. 142–147.
19. I. Casanueva, T. Temčinas, D. Gerz, M. Henderson, and I. Vulić, "Efficient
    Intent Detection with Dual Sentence Encoders," NLP4ConvAI Workshop at ACL
    2020, pp. 38–45 (BANKING77).
20. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115, 2025.
21. G. Gerganov et al., "llama.cpp: LLM inference in C/C++," software,
    https://github.com/ggerganov/llama.cpp.
22. This study's v1 manuscript, "LoRA Fine-Tuning of Native 1.58-bit BitNet for
    Text-to-SQL: An Ablation Study," accepted at ICINCDS 2026 (not yet
    published); archived in `docs/paper-icincds2026.md`.
