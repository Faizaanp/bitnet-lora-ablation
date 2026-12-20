# BitNet b1.58 LoRA for Text-to-SQL: A Deployment-Aware Study of Ternary Adaptation

> **Status: PARTIAL DRAFT.** Methods and protocol are complete and match the code
> in `src/`. Section 4 now reports the blocks whose artifacts exist (all nine B1
> selection runs complete; the adapter-gap analysis) and marks everything else
> PENDING with no placeholder numbers. The full-dev (n = 1034)
> numbers, significance tests, engine matrix and multi-task results do not exist
> yet, so nothing here may be quoted as the study's headline result.
>
> Prior work: `docs/paper-icincds2026.md` (accepted, ICINCDS 2026). This v2
> addresses the five ISCMI 2026 review concerns and adds four new contributions.
> Design: `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`.
> Engineering log: `docs/findings-v2.md` (E1–E92).

---

## Abstract (PENDING numbers)

We study Low-Rank Adaptation of a natively ternary (1.58-bit) language model,
BitNet b1.58-2B-4T, for cross-domain Text-to-SQL on Spider, and compare it with
a matched 4-bit Qwen2.5-3B baseline under identical data, decoding and
statistics. Beyond a hyperparameter ablation (rank × target modules × learning
rate), we contribute: (i) a quantification of the **adapter–kernel gap** — the
degree to which continuous LoRA deltas are destroyed by ternary re-quantization,
plus the accuracy/speed/memory cost of each escape path; (ii) a **same-hardware engine
matrix** (PyTorch eager, `torch.compile`, `llama.cpp` TQ2_0) with GPU energy
measured by NVML (the CPU-only llama.cpp path reports wall-clock throughput,
not NVML energy); and (iii) a **multi-task transfer** test of the ternary LoRA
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
  baseline. It uses the spec's canonical Qwen recipe (r = 4, attention-only,
  lr = 2e-4, α = 8) rather than copying the selected BitNet configuration,
  because the comparison is "best BitNet vs the standard Qwen LoRA recipe";
  data, splits, decoding and evaluation are identical.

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
same SQLite database and result sets compared, with a 5-second wall-clock
guard; timeouts are a separate category, never silently scored as incorrect.
Exact Match (EM) is secondary and compares normalized SQL with **case-sensitive
string literals**. Component scores exclude clauses absent from both queries
(vacuously-true clauses previously inflated clause accuracy to ~99%).

### 3.5 Finalists and statistics

Three seeds {42, 123, 456} for the selected ternary configuration and for the
Qwen baseline; all finalists evaluated on the full 1,034-example dev split;
zero-shot baselines reported for both models. Uncertainty: seed mean ± s.d.;
significance: paired bootstrap over examples (10k resamples) with approximate
randomization as a robustness check; paired vectors are asserted row-aligned
before testing, keyed on the evaluator's per-example index (unique by
construction) rather than on question text, which can repeat.

Each evaluated row records the checkpoint it loaded, and a row whose
best-epoch adapter is unavailable is reported with that provenance instead of
being labelled with an epoch it does not represent (see Limitation 6).
Execution of Stage D is complete; Stage E (full-dev) is running and Stage F
follows.

### 3.6 Engine matrix and energy (PENDING execution)

Paths: PyTorch eager, `torch.compile`, `llama.cpp` with TQ2_0 (1024-token
context, flash-attention on — dev-eval-lossless since P99 dev prompt length is
890 tokens). Metrics: decode/prefill tokens/s, time-to-first-token, end-to-end
latency, peak memory, and GPU energy from NVML sampled at fixed intervals
(tokens/joule). CPU energy is not measurable on the host and is reported as
unavailable rather than estimated.

### 3.7 Adapter–kernel gap protocol (executed for the r4 adapter)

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
Spider dev subset (`escape_paths.json`, manifest + SHA-256); A1 is exact by
construction (the re-quantized merged weights equal the unadapted base
ternary weights, so its accuracy equals the zero-shot base on those rows).

## 4. Results

> **Status: partial.** This section is written from committed artifacts, not from
> memory or intention. Every number below names the file it came from. Rows
> marked *in flight* or *PENDING* have no artifact yet and no number is offered
> for them; the study is not complete until they do.

### 4.1 What the evidence currently covers

| Block | Artifact | n | Seeds | Status |
|---|---|---|---|---|
| B1 rank sweep | `results/v2/b1_running_curves.json` | 100 (selection sample) | 42 | complete (4 ranks) |
| B1 module ablation | `results/v2/b1_running_curves.json` | 100 | 42 | complete (all, attn, mlp) |
| B1 LR sweep | `results/v2/b1_running_curves.json` | 100 | 42 | complete (four LRs) |
| Adapter–kernel gap | `results/v2/adapter_gap.json` | 210 layers | 42 | complete for the r4 adapter |
| Escape paths A1–A4 | `results/v2/escape_paths.json` | 300 (seed-42 subset) | 42 | PENDING (Phase-2 tooling ready, E91) |
| Finalists, full dev | — | 1034 | {42,123,456} | PENDING (needs B2) |
| Engine matrix, energy | — | 200 prompts | 42 | PENDING (needs Phase-2) |
| Multi-task transfer | — | task test splits | 42 | PENDING (needs Phase-3) |
| Paired statistics | — | 1034 | — | PENDING (needs B3) |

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
| 32 | 41.0 | — | **52.0** | **52.0 (3)** | 3.02* | 165.1 MB |

All eleven evaluations that ran scored 100 examples with zero EX timeouts and
zero missing databases. Best-epoch EX is monotone in rank — 40.0 < 48.0 < 50.0 <
52.0 — and so is the epoch-1 ordering (32.0 < 36.0 < 38.0 < 41.0). v1 reported
the opposite (r4 29.0% > r8 23.0%) and concluded that larger adapters overfit the
ternary manifold; at this scale every larger rank beats r4 at every scored epoch, so
that conclusion does not survive. Three cautions keep it preliminary: the whole
sweep is one seed at n = 100; the adjacent-rank gaps are 2 points, which is a
single example and a half on a 100-example sample; and r16's and r32's
advantages appear only at the final epoch while r4 and r8 peak at epoch 2, so
the gain looks late rather than broad.

Two provenance notes belong with the table. r16 was resumed from
`checkpoint-300` after a runtime stop, so its 4.62 h excludes the discarded
half-hour and its epoch-1 score came from a partially trained schedule. r32's
epoch-2 evaluation was killed mid-run when the runtime was stopped, and the
epoch adapter had not yet been written, so the cell is a genuine loss (—) rather
than an omission; its wall-clock (*) is estimated as 1.78 h measured after the
resume plus ~1.24 h before it, and is marked as estimated in the artifact.

The numbers in this table are B1's own per-epoch evaluations, i.e. each value
was produced by the model as it existed at that step. The later selection pass
re-evaluates each run from whatever adapter survived, which is not always the
best epoch: for r4 and r8 the epoch-level saves were lost with a reclaimed
runtime (Limitation 6), so their re-evaluated rows carry a † and name the
checkpoint used. Where the two disagree, this table is the measurement of the
model that was actually selected at the time, and the re-evaluation is reported
as a lower bound on a surviving substitute.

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

**Learning-rate sweep (complete at the r4-attn anchor).** Best-epoch EX rises monotonically with the learning rate: 5e-5 18.0 < 1e-4 26.0 < 2e-4 37.0 < 5e-4 49.0 (epoch curves 17/18/16, 23/26/24, 30/37/35, 31/46/49). Two readings follow. The default 1e-4 is badly under-tuned for attention-only adaptation — it is 23 points below 5e-4 at best epoch — so the low learning rate the v1 study called optimal is an artefact of evaluating too few epochs at a small rate. And 5e-4 is the only arm still improving at the last epoch (31 → 46 → 49) while the three lower rates all peak at epoch 2, so the optimum may lie at or above the top of the grid. Caveats: one seed and n = 100; the four LR arms span 18 to 49 points; and the best configuration in B1 overall is still r32/all at 52.0, just above the 5e-4 attention-only arm at 49.0, so the two axes interact.

### 4.3 Adapter–kernel gap (complete for the r4 adapter)

Ternary rounding at the model's own absmean scale destroys the adapter rather
than degrading it. For the r4 adapter (`checkpoint-2100`) against the BF16 base
weights, over all 210 adapted projection matrices, with per-tensor
γ (element-weighted mean |W| over exactly the modules the adapter modifies;
global γ = 2.1729, adapter scaling α/r = 2.0):

| Quantity | Value |
|---|---|
| Layers measured | 210 |
| Round-to-zero fraction (|ΔW| < γ/2) | 1.0000 |
| Layers where every entry rounds to zero | **210 / 210** |
| Margin max|ΔW| / (γ/2), min … max | **0.0065 … 0.0630** |
| Mean ‖ΔW‖ | 10.2606 |

The largest delta entry in any layer is 0.7-6% of the rounding boundary. A naive
merge `round((W + ΔW)/γ)` therefore returns the *unadapted* ternary weight
everywhere, which is why the A1 path is expected to collapse to base-model
accuracy and why runtime LoRA (A3) is the only faithful deployment of the
adapter. The round-to-zero fraction alone is uninformative here — it is 1.0 for
any realistic adapter — so the margin is reported as the measurement.

This is one adapter, one seed (r4/all). Phase-2 repeats the analytic gap for
the B2 finalist (r32/all) and adds the A1-A4 escape-path matrix on a
seed-locked 300-example dev subset, which is where the gap becomes a cost
rather than a collapse. A1 is exact collapse (merged == base); A2 restores
adaptation only by leaving the ternary format (BF16); A3 is reported only if
adapter->GGUF conversion is verified; A4 quantifies how far the adapter can
be compressed before accuracy degrades. PENDING until the Phase-2 artifacts
exist.

### 4.4 Zero-shot full-dev baselines (complete)

Without any adapter, on the full 1034-example Spider dev set, under the same harness as the
finalists (zero timeouts, zero missing databases):

| base model (no adapters) | full-dev EX | full-dev EM | n |
|---|---|---|---|
| BitNet b1.58-2B-4T (BF16 base) | **20.6%** | 3.87% | 1034 |
| Qwen2.5-3B 4-bit (NF4 base) | **51.7%** | 10.15% | 1034 |

The un-adapted ternary base trails the 4-bit Qwen base by 31 points of execution accuracy:
whatever the fine-tuned finalists achieve, closing that gap is the adaptation's job, and
the zero-shot numbers are the floor against which Tables 4-5 are read.

### 4.5 Not yet reported

Full-dev accuracy, seed variance, paired significance, the engine matrix
(including the llama.cpp TQ2_0 path), energy per prompt, the A1-A4 escape-path
matrix, and multi-task blueprint transfer all remain **PENDING**; their tables
in `docs/tables/` say so explicitly rather than carrying placeholder numbers.
Selection-sample curves show Qwen LoRA ahead of BitNet LoRA (Qwen 69-82 vs
BitNet 48-57 across finalist epochs); full-dev three-seed means and paired
tests decide whether that gap holds and are not pre-empted here. The
deployment framing is deliberately outcome-neutral: Qwen's accuracy advantage
(if confirmed) and BitNet's memory/engine trade-offs are both results of the
audit, and the adapter-kernel gap (Section 4.3) is independent of which model
wins on EX. On this runtime the llama.cpp TQ2_0 benchmark currently times the
**base** GGUF without an adapter (timing only); A3 runtime LoRA is reported
only if adapter->GGUF conversion is verified (the converter compatibility
patch is documented in findings E92), otherwise A3 is marked
unavailable and the deployment limitation is stated in Section 5.

Regenerate: `python tools/make_paper_tables.py` (tables 1-7 from artifacts),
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
   only. The current llama.cpp benchmark artifact also times the **base** GGUF
   without an adapter (timing only); a fine-tuned TQ2_0 row exists only if A3
   adapter->GGUF runtime LoRA is verified, otherwise the limitation is stated
   explicitly rather than attributing base timing to the fine-tuned model.
9. **The adapter-kernel gap protocol measures escape paths on a 300-example
   subset**, not all possible deployment strategies; in particular it does not
   evaluate a ternary-native adapter merged into the ternary base, which is a
   different research direction (ternary-aware adapters such as BitLoRA-style
   constrained deltas are future work). A1 collapse is exact (merged weights
   equal the base ternary weights); A2/A4 are evaluated on the same seed-locked
   rows and A3 is feasibility-gated as noted above.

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
and restoring them before `--resume`. Test suite: 343 tests covering masking
correctness, statistics, evaluation semantics, callback behaviour, engine/energy
parsers and the ablation→finalist handoff policy.
