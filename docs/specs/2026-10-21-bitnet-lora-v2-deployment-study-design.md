# Design Spec: BitNet LoRA v2 — Deployment-Aware Extension Study

**Date:** 2026-10-21
**Status:** Approved by project owner (brainstorming phase complete)
**Prior work:** `docs/paper-icincds2026.md` (accepted at ICINCDS 2026; rejected at ISCMI 2026 with review feedback)
**Hardware budget:** Colab L4 (1× L4, 24 GB VRAM, 53 GB system RAM, ~1.54 CU/hr, **250–300 CU budget ≈ 160–195 GPU-hrs total**)

---

## 1. Background & Motivation

The v1 paper established a LoRA hyperparameter blueprint for
`microsoft/bitnet-b1.58-2B-4T-bf16` on Spider Text-to-SQL (best config:
rank-4, attention-only, lr=1e-4 → 33.0% EX) and reported that BitNet
underperformed a matched Qwen2.5-3B 4-bit baseline on every measured dimension
on Kaggle T4s. The ISCMI 2026 review identified five methodological weaknesses
that this v2 study must fix, and the field has since moved (official bitnet.cpp
GPU/CPU kernels, llama.cpp TQ1_0/TQ2_0 formats, BitLoRA/ternary-adaptation
related work, QVAC Fabric LoRA fine-tuning) — requiring both corrected
methodology and **new contributions to justify a new paper**.

### 1.1 Reviewer concerns → remediation map

| # | ISCMI concern | v2 remediation |
|---|---|---|
| 1 | Mismatched eval subsets (BitNet: 100-sample val; Qwen: 100-sample dev) | All finalist models evaluated on the **full Spider dev split (1,034 examples)**, identical for every model |
| 2 | Inefficient setup (eager mode, T4 no BF16, `TORCHDYNAMO_DISABLE=1`) | Retrain/re-benchmark on **Colab L4** (Ada, native BF16, `torch.compile` enabled) |
| 3 | Official optimized kernels not used | **bitnet.cpp (I2_S CPU)** and **llama.cpp (TQ1_0/TQ2_0)** benchmarks added (Contribution C) |
| 4 | No training curves / checkpoint selection | Every run archives per-step loss history, per-epoch checkpoints, full run config; explicit checkpoint-selection protocol |
| 5 | Single seed, no variance analysis | **3 seeds (42/123/456)** for all finalists; mean±std; paired bootstrap + approximate randomization significance tests |

### 1.2 Why a new paper is justified

1. **Novel finding (Contribution A):** fine-tuned ternary models cannot
   trivially use optimized ternary kernels — naive LoRA merge into ternary
   weights quantizes deltas to ~zero (‖ΔW‖ ≈ 10⁻⁵ vs. weight scale ≈ 1.2),
   silently discarding the adaptation. No prior work quantifies this
   "adapter–kernel gap" or measures escape paths on a structured task.
2. **Corrected efficiency story (Contribution C+E):** engine × model matrix
   on modern hardware with power/energy measurements — v1's "BitNet is slower"
   claim was measured only in T4 eager mode.
3. **Generalization test (Contribution B):** is "rank-4, attention-only,
   lr=1e-4" a ternary-model property or a Text-to-SQL accident?
4. All v1 numbers re-established under variance-aware, same-split,
   optimized-kernel methodology — every claim re-verified or corrected.

---

## 2. Goals & Non-Goals

**Goals**
- G1: Reproduce the v1 ablation on L4 with rigorous methodology (B1–B3).
- G2: Quantify the adapter–kernel deployment gap and escape paths (A).
- G3: Produce a fair engine × model efficiency matrix with energy (C+E).
- G4: Test blueprint transfer to 2 additional tasks (B).
- G5: Maintain a results corpus sufficient for both a journal extension and
  a focused workshop paper (venue decided after Phase 2).

**Non-Goals (explicitly out of scope)**
- No new PEFT method invention (we study standard LoRA; ternary-native
  adapters are cited related work, not our contribution).
- No >7B models, no pretraining/continued-pretraining.
- BIRD and Falcon-E are stretch goals only (month-2 budget, never blocking).
- No cluster hardware; everything must run on Colab L4 + (optionally) local
  Windows CPU for bitnet.cpp cross-checks.

---

## 3. Research Questions (v2)

- **RQ1–RQ3 (v1, re-established):** rank / module / LR effects on ternary
  LoRA, now with same-split evaluation and variance analysis.
- **RQ4 (v1, corrected):** BitNet vs. Qwen2.5-3B 4-bit on full Spider dev
  with 3 seeds and significance tests.
- **RQ5 (new, Contribution A):** Can a LoRA-fine-tuned ternary model be served
  by optimized ternary kernels? What is the accuracy/speed/memory cost of
  each deployment path (naive merge, dequant-merge-recast, runtime LoRA,
  adapter quantization)?
- **RQ6 (new, Contribution C+E):** How do inference engines (HF eager,
  torch.compile, bitnet.cpp, llama.cpp TQ formats) rank on tok/s, VRAM, and
  energy for the same fine-tuned checkpoint, on the same hardware?
- **RQ7 (new, Contribution B):** Does the v1 hyperparameter blueprint
  transfer to structured extraction and classification tasks?

---

## 4. Repo Reorganization (completed 2026-10-21)

```
src/                  ← ablation/ (active pipeline, extended in v2)
notebooks/            ← new Colab L4 drivers
results/v1-t4/        ← canonical v1 results ("all runs results")
results/v1-t4/legacy/ ← superseded/duplicate historical artifacts
archive/legacy-code/  ← finetune_*.py, data_preparation.py, training_config.py,
                        evaluate_accuracy.py, benchmark_*.py, analysis.py
archive/kaggle-era-docs/ ← walkthroughs, conv.text
archive/old-plans/    ← implementation_plan.md, nl2sql_efficiency_paper_plan.md, plan.md
archive/zips/         ← v1 snapshot zips (kept as recovery source)
docs/paper-icincds2026.md  ← renamed paper.md
docs/drafts/          ← paper-draft.md, paper-draft2.md
docs/specs/           ← this spec
```

### 4.1 Data-integrity incident (recorded for transparency)

During reorganization, a deletion command targeting the old junk `results/`
directory also destroyed the newly consolidated `results/v1-t4/` tree (name
collision). **All 24 canonical result files were restored from
`archive/zips/` and verified byte-identical against pre-deletion MD5
records (0 mismatches).** Unrecoverable losses, all superseded legacy
material of no scientific use (none feed any published number):

- `outputs/results/eval/*` — bug-era 0.0% EX evals (300-example, pre-fix;
  the bug itself remains documented in `docs/problems.md`)
- one unverified `lr5e5` eval variant from `outputs/.../eval_fixed_phase3`
  (two other lr5e5 variants survive: canonical + `legacy/lr5e5-variant-from-snapshot-zip/`)
- `outputs/` root download-duplicates (`eval_results_val (1).json` etc.),
  `inspect_eval.py`, `rank-{4,8,16,32}-results.zip`, `results.zip`
- four 286-byte auto-generated HF session logs (`__huggingface_repos__.json`)

Lesson applied: the remaining reorganization steps were executed with
copy-then-verify-then-delete-source semantics, and `archive/zips/` is now
tracked in git as the permanent recovery source for v1 data.

---

## 5. Experimental Backbone (v2)

### 5.0 Environment

- **Target hardware:** Google Colab Pro/Pro+ — 1× NVIDIA L4 (24 GB VRAM, 53 GB system RAM, Ada Lovelace CC 8.9, BF16 native, `torch.compile` supported).
- **Budget:** ~250–300 CU total (~1.54 CU/hr → **160–195 GPU-hours**).
- **Runtime strategy:** All training/eval on Colab L4; checkpoints + logs synced to Google Drive (`/content/drive/MyDrive/bitnet_v2/`); CU spend logged per session in `results/cu-log.md`.
- **Software:** Current `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`; Python 3.11+; CUDA 12.x.
- **Resumability:** Every run saves per-epoch checkpoints + `loss_history.json` + `eval_history.json`; `--resume` flag restores from latest Trainer checkpoint; Drive persistence survives Colab disconnects.
- **Memory management:** L4 VRAM 24 GB → micro-batch 1 for BitNet BF16, micro-batch 2 for Qwen 4-bit; gradient accumulation to hit effective batch 16; gradient checkpointing enabled; context length 2048 (truncation at 1.3% on train).

### 5.1 Phase B1 — Selection sweeps (seed 42, single seed)

Selection metric: EX on the **fixed 100-example stratified val sample**
(defined identically for BitNet and Qwen; seed-locked indices archived).

| Sweep | Configs | New runs |
|---|---|---|
| Rank | r ∈ {4,8,16,32} @ all-modules, lr 1e-4 | 4 |
| Modules | r4 @ attn-only, mlp-only (all-modules from rank sweep) | 2 |
| LR | r4-attn @ {5e-5, 2e-4, 5e-4} (1e-4 from module sweep) | 3 |

Every run archives: `loss_history.json` (per-step), `eval_history.json`
(per-epoch val EX), per-epoch adapter checkpoints, `run_config.json`,
final `metrics.json` (schema per v1 `METRICS_FIELDS`).

### 5.2 Phase B2 — Finalists & baselines (3 seeds: 42, 123, 456)

- Best BitNet config × 3 seeds (2 new runs; seed-42 from B1).
- Qwen2.5-3B 4-bit matched (r4, alpha 8, attn-only, lr 2e-4) × 3 seeds.
- Zero-shot baselines on the same split: base BitNet, base Qwen 4-bit.
- **All finalist evaluations on full Spider dev (1,034 examples)**:
  EX, EM, difficulty tiers, component scores, per-example predictions
  archived (enables paired significance tests).
- Checkpoint-selection protocol (identical for both models): select the
  epoch checkpoint with highest EX on the fixed 100-example val sample;
  selection results reported alongside final numbers.

### 5.3 Phase B3 — Statistics

- Mean ± std (3 seeds) for EX/EM/tiers/components.
- Significance: paired bootstrap (10k resamples) on per-example correctness
  for BitNet-best vs Qwen (same 1,034 examples); approximate randomization
  test as robustness check; ablation contrasts (attn vs all vs mlp;
  r4 vs r32) tested the same way.
- All per-example outputs + test results archived under `results/v2/`.

**Estimated compute:** ~14 training runs (40–55 GPU-h) + ~10 full-dev
evaluations (25–35 GPU-h). Fits comfortably in month 1.

---

## 6. Contribution C — Engine Re-Audit Matrix

Same fine-tuned checkpoints (BitNet best, Qwen matched), same 200-prompt
benchmark protocol (3 warmup, fixed prompts, greedy decoding), L4 + Colab CPU:

| # | Path | Hardware | Purpose |
|---|---|---|---|
| C1 | HF eager | L4 | continuity with v1 (T4→L4 eager delta) |
| C2 | HF torch.compile | L4 | measures the compile gain impossible on T4 |
| C3 | bitnet.cpp I2_S | Colab CPU | official kernels (reviewer-requested) |
| C4 | llama.cpp TQ1_0 | Colab CPU | community ternary path (~1.69 bpw) |
| C5 | llama.cpp TQ2_0 | Colab CPU | community ternary path (~2.06 bpw) |
| C6 | Qwen: bitsandbytes NF4 | L4 | v1 baseline path re-run |
| C7 | Qwen: llama.cpp Q4_K_M GGUF | L4 | production-representative 4-bit path |

Metrics per path: decode tok/s, prefill tok/s, TTFT, e2e latency, peak
VRAM/RAM, model bytes on disk. Qwen path C7 uses the adapter merged into
BF16 weights, then quantized to Q4_K_M GGUF (the standard production path
— noted honestly as different deployment semantics from runtime-LoRA).

**Context constraint (measured during Phase 0):** the 2.4B ternary model at
TQ2_0 plus KV-cache OOMs Colab's 53 GB system RAM at the default 2048
context with flash-attention disabled (45+ GB observed). CPU ternary paths
are therefore benchmarked at **1024 tokens with `--flash-attn on`**, which
(a) fits comfortably in RAM (~5 GB peak) and (b) is *lossless for the eval
set* — Spider dev P99 prompt length is 890 tokens, so zero dev examples are
truncated at 1024 and C4/C5 accuracy numbers remain directly comparable to
the HF 2048-context path. This is reported as a deployment finding:
structured-generation tasks tolerate context budgets an order of magnitude
smaller than free-form chat, which is precisely the deployment regime where
ternary engines are attractive. Train-split prompts (P99 = 2158) exceed
1024, so the constraint is stated as *dev-eval-lossless*, not *data-lossless*.

## 7. Contribution E — Energy

- GPU paths (C1, C2, C6, C7): NVML power sampling at 10 Hz during benchmark
  runs → energy per prompt (J) and tokens/joule.
- CPU paths (C3–C5): Colab VMs expose no reliable CPU power counters; we
  report tok/s and state explicitly that CPU energy is not directly measured
  (no fabricated estimates). If RAPL is exposed in the pilot, measure it;
  otherwise document.
- Output: accuracy–latency–memory–energy Pareto table for all paths.

(Combined C+E estimate: ~20–30 GPU-h.)

---

## 8. Contribution A — The Adapter–Kernel Gap (headline)

**Claim to test:** a LoRA-fine-tuned BitNet cannot be served by optimized
ternary kernels without either losing the adaptation or abandoning the
ternary format.

### 8.1 Merge-collapse demonstration

1. **Analytic:** for the trained best adapter, report the distribution of
   |ΔW| entries and the ternary quantization scale γ per layer; compute the
   fraction of deltas that round to zero under
   `Round(Clip(W+ΔW / γ))` (expected ≈ 100%).
empirically: naive-merge the adapter into the BitLinear weights,
   re-quantize ternary, evaluate EX on a fixed, seed-locked 300-example
   Spider dev subset (full 1,034 reserved for the best escape path only,
   if budget allows). Expect EX ≈ zero-shot base (≈5–10%),
   demonstrating silent fine-tuning loss.

### 8.2 Escape-path measurement

Each path: EX (dev subset), decode tok/s, peak memory, disk bytes —
using the best fine-tuned adapter throughout:

| Path | Mechanism | What survives |
|---|---|---|
| A1 naive ternary merge | merge + requantize to ternary | (expected: nothing — the trap) |
| A2 dequant-merge-recast | ternary→BF16, merge adapter, run as BF16 model | adaptation survives; ternary eligibility lost; speed/memory cost measured |
| A3 runtime LoRA | base in TQ2_0 (llama.cpp/QVAC `--lora`) with adapter converted to GGUF | adaptation survives on optimized base; per-call adapter overhead measured |
| A4 adapter quantization | adapter A/B matrices quantized to int8 / int4 / ternary, then A1 or A3 | how much adaptation signal survives per precision tier |

### 8.3 Output

A **deployment decision table** for fine-tuned ternary LLMs (accuracy ×
speed × memory × format eligibility), plus the analytic rounding-fraction
result. No equivalent quantification exists in current literature.

**Estimated compute:** ~8–12 evaluation runs; ~10–15 GPU-h (mostly inference).

---

## 9. Contribution B — Multi-Task Blueprint Transfer (expanded)

**Question (RQ7):** is "rank-4, attention-only, lr=1e-4" a *ternary-model
property* (replicates across tasks) or a *Text-to-SQL accident* (does not
transfer)? Either answer is a publishable finding; the comparison is always
BitNet-best-recipe vs. Qwen-4-bit-matched under identical discipline.

### 9.1 Task selection criteria

1. **Structured-output regime relevant:** one generation task with multi-field
   structured output (extraction), one single-label task (classification) —
   spanning the two regimes the reviewer named.
2. **Small enough** for ≤30 min/run on L4 at ≤5k training examples
   (short outputs → cheap training and evaluation).
3. **Standard benchmark** with an unambiguous, scripted metric (no manual
   judgment, no LLM-judge variance).
4. **Comparable contamination exposure** for both models (public pre-2024
   datasets — same caveat as Spider; we compare *adaptation deltas*
   (zero-shot → fine-tuned per model), not absolute SOTA).

### 9.2 Selected tasks (primary, with fallbacks)

| Slot | Primary | Format | Metric | Approx. size |
|---|---|---|---|---|
| Extraction | **CoNLL2003 NER as JSON generation** | sentence → `{"entities": [{"type": T, "text": S}]}` (types: PER/ORG/LOC/MISC given in prompt) | entity-level F1 (exact span + type; seqeval-equivalent) | ≈14k train (subsample 5k, seed-locked), ≈3.25k test (subsample 1k, seed-locked) |
| Classification | **Banking77 intent classification** | query → exact label string (all 77 labels listed in prompt) | accuracy (exact string match after normalization) | ≈10k train (subsample 5k, seed-locked), ≈3.08k test (full) |
| Fallback extraction | MIT Restaurant slot filling | utterance → slot:value JSON | slot F1 | ≈9k sentences total |
| Fallback classification | TREC-50 / AG News | question → label | accuracy | ≈5.5k / 120k train |

Rationale: CoNLL03-as-JSON is the closest analog to Text-to-SQL (multi-span
structured generation with a strict, scripted eval); Banking77 is
fine-grained (77 classes), so it discriminates model precision — saturated
4-class tasks (AG News) would not. Exact dataset counts are printed and
verified by the Phase-3 data-audit script at load time; mismatches with this
table are logged and the table corrected.

### 9.3 Prompt format (mirrors Spider discipline)

Same `### Task / ### Schema / ### Input / ### Output:` skeleton as Spider:
- Extraction schema section lists entity types + the JSON output contract;
- Classification schema section lists the 77 labels; output must be the
  exact label string.
Completion-only loss masking (`### Output:` template) identical to Spider
training. Generation stopped at first `}` / newline / `###` (extraction) or
first newline (classification); strict-parse with **no retries, no
resampling** — malformed output scores 0 (failure analysis reported).

### 9.4 Experimental grid (per task × per model)

| Step | Configs | Runs |
|---|---|---|
| Mini-sweep (seed 42) | rank ∈ {4, 16} × modules ∈ {attn-only, all} @ lr 1e-4 | 4 |
| Winner seeds | winner + seeds 123, 456 | +2 |
| Zero-shot | base BitNet, base Qwen 4-bit (same prompts) | eval-only |

Per model per task: 6 training runs + zero-shot evals ⇒ **24 short training
runs + evals total** (BitNet + Qwen × 2 tasks). Test-set evaluation for all;
predictions archived per-example for significance tests (§11).

### 9.5 Outcomes & reporting

- Transfer verdict per task: does r4/attn-only beat r16/all on ternary
  weights, as on Spider? (Δ EX/F1 between cells, with seed variance on
  winners.)
- Adaptation-delta table: zero-shot → fine-tuned gain per model per task.
- Failure-mode analysis on extraction (span boundary errors vs. type errors
  vs. JSON-format failures) — connects to the ternary-precision story.

**Estimated compute:** ≈24 short runs + evals ≈ 30–40 GPU-h (short-sequence
tasks; month-1 tail or early month 2).

---

## 10. Stretch Goals (month 2, non-blocking)

- **D — Falcon-E second ternary model:** run the best Spider recipe +
  full-dev eval on Falcon-E-1B/3B-Instruct to test generality beyond
  BitNet. Only if month-1 phases complete with ≥60 CU remaining.
- **F — BIRD:** evaluate best Spider-fine-tuned checkpoints zero-shot on
  BIRD dev (no BIRD training in v2 scope). Only with ≥80 CU remaining.

---

## 11. Statistical & Reporting Standards (all phases)

- All result JSONs carry: model, revision, seed, config, split, engine,
  hardware, timestamps (schema: extend v1 `METRICS_FIELDS` with
  `engine`, `energy_j_per_prompt`, `adapter_format`).
- Per-example predictions archived for every eval → enables all paired tests.
- Report mean ± std for multi-seed cells; single-seed sweep cells labeled as
  selection evidence only (never headline numbers).
- Training curves (loss + val EX per epoch) reported for all finalists;
  convergence discussed in the paper.
- Negative/failed paths (e.g., a conversion that doesn't work) logged in
  `docs/problems.md` v2 section — v1 set the precedent of honest post-mortems.

## 12. Risk Register (Phase-0 pilot gates everything)

| Risk | Gate (Phase 0) | Fallback |
|---|---|---|
| bitnet.cpp won't build on Colab CPU (clang issues, seen on Kaggle) | build + generate smoke test | llama.cpp TQ paths carry Contribution C; bitnet.cpp run on local Windows CPU with hardware noted |
| TQ1_0/TQ2_0 conversion of our exact model | convert microsoft/bitnet-b1.58-2B-4T-bf16 → GGUF, sanity generation | drop C4/C5, keep bitnet.cpp |
| PEFT adapter → GGUF LoRA for runtime path A3 | `convert_lora_to_gguf.py` + QVAC `--lora` smoke test | A3 replaced by A2+A4 (dequant + adapter-quant) with documented limitation |
| `torch.compile` + AutoBitLinear unstable on L4 | 20-example eval at tolerance vs eager | eager-only C2 removed; documented (BF16 still fixes v1's dtype collapse issue) |
| Colab disconnects | all scripts resumable; Drive checkpointing | n/a |
| NVML unavailable on Colab L4 | power sample read in pilot | report GPU paths as tok/s + VRAM only; E downgraded |

## 13. Phasing & Compute Budget (~130 GPU-h/month)

| Phase | Weeks | Deliverable | Est. GPU-h |
|---|---|---|---|
| 0 | 1 | Repo reorg (done), pilot gates passed, data prepared, notebooks ready | ~5 |
| 1 | 1–3 | B1–B3 complete: sweeps, finalists, full-dev evals, stats | ~70–90 |
| 2 | 3–4 | C+A+E: engine matrix, adapter-gap study, energy | ~25–40 |
| 3 | 4–6 | B: multi-task transfer | ~30–40 |
| 4 | 6+ | Stretch D/F; paper drafting (starts Phase 2) | month-2 budget |

## 14. Paper Framing & Venue Strategy

- v1 cited as prior work; v2 framed as an **extension with ≥50% new
  material** (safe whether or not ICINCDS proceedings turn out archival).
- Headline: the adapter–kernel deployment gap (Contribution A) +
  corrected efficiency story (C+E) + blueprint generality (B) on a
  variance-aware, same-split methodology.
- Venue decision deferred until Phase 2 results:
  - **Journal** (ESWA / Neurocomputing / Applied Intelligence class):
    full corpus, 11–15 pp.
  - **Workshop** (ICLR/ACL 2027 efficiency or Text-to-SQL tracks,
    deadlines ~Jan–Mar 2027): focused 4–8 pp on A+C+E with B as supporting.
- Related-work update mandatory: BitLoRA (ESWA 2026), Low-Rank Ternary
  Adaptation (ECCV 2026), BitDistill (Microsoft 2025), QVAC Fabric (2026),
  bitnet.cpp technical report, official BitNet GPU kernel release. v1's
  "first LoRA ablation on BitNet" claim is retired and replaced with the
  first **deployment-aware** study of LoRA-fine-tuned ternary LLMs on a
  structured generation task.

## 15. Success Criteria

1. All five ISCMI concerns remediated with archived evidence.
2. Merge-collapse quantified (analytic + empirical) with ≥1 viable escape
   path measured end-to-end.
3. Engine matrix complete for ≥5 paths with energy for GPU paths.
4. Multi-task transfer answered (either direction) with seeds.
5. Results corpus sufficient for both venue framings without re-runs.
6. No unreproducible number in the final paper.

## 16. Deferred Decisions (revisit at Phase 2 checkpoint)

- ~~Multi-task dataset selection~~ — resolved: CoNLL03-as-JSON (extraction) +
  Banking77 (classification) with fallbacks, per §9.2.
- Whether Qwen gets a BF16 (non-quantized) third arm in C — only if CU headroom.
- Final venue (journal vs. workshop) — after Phase 2 data lands.
- arXiv preprint timing (after venue decision, to respect anonymities).
- Whether stretch goals D/F proceed (month-2 CU thresholds per §10).
