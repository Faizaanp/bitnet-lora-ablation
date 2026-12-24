# BitNet LoRA on Text-to-SQL — Research Project

Empirical study of Low-Rank Adaptation (LoRA) on native 1.58-bit ternary LLMs
(`microsoft/bitnet-b1.58-2B-4T-bf16`) for Text-to-SQL (Spider), compared against
a matched 4-bit quantized baseline (Qwen2.5-3B NF4).

## Publication status

- **v1 paper** (`docs/paper-icincds2026.md`): *"Adapting 1.58-bit BitNet for
  Text-to-SQL with LoRA"* — **accepted at ICINCDS 2026**.
- **ISCMI 2026 review (reject)** surfaced five methodological weaknesses:
  mismatched evaluation subsets, inefficient eager-mode setup, no optimized
  kernels (bitnet.cpp), incomplete training details, single-seed results
  without variance analysis. Those five items drive the v2 design.
- **v2 (this repo, in progress)**: a deployment-aware extension that fixes all
  five concerns and adds new contributions: variance-aware LoRA ablation,
  the adapter–kernel gap (A1–A4 escape paths), a same-hardware engine matrix
  with energy, and multi-task transfer. Draft:
  `docs/paper-v2-draft.md`; design:
  `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`; running
  log: `docs/findings-v2.md`.

## v2 results so far (as of 2026-12-21 22:33)

> Results artifacts are kept locally under `results/v2/` (gitignored) and
> summarized here. Paper tables are generated into `docs/tables/`.

### Status

| Component | State |
|---|---|
| B1 sweep (9 configs: rank / modules / LR) | **9/9 complete** |
| B2 Stage A selection re-evals | **9/9 complete** |
| B2 Stage B selection (`results/v2/selection.json`) | **complete** — winner `r32/all lr 1e-4` (selection_score 52.0) |
| B2 Stage C zero-shot full-dev baselines | **complete** |
| B2 Stage D finalists (2 BitNet seeds + 3 Qwen seeds) | **5/5 complete** |
| B2 Stage E full-dev evals (n=1034, 6 finalists) | **6/6 complete** |
| B2 Stage F statistics (`seed_aggregate`, paired tests) | **complete** (all-seed hierarchical stats added; see below) |
| Phase-2 engine matrix + adapter gap + A1-A4 escape paths | **stopped 2026-12-25 00:15** at user request: all 4 engine benchmarks (`hf_eager_bitnet`, `hf_compile_bitnet`, `hf_eager_qwen_4bit`, `llamacpp_bitnet` base) and r32 gap complete; A1 0/300 EX (corrected latent merge; genuine collapse), A1 ternary-grid variant 18.67%, A2 dense BF16 36.67%, A4 int8/int4 35.0%; A3 runtime-LoRA partial 80/300 (1.2% EX), full A3 eval + LoRA benchmark pending resume |
| Phase-3 multi-task transfer | not run; data + val-selected orchestrator + report tool staged |
| Tests | passing (CPU, no GPU/network needed) |

### B1 hyperparameter sweep (locked 100-example validation sample, seed 42)

Selection basis is the best per-epoch val-EX (`selection_score`; B1 curve).
Standalone Stage-A re-evaluation of the surviving checkpoints is kept as a
separate column in `results/v2/selection.json` / Table 1 (it disagrees on the
top two — r16 55.0 vs r32 49.0 — documented as harness variance; r4/r8
best-epoch adapters were lost to an earlier runtime reclaim and are daggered).

| Axis | Result (curve best-epoch val EX) |
|---|---|
| Rank (all modules, lr 1e-4) | r4 40.0 → r8 48.0 → r16 50.0 → **r32 52.0** |
| Modules at r4/all anchor (lr 1e-4) | all **40.0** > mlp 34.0 > attn 26.0 |
| LR at r4/attn anchor | 5e-5 18.0 < 1e-4 26.0 < 2e-4 37.0 < **5e-4 49.0** |
| **Selected config** | **r32 / all modules / lr 1e-4** |

v1's "rank 4 optimal" and "attention-only optimal" claims are contradicted at
every epoch by this sweep.

### Zero-shot full-dev baselines (n=1034, no adapters)

| base model | full-dev EX | EM | n | timeouts |
|---|---:|---:|---:|---:|
| BitNet b1.58-2B-4T (BF16 base) | **20.60%** | 3.87% | 1034 | 0 |
| Qwen2.5-3B NF4 | **51.74%** | 10.15% | 1034 | 0 |

### Finalists (selection sample curves, n=100/epoch)

| Finalist | Seed | Epoch 1 / 2 / 3 val EX |
|---|---:|---|
| BitNet r32/all lr1e-4 | 42 | 41 / — / 52 (epoch-2 eval lost to a runtime stop) |
| BitNet r32/all lr1e-4 | 123 | 47 / 51 / 48 |
| BitNet r32/all lr1e-4 | 456 | 48 / 51 / 57 |
| Qwen2.5-3B NF4 r4/attn lr2e-4 | 42 | 69 / 81 / 79 |
| Qwen2.5-3B NF4 r4/attn lr2e-4 | 123 | 76 / 81 / 82 |
| Qwen2.5-3B NF4 r4/attn lr2e-4 | 456 | 75 / 82 / 79 |

Qwen LoRA is substantially stronger on the selection sample. Reported numbers
come only from full Spider dev (n=1034) with three seeds and paired tests.

### Stage E full-dev results (n=1034, all 6 finalists complete)

| Finalist | Best-epoch checkpoint | EX | EM | Timeouts / missing DB |
|---|---|---:|---:|---:|
| BitNet r32/all seed 42 | `checkpoint_epoch3` | **35.49%** (367) | 22.82% (236) | 0 / 0 |
| BitNet r32/all seed 123 | `checkpoint_epoch2` | **35.11%** (363) | 22.73% (235) | 0 / 0 |
| BitNet r32/all seed 456 | `checkpoint_epoch3` | **34.82%** (360) | 22.15% (229) | 0 / 0 |
| Qwen2.5-3B NF4 seed 42 | `checkpoint_epoch2` | **63.44%** (656) | 41.10% (425) | 0 / 0 |
| Qwen2.5-3B NF4 seed 123 | `checkpoint_epoch3` | **65.96%** (682) | 41.97% (434) | 0 / 0 |
| Qwen2.5-3B NF4 seed 456 | `checkpoint_epoch2` | **63.93%** (661) | 42.75% (442) | 0 / 0 |

**Aggregate (3 seeds, mean ± sample s.d.)**: BitNet r32/all **35.14 ± 0.34% EX**
(22.57 ± 0.36 EM); Qwen2.5-3B NF4 **64.44 ± 1.34% EX** (41.94 ± 0.83 EM).
Both models improve over their zero-shot bases (BitNet 20.60% → 35.14%,
+14.5 pp; Qwen 51.74% → 64.44%, +12.7 pp); Qwen's accuracy lead (~29.3 pp)
is consistent with the 31.1 pp zero-shot base gap.

**Paired significance (same 1034 dev rows, 10k resamples)**:
- Seed-42 pair (selected config vs Qwen seed 42): Δ EX = **−27.95 pp**
  (95% CI [−31.24, −24.66]), bootstrap p < 1e-4, approximate-randomization
  p < 1e-4.
- All-seed hierarchical bootstrap (3 seed-matched pairs): Δ = **−29.30 pp**
  (95% CI [−32.11, −26.43], p < 1e-4); per-seed Δ −27.95 / −30.85 / −29.11;
  BitNet-only rows 45/38/43 vs Qwen-only 334/357/344.
- Seed stability (any-of-3-seeds oracle): BitNet 42.84% EX, Qwen 73.98% EX.

Per-example structural strata, gain-over-zero-shot, and error counts are in
`docs/tables/analysis_summary.md` (BitNet vs Qwen on JOIN 17.0 vs 42.5%,
GROUP BY 37.5 vs 52.0%, ORDER BY 43.1 vs 61.0%, HAVING 29.1 vs 51.9%,
set-op 9.8 vs 39.0%, subquery 14.5 vs 44.6%).

### Adapter–kernel gap and escape paths (measured 2026-12-24; A3 partial)

For the B2 finalist r32 adapter, γ = 2.1729 (scaling α/r = 2.0), **210/210
layers collapse**, round-to-zero fraction **1.0000**, margins
**0.0095–0.1469**, mean ‖ΔW‖ **19.2332**. The measured flip count is
60,858,422 / 2,084,044,800 entries (2.92%; all 210 layers have some changed
entry), so the naive latent merge is not bit-exact.

On the seed-42 300-example dev subset (finalist reference **35.67% EX**):
- **A1 latent merge + requant:** **0/300 EX** after correcting a materialization
  bug (effective `γ·merged_s` verified under online quantization); this is a
  genuine catastrophic collapse from the 2.92% symbol flips. The fixed-gamma
  ternary-grid merge variant has 0 flips by the margin proof and equals
  zero-shot base: **18.67% EX / 4.67% EM**.
- **A2 dense BF16** (210 ternary base projections reconstructed, then LoRA
  merged; `quantization_config` removed): **36.67% EX / 22.0% EM**, 4.98 GB.
- **A4 adapter fake quantization:** int8 **35.0% EX / 23.33% EM** (0.755%
  relative error); int4 **35.0% EX / 23.33% EM** (13.69% relative error).
- **A3 runtime LoRA on TQ2_0:** adapter GGUF (420 tensors, α=64, rank 32) and
  base TQ2_0 weights verified correct, but llama.cpp greedy generation diverges
  from HF (partial eval stopped at 80/300, 1.2% EX). Full 300-example eval + LoRA
  benchmark remain pending resume; `escape_paths.json`/Tables 6 & 9 pending.
- Phase-2 stopped 2026-12-25 00:15 local; session terminated (0 sessions, 0.00
  CU/h, balance 170.11 CU); bundles hash-verified and weights ingested. Resume
  from `docs/findings-v2.md` §8.53.

## Repository layout

```
├── src/               # v2 experiment pipeline (Colab L4, parameterized CLI)
├── notebooks/         # resumable Colab drivers (B1 runner, B2 pipeline, Phase-2/3)
├── tools/             # runtime setup, supervisor, tables, stop-weight ingest,
│                      #   converter patch, all-seed stats
├── docs/              # paper draft, findings log (E1–E92), specs, tables
├── tests/             # 370 unit tests (CPU, no GPU/network)
├── results/           # local results/artifacts (gitignored; not pushed)
└── archive/           # preserved v1 history
```

## How to resume the study

```bash
# local: start the unattended supervisor (L4 only; allocates, provisions,
# restores artifacts+weights, resumes B2 where it stopped)
.venv\Scripts\python.exe tools\supervisor.py --retry 180 --poll 600 --accelerators L4

# after B2 completes, on the runtime (idle GPU):
python -u notebooks/phase2_runner.py --stage all   # engines + gap + A1-A4 escape
python -u notebooks/phase3_runner.py --stage all   # multi-task transfer
python tools/make_paper_tables.py --results_dir results/v2 --out_dir docs/tables
```

Checkpoint/artifact safety: stop bundles are downloaded and hash-verified;
`tools/ingest_stop_weights.py` merges a verified `all_weights.tgz` into the
local `_weights` mirror before the next resume. Do not open the managed runtime
in a browser (it strips the CLI session name).

## v1 key results (T4 era, 100-example eval)

Best BitNet config: **rank-4, attention-only LoRA, lr=1e-4 → 33.0% EX / 13.0% EM**
vs. Qwen2.5-3B 4-bit: **57.0% EX / 30.0% EM**, 8.6 vs 1.8 tok/s decode,
2.09 vs 4.95 GB VRAM. Root cause of the efficiency gap: no fused ternary
CUDA kernels + `torch.compile` impossible on T4 (bfloat16).

## Reproducing v1

```bash
export TORCHDYNAMO_DISABLE=1   # critical on Tesla T4 only
python src/prepare_spider.py --spider_dir <spider> --output_dir data/
python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \
    --learning_rate 1e-4 --output_dir runs/bitnet_r4_attn_lr1e4
python src/evaluate_spider.py --checkpoint_dir runs/bitnet_r4_attn_lr1e4/final \
    --model_type bitnet --data_dir data/ --spider_db_dir <spider>/database \
    --output_dir results/ --split val --limit 100
```
