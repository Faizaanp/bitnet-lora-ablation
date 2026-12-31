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
- **v2 (this repo, complete draft)**: a deployment-aware extension that fixes all
  five concerns and adds new contributions: variance-aware LoRA ablation,
  the adapter–kernel gap (A1–A4 escape paths), a controlled engine matrix
  (GPU HF vs CPU-only TQ2_0) with energy, and multi-task transfer. Draft:
  `docs/paper-v2-draft.md`; design:
  `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`; running
  log: `docs/findings-v2.md`.

## v2 results so far (as of 2026-12-31 23:00)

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
| Phase-2 engine matrix + adapter gap + A1-A4 escape paths | **complete**: all 4 engine benchmarks + A3 runtime-LoRA benchmark + **A3 base-only TQ2_0 control**; r32 gap; escape subset (finalist 35.67% EX): A1 latent merge 0.0%, A1b grid merge 24.0%† (fence-aware zero-shot; strict 18.7%), A2 BF16 36.7%, **A3 TQ2_0 runtime LoRA 45.0% vs same-runtime base 25.3% (+19.7 pp, p<1e-4)**, A4 int8/int4 35.0% |
| Phase-3 multi-task transfer | **complete 2026-12-31**: 16/16 grid + 8/8 winner-seed jobs + 12 winner test evals + 4 zero-shot baselines; extraction entity F1 BitNet **77.8±1.4%** vs Qwen **90.5±0.9%** (zero-shot 26.1/25.3%); Banking77 accuracy BitNet **57.8±2.5%** vs Qwen **91.2±0.8%** (zero-shot 14.0/28.5%); Tables 10–11 generated; E110 sampling + E117 extraction stop-criterion fixes; L4 closed after completion (§8.66–8.68) |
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

| base model | full-dev EX (strict) | full-dev EX (fence-aware) | EM (fence-aware) | n | timeouts |
|---|---:|---:|---:|---:|---:|
| BitNet b1.58-2B-4T (BF16 base) | 20.60% | **23.89%** | 4.06% | 1034 | 0 |
| Qwen2.5-3B NF4 | 51.74% | **51.74%** | 10.15% | 1034 | 0 |

BitNet base generations are markdown-fenced (1023/1034 rows), so strict
`extract_sql` understates them; fence-aware rescoring of stored outputs gives
23.89% EX / 4.06% EM. Qwen base and all fine-tuned finalists/A3 emit bare SQL
(0 fences) and are unchanged (see `results/v2/b2/zero_shot_bitnet_robust_rescore.json`).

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
Both models improve over their zero-shot bases: BitNet 23.89% fence-aware
(20.60% strict) → 35.14% (+11.3 pp fence-aware / +14.5 pp strict); Qwen
51.74% → 64.44% (+12.7 pp). Qwen's accuracy lead (~29.3 pp) is consistent with
the 27.8 pp fence-aware zero-shot base gap (31.1 pp strict).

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

### Adapter–kernel gap and escape paths (complete 2026-12-26)

For the B2 finalist r32 adapter, γ = 2.1729 (scaling α/r = 2.0), **210/210
layers collapse**, round-to-zero fraction **1.0000**, margins
**0.0095–0.1469**, mean ‖ΔW‖ **19.2332**. The measured flip count is
60,858,422 / 2,084,044,800 entries (2.92%; all 210 layers have some changed
entry), so the naive latent merge is not bit-exact.

On the seed-42 300-example dev subset (finalist reference **35.67% EX**;
HF zero-shot base 24.0% EX fence-aware, strict 18.67%):
- **A1 latent merge + requant:** **0.0% EX** after correcting the
  materialization; this is a genuine collapse from the 2.92% symbol flips.
- **A1b ternary-grid merge:** 0 symbol flips by the margin proof and equals
  fence-aware zero-shot base: **24.0% EX / 5.0% EM** (strict parser 18.67% /
  4.67%).
- **A2 dense BF16:** **36.67% EX / 22.0% EM**, 4.98 GB, 15.5 min.
- **A3 runtime LoRA on TQ2_0 (patched qvac build):** **45.0% EX / 30.33% EM**
  (135/300, 0 timeouts, 86.5 MB adapter GGUF), after patching qvac BitNet FFN
  `LLM_FFN_SILU` → `LLM_FFN_RELU_SQR` to match `hidden_act: relu2` (E108).
- **A3 base-only TQ2_0 control:** same qvac runtime/binary/GGUF/prompts,
  no adapter: **25.33% EX / 1.67% EM** (76/300; 300/300 raw outputs
  markdown-fenced, so strict parser gives 9.67%). Fence-aware paired A3 LoRA
  vs base: **+19.67 pp** (95% CI [+14.00, +25.33], p<1e-4); qvac base vs HF
  zero-shot base +1.33 pp (CI [-3.00, +5.67], p=0.60); base vs HF finalist
  -10.33 pp (p=0.0004). Details `results/v2/escape_a3_base/`.
- **A4 adapter fake quantization:** int8 **35.0% EX / 23.33% EM** (0.755%
  relative error, 43.3 MB); int4 **35.0% / 23.33%** (13.69%, 21.6 MB).
- Engine matrix (Table 6): BitNet HF eager/compile 6.3/6.5 decode tok/s,
  485.8/498.5 J/prompt, 0.116/0.113 tok/J; Qwen NF4 8.8 tok/s, 168.3 J/prompt,
  0.203 tok/J; CPU TQ2_0 base 11.1 tok/s, A3 LoRA 9.4 tok/s (CPU energy n/a).
- **Phase-3 multi-task transfer: complete** (Tables 10–11; 200-example seed-42
  test subsets, 3 seeds; final-epoch checkpoints):
  - CoNLL-2003 extraction entity F1: BitNet **0.778±0.014** vs Qwen **0.905±0.009**
    (zero-shot 0.261 / 0.253; adaptation gains +51.7 / +65.2 pp).
  - Banking77 accuracy: BitNet **57.8±2.5%** vs Qwen **91.2±0.8%**
    (zero-shot 14.0% / 28.5%; adaptation gains +43.8 / +62.7 pp).
  - Val-selected configs: extraction bitnet r16/all (val F1 0.836), qwen r16/all
    (0.971); classification bitnet r16/all (0.64), qwen r16/attn (0.88, tied with
    r4/all 0.88 at n=100; deterministic first-max).
  - Extraction test failure audit (600 predictions/model): 0 JSON parse failures
    after E117 fix; span-boundary errors 111 vs 36 (BitNet vs Qwen), type errors
    53 vs 38, other 30 vs 6. L4 session closed after completion (balance 27.83 CU).

## Repository layout

```
├── src/               # v2 experiment pipeline (Colab L4, parameterized CLI)
├── notebooks/         # resumable Colab drivers (B1 runner, B2 pipeline, Phase-2/3)
├── tools/             # runtime setup, supervisor, tables, stop-weight ingest,
│                      #   converter patch, all-seed stats
├── docs/              # paper draft, findings log (E1–E120), specs, tables
├── tests/             # 385 unit tests (CPU, no GPU/network)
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
