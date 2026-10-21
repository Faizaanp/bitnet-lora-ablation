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
  without variance analysis.
- **v2 (this repo, in progress)**: a deployment-aware extension study that
  fixes all five concerns and adds new contributions. See
  `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`.

## Repository layout

```
├── src/               # v2 experiment pipeline (Colab L4, parameterized CLI)
│   ├── config.py            # defaults, sweep grids, seeds
│   ├── prepare_spider.py    # Spider splits & schema extraction
│   ├── train_bitnet.py      # BitNet LoRA training (loss curves archived)
│   ├── train_qwen.py        # Qwen2.5 4-bit matched baseline
│   ├── evaluate_spider.py   # EX/EM engine with SQLite timeout guard
│   ├── benchmark_inference.py  # latency/throughput/memory harness
│   ├── pilot.py             # pre-flight gradient-flow smoke test
│   └── build_results.py     # aggregation & tables
├── notebooks/         # Colab L4 driver notebooks (resumable)
├── results/
│   └── v1-t4/         # canonical v1 (Kaggle T4 era) results — DO NOT MODIFY
│       └── legacy/   # superseded/duplicate historical artifacts
├── docs/
│   ├── paper-icincds2026.md # the accepted v1 paper
│   ├── drafts/        # earlier drafts
│   ├── specs/         # design specs (v2 spec lives here)
│   └── findings.md, problems.md, ... # v1 analysis logs
├── archive/           # preserved history (legacy code, Kaggle docs, old plans)
└── data/              # gitignored — Spider & processed data
```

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
