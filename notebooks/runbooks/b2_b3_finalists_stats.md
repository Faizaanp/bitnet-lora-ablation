# B2 — Finalists on Full Spider Dev (spec §5.2) + B3 Stats (§5.3)

Prerequisite: B1 selection table complete (`b1_sweep.md`). `<BEST>` below =
the B1 winner (expected r4/attn/1e-4 — but USE THE MEASURED winner, whatever
it is; if it is NOT r4/attn/1e-4, record prominently — v1's blueprint did
not replicate on L4, which is itself a finding).

## Finalist training — seeds 123 and 456 (42 exists from B1)

```python
for seed in [123, 456]:
    !python src/train_bitnet.py --rank <R> --target_modules <MODULES> \
        --learning_rate <LR> --seed {seed} \
        --output_dir {WORK}/runs/best_seed{seed} --data_dir {WORK}/data
```

## Qwen matched baseline — 3 seeds

```python
for seed in [42, 123, 456]:
    !python src/train_qwen.py --rank 4 \
        --target_modules q_proj k_proj v_proj o_proj \
        --learning_rate 2e-4 --seed {seed} \
        --output_dir {WORK}/runs/qwen_seed{seed} --data_dir {WORK}/data
```

## Full-dev evaluations (1,034 examples — the paper numbers)

```python
import glob
for run in ["<BEST_LABEL>", "best_seed123", "best_seed456",
            "qwen_seed42", "qwen_seed123", "qwen_seed456"]:
    ck = f"{WORK}/runs/{run}/final"
    !python src/evaluate_spider.py --checkpoint_dir {ck} \
        --model_type bitnet \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b2/{run} --eval_split dev --max_examples 0 \
        --engine compile --seed <SEED> --run_label {run}
```
(For qwen runs use `--model_type qwen_4bit`.)

## Zero-shot baselines on full dev (adaptation-delta context)

```python
for m in ["bitnet", "qwen_4bit"]:
    !python src/evaluate_spider.py --checkpoint_dir none --model_type {m} \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b2/zero_shot_{m} --eval_split dev --max_examples 0 \
        --zero_shot --engine compile --run_label zero_shot_{m}
```

## B3 — Statistics

```python
!python src/stats.py --results_dir {WORK}/results/b2 \
    --pair best_vs_qwen \
    --a_glob "*<BEST_LABEL>*/eval_results_dev.json" \
    --b_glob "*qwen_seed42*/eval_results_dev.json" \
    --out {WORK}/results/b2/stats_pair_best_qwen.json
```
(The `stats.py` CLI was added in the E17 audit — it globs relative to
`--results_dir`, requires exactly one match per side, asserts the two files
are row-aligned (`assert_pairable`), and runs bootstrap + randomization.
EX timeouts score 0 via `load_correctness`.)

```python
import sys; sys.path.insert(0, f"{REPO}/src")
import stats, glob, json
def vec(p):
    return stats.load_correctness(p)
best = vec(f"{WORK}/results/b2/<BEST_LABEL>/eval_results_dev.json")
qwen = vec(f"{WORK}/results/b2/qwen_seed42/eval_results_dev.json")
pair = {"bootstrap": stats.paired_bootstrap(best, qwen),
        "randomization": stats.approximate_randomization(best, qwen)}
json.dump(pair, open(f"{WORK}/results/b2/stats_pair_best_qwen.json", "w"), indent=2)
print(json.dumps(pair, indent=2))
```

Seed aggregation:

```python
rows = [json.load(open(f"{WORK}/results/b2/{r}/eval_summary_dev.json"))
        for r in ["<BEST_LABEL>", "best_seed123", "best_seed456"]]
agg_bitnet = stats.aggregate_seeds(rows, ["execution_accuracy", "exact_match"])
rows_q = [json.load(open(f"{WORK}/results/b2/{r}/eval_summary_dev.json"))
          for r in ["qwen_seed42", "qwen_seed123", "qwen_seed456"]]
agg_qwen = stats.aggregate_seeds(rows_q, ["execution_accuracy", "exact_match"])
json.dump({"bitnet": agg_bitnet, "qwen": agg_qwen},
          open(f"{WORK}/results/b2/seed_aggregate.json", "w"), indent=2)
```

## Final verification checklist (all must be true before Phase 2)

- [ ] 6 finalist full-dev `eval_summary_dev.json` files exist; each
      `total_examples` = 1034
- [ ] 2 zero-shot full-dev summaries exist (1034 each)
- [ ] `eval_history.json` + `loss_history.json` archived for every training run
- [ ] `stats_pair_best_qwen.json` exists; p-values and delta recorded
- [ ] `seed_aggregate.json` exists; mean±std for EX/EM both models
- [ ] `aggregate.md` generated via `python src/build_results.py --v2_results_dir {WORK}/results`
- [ ] All artifacts copied from Drive into repo `results/v2/` and committed
- [ ] `results/cu-log.md` updated with total Phase-1 CU spend

Copy artifacts into the repo:

```python
!cp -r {WORK}/results/b1 {REPO}/results/v2/
!cp -r {WORK}/results/b2 {REPO}/results/v2/
!cp {WORK}/data/sample_manifest.json {REPO}/results/v2/
!cp {WORK}/data/data_audit.json {REPO}/results/v2/
```
