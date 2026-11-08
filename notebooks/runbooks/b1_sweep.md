# B1 — Selection Sweeps on L4 (spec §5.1) — 9 runs, seed 42

Prerequisite: all Phase-0 gates recorded (`pilot.md`).
Selection eval = `--use_sample_manifest` (the locked 100-example sample).

## Per-session preflight (run ONCE per Colab session — /content is wiped each time)

```python
from google.colab import drive
drive.mount('/content/drive')
WORK = '/content/drive/MyDrive/bitnet_v2'; REPO = '/content/bitnet_v2'
!test -d {REPO} || (cd /content && unzip -q conferencepaper.zip -d {REPO})
!cd {REPO} && pip -q install -r requirements.txt
!pip -q uninstall -y torchao
!test -f {WORK}/data/spider_train.jsonl && echo DATA_OK || echo RUN_EXTRACT_FIRST
```
`DATA_OK` → proceed. Otherwise run `run_all.py` steps 2–3 first.

**No HF_HOME on Drive** (findings-v2 E14: Google Drive corrupts the multi-GB
safetensors via FUSE; the default `/root/.cache` re-downloads per session in
~20 s). Model cache is ephemeral-by-design; everything that matters
(data, GGUF, runs/) is on Drive.

If a session dies mid-run, re-run only the interrupted command — Drive has the
partial checkpoint; add `--resume` to continue from the last epoch checkpoint.

All commands assume: `os.chdir(REPO)`, Drive mounted, `{WORK}/data` prepared.

## Run 1–4: Rank sweep (target_modules=all)

```python
for r in [4, 8, 16, 32]:
    label = f"bitnet_r{r}_all_lr1e4"
    !python src/train_bitnet.py --rank {r} \
        --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
        --learning_rate 1e-4 --seed 42 \
        --output_dir {WORK}/runs/{label} --data_dir {WORK}/data
```

**Per-run artifacts expected:** `run_config.json`, `loss_history.json`,
`eval_history.json` (val EX per epoch), `checkpoint_epoch{1..N}/`,
`final/`, `metrics.json` (with `val_ex_history`).

## Run 5–6: Module sweep (rank=4)

```python
!python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \
    --learning_rate 1e-4 --seed 42 \
    --output_dir {WORK}/runs/bitnet_r4_attn_lr1e4 --data_dir {WORK}/data
!python src/train_bitnet.py --rank 4 --target_modules gate_proj up_proj down_proj \
    --learning_rate 1e-4 --seed 42 \
    --output_dir {WORK}/runs/bitnet_r4_mlp_lr1e4 --data_dir {WORK}/data
```

## Run 7–9: LR sweep (rank=4, attn-only)

```python
for lr in ["5e-5", "2e-4", "5e-4"]:
    label = f"bitnet_r4_attn_lr{lr}"
    !python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \
        --learning_rate {lr} --seed 42 \
        --output_dir {WORK}/runs/{label} --data_dir {WORK}/data
```

## Selection evals (manifest sample, eager)

```python
import glob
for ck in sorted(glob.glob(f"{WORK}/runs/*/final")):
    label = ck.split("/")[-2]
    !python src/evaluate_spider.py --checkpoint_dir {ck} --model_type bitnet \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b1/{label} --use_sample_manifest \
        --seed 42 --run_label {label}
```

## Selection procedure (record table in `{WORK}/results/b1/selection.md`)

1. Read each `results/b1/<label>/eval_summary_val.json` → `execution_accuracy`.
   (manifest evals are VAL-split by construction — E17 B#1)
2. Verify `checkpoint_epoch{N}` val-EX history in `eval_history.json` —
   the best epoch checkpoint (not necessarily `final/`) is the selection
   candidate per spec §5.2. If best-epoch ≠ final, re-run the selection
   eval on that epoch checkpoint and use ITS score in the table.
3. Winners: best rank (all-modules), best module set (r4), best LR (r4-attn).
4. Fill the selection table (| run | val EX | best epoch |) and commit it
   to the repo under `results/v2/b1/selection.md`.

**Checkpoint-selection eval on non-final epochs (when needed):**

```python
!python src/evaluate_spider.py --checkpoint_dir {WORK}/runs/<label>/checkpoint_epoch2 \
    --model_type bitnet --data_dir {WORK}/data \
    --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/b1/<label>_epoch2 --use_sample_manifest \
    --seed 42 --run_label <label>_epoch2
```

**CU discipline:** log per-run wall time + CU estimate after each run;
stop and resume in the next session if budget/session limits hit
(`--resume` flag restores from latest Trainer checkpoint).
