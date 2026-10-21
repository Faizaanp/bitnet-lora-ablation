# Phase-0 Pilot Runbook (Colab L4) — spec §12 gates

Setup: Colab → Runtime → Change runtime type → **L4 GPU**.
Mount Drive first (all artifacts persist there):

```python
from google.colab import drive
drive.mount('/content/drive')
WORK = "/content/drive/MyDrive/bitnet_v2"   # persistent workspace
REPO = "/content/bitnet_v2"                 # clone of the repo
import os; os.makedirs(WORK, exist_ok=True)
```

```python
!git clone <YOUR_REPO_URL> {REPO}
!pip -q install torch transformers peft trl datasets accelerate bitsandbytes
!pip -q install "huggingface_hub[cli]"
```

## Gate 1 — Environment audit

```python
import os; os.chdir(REPO)
!python src/env_check.py --output_dir {WORK}/results/env
```

**PASS criteria (all must hold):**
- `gpu.gpu_name` = "NVIDIA L4"
- `gpu.compute_capability` = "8.9"
- `gpu.vram_total_gb` ≈ 22.5–24
- `gpu.bf16_supported` = true
- `torch_compile.compile_ok` = true
- `power.nvidia_smi_power_query` = true

If `compile_ok` is false → record the reason string, set fallback
`--engine eager` everywhere, and note it in `results/cu-log.md` (spec §12).

## Gate 2 — Spider data prep

Upload Spider to Drive at `{WORK}/spider` (train_spider.json, dev.json,
tables.json, database/).

```python
!python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir {WORK}/data
```

**PASS criteria:**
- `Data audit: {"train": ~5600, "val": ~1400, "dev": 1034, "sample": 100,
  "dev_size_matches_constant": true}`
- Files exist: `spider_train.jsonl`, `spider_val.jsonl`, `spider_dev.jsonl`,
  `val_sample_100.jsonl`, `sample_manifest.json`, `data_audit.json`.
- **Determinism check (run prep twice, compare):**

```python
import json, hashlib
!python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir /tmp/data2
m1 = hashlib.md5(open(f"{WORK}/data/sample_manifest.json","rb").read()).hexdigest()
m2 = hashlib.md5(open("/tmp/data2/sample_manifest.json","rb").read()).hexdigest()
assert m1 == m2, "sample manifest not deterministic!"
print("manifest deterministic:", m1)
```

Expected: `manifest deterministic: <same hash both runs>`

## Gate 3 — BitNet loads + generates on L4 (BF16, no TORCHDYNAMO_DISABLE)

```python
import os; os.environ.pop("TORCHDYNAMO_DISABLE", None)
!python src/evaluate_spider.py \
    --checkpoint_dir {WORK}/runs/none --model_type bitnet \
    --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/pilot --split val --max_examples 5 \
    --zero_shot --run_label pilot_zero_shot
```

NOTE: `--checkpoint_dir {WORK}/runs/none` is a dummy path; with
`--zero_shot` the adapter is not loaded (Task 5 wiring).

**PASS criteria:**
- Prints `bf16 supported: True → using torch.bfloat16`
- 5 examples process in < 10 min total; `eval_summary.json` written
- ≥ 1 of 5 outputs is syntactically plausible SQL (zero-shot may be wrong,
  but must not be degenerate `"!!!"` — if it is, STOP: that is the v1
  fp16-collapse symptom (problems.md #1); do not proceed until resolved.)

## Gate 4 — torch.compile eval smoke (engine=compile)

```python
!python src/evaluate_spider.py \
    --checkpoint_dir {WORK}/runs/none --model_type bitnet \
    --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/pilot_compile --split val --max_examples 5 \
    --zero_shot --engine compile --run_label pilot_compile
```

**PASS criteria:** prints `torch.compile ENABLED for evaluation`; per-example
time ≤ eager Gate-3 time. If compile crashes → mark `compile_ok=false`,
record in cu-log, continue with eager (spec §12 fallback).

## Gate 5 — bitnet.cpp + llama.cpp smoke (ternary engines, CPU)

```python
# bitnet.cpp (official CPU kernels)
%cd /content
!git clone --recursive https://github.com/microsoft/BitNet.git
%cd BitNet
!python setup_env.py --quant-type i2_s -hf microsoft/bitnet-b1.58-2B-4T-gguf
!python run_inference.py models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
    --prompt "The capital of France is" --gen 20
```

**PASS criteria:** builds without fatal error; generates ≥ 5 tokens/s on
Colab CPU (record the actual tok/s in cu-log).
If the build fails on clang (v1's Kaggle issue) → record error, fall back:
run bitnet.cpp on the local Windows machine, note hardware difference in
the paper (spec §12).

```python
# llama.cpp TQ formats via QVAC fork scripts (upstream llama.cpp may lack TQ)
%cd /content
!git clone --recursive https://github.com/tetherto/qvac-fabric-llm.cpp
%cd qvac-fabric-llm.cpp
!cmake -B build && cmake --build build --target llama-cli -j 2
!python convert_hf_to_gguf.py /root/.cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T-bf16 \
    --outtype tq2_0 --outfile /tmp/bitnet.tq2_0.gguf
!./build/bin/llama-cli -m /tmp/bitnet.tq2_0.gguf -p "The capital of France is" -n 20 --flash-attn off
```

**PASS criteria:** TQ2_0 conversion succeeds; llama-cli generates coherent
text (record tok/s). If the QVAC build fails → bitnet.cpp alone satisfies
the Phase-2 engine matrix minimum (spec §6 fallback row).

## Gate 6 — LoRA adapter → GGUF conversion smoke (Contribution A3 feasibility)

```python
# after any Gate-3-style fine-tuned adapter exists later; in Phase 0 we only
# verify the converter RUNS on a random adapter:
!python convert_lora_to_gguf.py --base /tmp/bitnet.tq2_0.gguf \
    --lora {WORK}/runs/pilot_dummy_adapter --out /tmp/dummy_lora.gguf
```

If this fails on a dummy adapter → Contribution A3 (runtime LoRA) is
downgraded to A2+A4 (spec §12 fallback); record in cu-log.

## Phase-0 exit checklist (record in `{WORK}/results/cu-log.md`)

| Gate | Status | Evidence |
|---|---|---|
| 1 env | ☐ | env_audit.json fields |
| 2 data | ☐ | data_audit.json + determinism hash |
| 3 BitNet eager | ☐ | pilot eval_summary.json |
| 4 compile | ☐ | pilot_compile summary or fallback note |
| 5 ternary engines | ☐ | tok/s recorded per engine |
| 6 adapter→GGUF | ☐ | works / fallback noted |

Also record: session start/end times, CU estimate (delta from Colab badge).
All Phase-0 gates must be recorded before starting B1 (see `b1_sweep.md`).
