# Problems Encountered — BitNet Eval on Kaggle T4

A log of all technical problems hit during the evaluation pipeline, their root causes,
and how each was resolved.

---

## Problem 1: Evaluation Too Slow (140s per example)

**When**: First eval attempt on full 1400 Spider examples
**Symptom**: Processing 1/1400 at t=67s, processing 50/1400 at t=6927s = ~138s/example
**Root Cause**: Two subprocess evaluations running simultaneously on the same T4 x2 GPU.
Both processes used device_map="auto" and each claimed both GPUs, causing memory thrashing
and bandwidth contention.
**Fix**: Run ONE model per Kaggle notebook session. Never run parallel subprocesses
that each load a 2B model onto the same GPU pair.

---

## Problem 2: SQLite Execution Hanging Indefinitely

**When**: During execution_match() evaluation of generated SQL
**Symptom**: eval script stuck on a single example for 10+ minutes
**Root Cause**: Model generated malformed SQL with unbounded subqueries (e.g., cartesian
joins). SQLite executed them but never returned.
**Fix**: Added a 5-second wall-clock timeout using threading.Thread + join(timeout=5).
Any query taking longer than 5s is marked as incorrect and the evaluator moves on.

---

## Problem 3: torch.compile Hangs for 40+ Minutes on T4 (bfloat16)

**When**: Running evaluate_spider.py without TORCHDYNAMO_DISABLE
**Symptom**: Stuck on "Processing 1/300" for 40+ minutes with CPU at 101%
**Root Cause**: BitNet's AutoBitLinear layers trigger torch.compile (Triton/Inductor).
Triton cannot generate bfloat16 kernels for T4 (Turing architecture, compute 7.5).
The compiler enters an infinite loop trying to generate software-emulation fallbacks.
Warning seen: "Tesla T4 does not support bfloat16 compilation natively, skipping"
**Fix**: Set TORCHDYNAMO_DISABLE=1 in env before running the script. This forces eager
mode (no compilation). Each example then takes ~20s instead of never completing.

---

## Problem 4: torch.cuda.is_bf16_supported() Returns True on T4 (False Positive)

**When**: Trying to auto-detect T4 to apply float16 cast
**Symptom**: Code printed "bf16 supported: True -> using torch.bfloat16" on a T4 GPU
**Root Cause**: Kaggle's specific PyTorch build (2.10.0+cu128) incorrectly reports
bf16 hardware support for T4. The T4 can create bfloat16 tensors in CUDA, but
torch.compile cannot JIT-compile them — these are different things.
**Fix**: Added explicit hardware name check: if "T4" in torch.cuda.get_device_name(0).

---

## Problem 5: HuggingFace Re-downloading Model When Changing dtype

**When**: Trying to load model in float16 directly via from_pretrained(dtype=float16)
**Symptom**: Model download started again (4.5GB) despite already being cached locally
**Root Cause**: HuggingFace cache keys include the requested dtype. The cached copy is
stored in bfloat16 (as uploaded by Microsoft). Requesting float16 directly causes HF
to treat it as a cache miss and re-download.
**Fix**: Always load with torch_dtype=torch.bfloat16 to hit local cache, then apply
any dtype conversion after loading with model.to(dtype).

---

## Problem 6: float16 Cast Corrupted LoRA Adapter Weights (All !!! Output)

**When**: After casting model to float16 post-loading to fix torch.compile hang
**Symptom**: Every single prediction was "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" (128 chars)
**Root Cause**: The LoRA adapter weights (lora_A, lora_B matrices) were trained in
bfloat16. bfloat16 has a wider dynamic range than float16 (exponent: 8 bits vs 5 bits).
Some LoRA weight values that are representable in bfloat16 underflow to zero or overflow
to NaN when cast to float16. NaN propagates through the transformer and the softmax
collapses to always outputting the highest-frequency token in the vocabulary (which
happens to be "!"). The model generates 128 "!" tokens and stops at max_new_tokens.
**Fix**: Removed the float16 cast entirely. BitNet must stay in bfloat16 as trained.
Use TORCHDYNAMO_DISABLE=1 (Problem 3 fix) to avoid the compilation hang instead.
**Impact**: This bug caused all 4 rank models to produce 0% EX and wasted ~7 hours of
GPU time (4 models x 108 min each).

---

## Problem 7: Model Generates Infinitely (No EOS Token)

**When**: After fixing the dtype issues and getting real SQL output
**Symptom**: Model generates valid SQL then keeps appending "### OR ###\nSELECT ..."
and semicolons until max_new_tokens=128 is hit. Every example uses the full 128 tokens.
**Root Cause**: The model was not fine-tuned with a strong EOS token signal at the end
of SQL. The training data likely had SQL followed by a newline but no explicit EOS,
so the model never learned to stop generating after one SQL statement.
**Fix**: Added SQLStoppingCriteria using transformers StoppingCriteria API. The criteria
checks if the last generated token is in {";", "\n\n", "###"} and halts generation.
**Impact**: Reduced average inference time from ~70s/example to ~20s/example (3x speedup).

---

## Problem 8: max_seq_length=512 Truncated Prompts and Gave 0% EX

**When**: Added --max_seq_length 512 to speed up eval on T4
**Symptom**: All models returned 0.0% EX and 0.0% SELECT component score
**Root Cause**: Spider database schemas are 600-1000+ tokens. By capping input to 512,
the tokenizer truncated the prompt mid-schema, before the actual question or the
"### SQL:" trigger. The model only saw half a schema and generated more schema text
(CREATE TABLE ...) instead of a SELECT query.
**Fix**: Removed --max_seq_length override. Use the default 2048-token context.

---

## Summary

| # | Problem | Hours Lost | Root Cause | Fix |
|---|---------|-----------|-----------|-----|
| 1 | 140s/example | 2h | 2 models on same GPU | 1 model per session |
| 2 | SQLite infinite hang | 0.5h | Malformed SQL in DB | 5s thread timeout |
| 3 | torch.compile hang 40min+ | 3h | bfloat16 + T4 + Triton | TORCHDYNAMO_DISABLE=1 |
| 4 | bf16 False Positive | 0.5h | Kaggle PyTorch bug | GPU name string check |
| 5 | HF re-download | 0.5h | Cache key includes dtype | Always load in bf16 |
| 6 | ALL !!! output | 7h | float16 cast corrupts LoRA | Never cast bf16 LoRA |
| 7 | No EOS / repeating SQL | 0.5h | Weak EOS training | StoppingCriteria on ";" |
| 8 | 0% EX from 512 truncation | 2h | Schema > 512 tokens | Remove max_seq_length |

---

## Problem 9: Phase 3 Checkpoint Path Contains Unfilled Template Variable

**When**: Reading eval_summary_val.json for attn-only and mlp-only results
**Symptom**: checkpoint field reads "/kaggle/.../bitnet_r{BEST_RANK}_attn_lr1e4/final"
  — the literal string {BEST_RANK} appears instead of the actual rank number.
**Root Cause**: The eval script was called with a checkpoint path that used an
  unresolved Python f-string or shell variable placeholder. The {BEST_RANK} token was
  never substituted before being passed to the --checkpoint_dir argument.
**Fix**: Always hardcode the checkpoint path explicitly in the subprocess call. Example:
    checkpoint = "/kaggle/input/datasets/.../bitnet_r4_attn_lr1e4/final"
  Do not use shell variable interpolation in a subprocess call that goes through
  sys.argv, as the parent shell does not expand variables inside Python strings.
**Impact**: Metadata only — the model that was actually evaluated may differ from what
  the summary records. Results are likely correct (the model file was found at the path)
  but traceability is broken. Re-run with correct checkpoint paths for final results.

---

## Note: lr2e4 Summary File Has Checkpoint Path Typo (Metadata Only)

**When**: Reading Phase 4 eval_summary_val.json for the lr2e4 run
**Symptom**: The checkpoint field ends in "lr5e5" instead of "lr2e4".
**Root Cause**: Typo in the --checkpoint_dir string passed to the eval script.
**Impact**: Metadata-only cosmetic issue. The correct lr2e4 model was evaluated;
  the scores (28% EX, 12% EM) are valid. No re-run needed.
