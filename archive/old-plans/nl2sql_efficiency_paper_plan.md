# 1.58-bit vs Quantized SLM Efficiency Benchmarking for NL2SQL — Project Plan

**Status:** Verification complete, all systems green. Ready to begin fine-tuning.
**Compute:** 2x Tesla T4 (Kaggle, 16GB each, no NVLink)
**Datasets:** BIRD, Spider
**Timeline:** Complete draft in ~4 weeks (college major-project deadline); actual conference submission has a ~2+ month window
**Separation note:** This project is fully independent from the journal-submitted BitNet NL2SQL work — different research question (efficiency, not methodology), different training runs, no reused checkpoints or data.

---

## Models Under Comparison

| # | Model | Precision | Fine-tuning method |
|---|---|---|---|
| 1 | BitNet b1.58 2B4T | 1.58-bit (ternary, BF16 master weights) | LoRA on `AutoBitLinear` layers |
| 2 | Qwen2.5-3B | 4-bit (QLoRA) | LoRA |
| 3 | Qwen2.5-3B | 8-bit (QLoRA) | LoRA |
| 4 | Qwen2.5-3B | BF16 | LoRA |

**Why LoRA everywhere:** standardizing the fine-tuning method across all four means the only variable in the comparison is base-model weight precision — not a mix of full fine-tuning vs. LoRA, which would confound the efficiency story and weaken the paper against reviewer scrutiny. Note the size mismatch (BitNet is 2B, Qwen is 3B) as an explicit limitation in the paper — not the same param count, but the closest available same-family ternary/full-precision pairing.

---

## Phase 0 — Verification (COMPLETE)

Four checks were run before committing build time to the full pipeline, specifically because BitNet's tooling has several non-obvious failure modes that are cheap to catch early and expensive to discover mid-benchmark.

### Check 1: Environment + Qwen2.5-3B load sanity
Loaded Qwen2.5-3B at 4-bit, 8-bit, and bf16 with no training — confirmed downloads, tokenizer, and memory footprint before touching the riskier model.
**Result:** All three loaded cleanly. Largest footprint (bf16) used ~3.87GB + 3.26GB across the two GPUs — comfortable headroom.

### Check 2: T4 BF16 compute check (BitNet)
T4 is Turing architecture (compute capability 7.5) — BF16 tensor-core acceleration only exists from Ampere (8.0+) onward, so this needed direct confirmation rather than assumption. Ran one forward + backward pass on `microsoft/bitnet-b1.58-2B-4T-bf16`.
**Result:** Completed in 6.79s, loss computed normally, zero NaN gradients. `torch.compile` declined to use its fused kernel path (harmless warning, not a correctness issue) — bf16 compute itself works fine on T4, just without that particular speedup. **Key number to keep:** ~11.58GB used on a single T4 for one micro-batch step (batch=1, short sequence, no optimizer yet) — this is your memory-budget anchor for the real training run.

### Check 3: LoRA-on-BitLinear attach test
The single highest-risk unknown — whether PEFT's LoRA implementation could actually attach to BitNet's custom `AutoBitLinear` layers (not standard `nn.Linear`).
**Result:** Succeeded. `trainable params: 3,993,600 || all params: 2,416,814,080 || trainable%: 0.1652`, and confirmed gradients actually flow into the adapter weights, not just that the config loaded without error. (First attempt hit an unrelated `torchao` version mismatch — fixed by upgrading to `torchao>=0.16.0`.)

### Check 4: Packed-format export + bitnet.cpp inference
This matters because stock `transformers` does not expose BitNet's real efficiency advantage — Microsoft's own model card is explicit that the memory/latency benefits only materialize through the dedicated `bitnet.cpp` C++ implementation. Benchmarking BitNet through plain transformers would produce misleadingly unfavorable numbers for your own paper's subject.
**Build issues hit and resolved, in order:**
- `run_inference.py` initially failed with `unrecognized arguments` — a copy-paste line-continuation issue, fixed by running as a single line.
- `FileNotFoundError: build/bin/llama-cli` — root cause was `LLAMA_BUILD_COMMON` defaulting to OFF when llama.cpp is included as a subdirectory (as BitNet does), which gates whether `tools/` (containing `llama-cli`) gets added to the build at all. Fixed by explicitly passing `-DLLAMA_BUILD_COMMON=ON` alongside `-DLLAMA_BUILD_TOOLS=ON` and `-DLLAMA_BUILD_EXAMPLES=ON`.
- `/kaggle/build is not a directory` — a cwd-persistence issue: `!cd BitNet` in a Jupyter cell doesn't carry over to the next cell. Fixed by using absolute `-S`/`-B` paths in a single chained command.
- `CMAKE_C_COMPILER: clang ... not found` — clang wasn't installed in the session. Fixed with `apt-get install -y clang`.
**Result:** `llama-cli` built successfully alongside the full suite of llama.cpp tools. Ran real inference on base (non-fine-tuned) BitNet-2B-4T:
```
Prompt: 42.9 t/s | Generation: 11.2 t/s
```
Output was incoherent — expected, since this is the base model with zero NL2SQL fine-tuning and no instruction framing on a raw SQL fragment. The pipeline executing cleanly end-to-end is what mattered here, and it did. These throughput numbers are your first real BitNet baseline data point.

**Verdict: all four checks passed. No fallback plan needed — proceed with LoRA uniformly across all four models as originally scoped.**

---

## Phase 1 — Dataset Preparation (Week 1, days 1-2)

- Download **Spider** (train/dev splits) and **BIRD** (train/dev splits).
- Build a single, consistent prompt format used identically across all four models: natural language question + serialized schema (table/column names, types, foreign keys) → target SQL. Consistency here is what makes the four-model comparison fair — any prompt-format drift between models invalidates the accuracy comparison.
- Decide on an evaluation protocol up front: Execution Match (EM) and/or Exact Match against gold SQL, on held-out dev splits from both datasets.
- Cap sequence lengths appropriately for T4 memory — long serialized schemas are the main driver of activation memory at training time, more so than the questions themselves.

## Phase 2 — Fine-tuning (Week 1-2)

Run each of the four in turn (not necessarily sequentially in wall-clock time if you want to interleave, but each needs its own clean run and logging):

| Model | Precision setup | Expected relative speed | Notes |
|---|---|---|---|
| BitNet b1.58 2B4T | LoRA on `AutoBitLinear` | Slowest per-step (no bf16 tensor-core accel on T4) | ~11.58GB/step baseline from Check 2 — budget accordingly with gradient accumulation if needed |
| Qwen2.5-3B 4-bit | QLoRA | Fastest, lowest memory | Lowest-risk run — do this one first to get a working baseline pipeline end-to-end quickly |
| Qwen2.5-3B 8-bit | QLoRA | Fast | |
| Qwen2.5-3B BF16 | LoRA on bf16 base | Moderate | Full fine-tune would overflow 32GB — LoRA keeps this apples-to-apples with the others |

**Recommended order:** Qwen 4-bit first (fastest feedback loop to catch data/prompt bugs cheaply), then 8-bit, then BF16, then BitNet last (most expensive per step, so you want your data pipeline already debugged before spending time on it).

**Keep identical across all four runs:** LoRA rank, alpha, dropout, learning rate, number of epochs, batch size (or effective batch size via gradient accumulation), and the exact same train/eval data splits. Log everything (loss curves, wall-clock time, peak memory per run) — you'll need these for the paper's methodology section regardless of what the final numbers show.

## Phase 3 — Benchmarking (Week 2-3)

This phase has **two different measurement pipelines** — a detail that must be handled correctly or the paper's central comparison is invalid:

- **BitNet:** convert the fine-tuned checkpoint to packed 1.58-bit GGUF format (same `setup_env.py` conversion step already verified working), then benchmark inference through `bitnet.cpp`/`llama-cli` — memory, latency, tokens/sec, using the same held-out prompts as the other models.
- **Qwen variants (4-bit/8-bit/bf16):** benchmark inference through standard `transformers` (or vLLM if you want production-realistic serving numbers) — same metrics, same prompts.

Metrics to capture for all four, same prompt set:
- **Accuracy:** EM/Exact Match on BIRD and Spider dev splits
- **Memory:** peak GPU memory during inference
- **Latency:** time-to-first-token and total generation time
- **Throughput:** tokens/sec (prompt processing and generation, separately — as seen in the BitNet baseline numbers)

## Phase 4 — Analysis & Writing (Week 3-4)

- Build the core results table (all four models x all four metrics x both datasets).
- Optional bonus figure (if time allows): a simple accuracy-vs-memory or accuracy-vs-latency scatter/tradeoff curve — this is the kind of single figure that gives reviewers an immediate "there's a real contribution here" read.
- Draft sections: Related Work (position against Struct-SQL and general BitNet/quantization literature), Methodology (LoRA setup, why standardized across all four), Results, Discussion (tradeoffs, BitNet's size-mismatch caveat, transformers-vs-bitnet.cpp measurement distinction), Conclusion.
- Internal review pass, then format to whichever venue's IEEE template you've selected.

## Phase 5 — Venue Submission (Week 5+, outside the major-project deadline)

- Search WikiCFP/EasyChair for a live regional IEEE conference (Scopus/EI-indexed, 4-8 week review cycle) with a submission window open in the following weeks.
- Cross-check Scopus indexing directly before committing to any candidate venue.
- Disclose the journal submission status in the conference paper's footnote/acknowledgments per the dual-submission handling discussed earlier.

---

## Timeline Summary

| Week | Focus |
|---|---|
| 0 (done) | Environment + pipeline verification — all checks passed |
| 1 | Dataset prep + Qwen2.5-3B 4-bit and 8-bit fine-tuning runs |
| 2 | Qwen2.5-3B BF16 + BitNet fine-tuning runs; begin benchmarking as each finishes |
| 3 | Complete benchmarking (both measurement pipelines); begin results analysis and writing |
| 4 | Finish draft, internal review, format for target venue — major-project deadline |
| 5-8+ | Identify live venue, submit |
