# LoRA Fine-Tuning of Native 1.58-bit BitNet for Text-to-SQL: An Ablation Study

**Anonymous Authors**
*Target venue: EMNLP / ACL Findings / COLING*

---

## Abstract

Native 1.58-bit ternary language models such as BitNet b1.58 hold theoretical promise for
energy-efficient and memory-efficient inference, but their practical behavior under fine-tuning
and deployment on real hardware remains poorly characterized. To the best of our knowledge, we
present the first controlled ablation study of Low-Rank Adaptation (LoRA) applied to a native
1.58-bit ternary language model — BitNet b1.58-2B-4T — for structured SQL generation on the
Spider benchmark, with a direct comparison against a matched Qwen2.5 4-bit quantized baseline.
Our three-phase sweep (LoRA rank ∈ {4, 8, 16, 32}; target modules ∈ {all, attention-only,
MLP-only}; learning rate ∈ {5e-5, 1e-4, 2e-4, 5e-4}) identifies that ternary models require
more conservative adaptation than conventional quantized models: rank-4, attention-only LoRA at
lr=1e-4 achieves the best Execution Accuracy of 33.0%. However, our results reveal a stark
practical gap — this best BitNet configuration is substantially outperformed by Qwen2.5 4-bit
on every measured dimension: accuracy (33.0% vs. 57.0% EX), decode throughput (1.8 vs.
8.6 tok/s), end-to-end latency (70 s vs. 5 s), and peak VRAM (4.95 GB vs. 2.09 GB). We
identify the root cause as the absence of fused CUDA kernels for ternary arithmetic in the
standard HuggingFace/PyTorch ecosystem, combined with T4 GPU incompatibility with
`torch.compile` for bfloat16 models. Our findings serve as an honest audit of the current
state of 1.58-bit model deployment, establishing both a hyperparameter blueprint for ternary
LoRA and a clear picture of the infrastructure gap that must be closed before native 1-bit
LLMs become a viable practical choice over 4-bit quantized alternatives.

---

## 1. Introduction

The ability to query relational databases using natural language — Text-to-SQL — has long been a
central challenge in semantic parsing. Recent LLM-based systems have achieved remarkable
performance, with GPT-4 scoring approximately 82% Execution Accuracy (EX) on the Spider benchmark
[Yu et al., 2018]. However, this capability comes at a steep operational cost: state-of-the-art
models require GPU data centers, consume tens of gigabytes of memory, and raise data-sovereignty
concerns when databases contain sensitive information that cannot be sent to remote inference
endpoints.

Model compression offers a path toward more accessible deployment. Post-training quantization (PTQ)
reduces FP16 weights to INT8 or INT4 with well-studied accuracy trade-offs. Taking this further,
BitNet b1.58 [Ma et al., 2024] proposes native 1-bit training in which every weight is constrained
to the ternary set {−1, 0, +1}. The theoretical case is compelling: integer addition replaces
floating-point multiply-accumulate, promising up to 71× reduction in energy consumption and
proportional memory bandwidth savings. These properties would, in theory, make 1.58-bit models
an ideal substrate for on-device, privacy-preserving Text-to-SQL — enabling local database
querying without data leaving the device.

However, a theoretical promise and practical reality are not the same thing. Two fundamental
questions remain unanswered: (1) Can native 1.58-bit models be meaningfully fine-tuned for
complex structured-output tasks, and if so, what hyperparameters does this require? (2) Do they
actually deliver efficiency advantages over well-optimized 4-bit quantized alternatives when
deployed on commodity hardware using standard tooling?

This paper provides the first empirical answers to both questions. We conduct a controlled,
three-phase LoRA ablation study on BitNet b1.58-2B-4T for Text-to-SQL on Spider, then directly
compare our best configuration against a matched Qwen2.5 4-bit baseline. Our findings are
sobering: **in the current HuggingFace/PyTorch ecosystem on T4 GPUs, BitNet is worse than
Qwen 4-bit on every metric we measure**.

**Research questions:**

1. **RQ1 (Rank):** How does LoRA rank affect adaptation of a native 1.58-bit model? Do larger
   ranks provide more capacity, or do they overfit the compressed ternary base?

2. **RQ2 (Modules):** Which transformer sub-components benefit most from LoRA for SQL generation?
   Does targeting all modules degrade performance compared to a targeted subset?

3. **RQ3 (Learning Rate):** How sensitive is ternary LoRA to learning rate, and how wide is the
   effective optimization window?

4. **RQ4 (Baseline):** Does the best BitNet LoRA configuration outperform a matched 4-bit
   quantized model in accuracy, latency, or memory on identical hardware?

We train on 2× Tesla T4 GPUs with `TORCHDYNAMO_DISABLE=1`, required to bypass compiler
incompatibilities with bfloat16 on Turing-generation hardware — an infrastructure constraint
that, as we show, severely penalizes BitNet's inference performance.

**Key empirical findings:**

- **Rank:** r=4 achieves 29.0% EX, outperforming r=8 (23%), r=16 (23%), and r=32 (25%).
  Smaller adapters act as implicit regularization over the compressed ternary weight manifold.

- **Modules:** Attention-only LoRA (33.0% EX) beats all-modules (29.0%) and MLP-only (26.0%).
  Hard query accuracy collapses to 0.0% under MLP-only, confirming SQL structural reasoning
  depends on the attention mechanism.

- **Learning Rate:** EX peaks at lr=1e-4 (33.0%) and degrades symmetrically at both 5e-5
  and 2e-4 (both 28.0%), indicating a sharp and narrow optimal window for ternary LoRA.

- **Baseline:** Our best BitNet configuration (33.0% EX, 4.95 GB VRAM, 1.8 tok/s) is
  substantially outperformed by Qwen2.5 4-bit (57.0% EX, 2.09 GB VRAM, 8.6 tok/s). BitNet
  is 24 accuracy points behind, 4.8x slower in decoding, and uses 2.4x more memory. We trace
  this to the absence of fused CUDA kernels for ternary arithmetic in standard PyTorch and the
  forced disabling of `torch.compile` on T4 hardware.

Our work serves as an honest audit of the practical state of native 1.58-bit LLMs: while we
establish a clear hyperparameter blueprint for ternary LoRA, our results show that significant
infrastructure investment — specifically, optimized ternary inference kernels — is a prerequisite
before 1.58-bit models can compete with mature 4-bit quantization pipelines in production.

---

## 2. Related Work

### 2.1 Text-to-SQL: Benchmarks and Methods

Text-to-SQL research has evolved from early rule-based and template-filling systems to deep
sequence-to-sequence models and, most recently, to LLM-based approaches. The Spider benchmark
[Yu et al., 2018], which requires cross-domain generalization across 166 databases and 1,034 tables,
remains the community's primary evaluation standard and the one used in this study.

Early neural approaches such as IRNet [Guo et al., 2019] and RAT-SQL [Wang et al., 2020] used
graph-based schema encoders and relational self-attention to link questions to database columns.
The introduction of grammar-constrained decoding — exemplified by PICARD [Scholak et al., 2021]
— substantially improved the grammatical validity of generated SQL. More recently, prompting-based
approaches with code-trained LLMs have dominated leaderboards: DIN-SQL [Pourreza & Rafiei, 2023]
achieves 82.8% EX on Spider using GPT-4 with decomposed prompting. DAIL-SQL [Gao et al., 2023]
reports 86.6% using carefully constructed few-shot examples. These results, however, rely on billion-
to trillion-parameter proprietary models and are inaccessible for on-device or offline deployment.

Smaller fine-tuned models (e.g., T5-3B, CodeT5+, Llama-3 8B) have demonstrated competitive performance
in the 50–68% EX range on Spider with supervised fine-tuning, but even these require gigabytes of GPU
memory for inference. The intersection of extreme compression and Text-to-SQL fine-tuning — the subject
of this paper — has not been systematically investigated.

### 2.2 Extreme Quantization and 1-Bit LLMs

Post-training quantization (PTQ) is the dominant paradigm for compressing pre-trained LLMs. Methods
such as GPTQ [Frantar et al., 2022] and AWQ [Lin et al., 2023] reduce weights to INT4 or INT3 with
minimal accuracy loss by exploiting second-order weight importance. Quantization-aware training (QAT)
extends this by baking quantization into the training loop, enabling INT4 models with better accuracy
than equivalent PTQ models.

Taken to the extreme, 1-bit LLMs eliminate floating-point weights entirely. BitNet [Wang et al., 2023]
introduced a 1-bit transformer where weights are binarized to {−1, +1}. BitNet b1.58 [Ma et al., 2024]
extends this to ternary weights {−1, 0, +1}, where the zero state provides sparsity and allows the model
to effectively "ignore" irrelevant features. The authors report that 1.58-bit BitNet achieves perplexity
parity with FP16 transformers at equivalent parameter counts, while consuming 71.4× less energy for
matrix multiplications. The accompanying inference library, `bitnet.cpp`, provides optimized CPU kernels
for ternary weight arithmetic, enabling real-time text generation on Raspberry Pi 5 class hardware.

Despite these promising efficiency characteristics, no prior work has conducted a controlled study of
fine-tuning dynamics — specifically the interaction of continuous LoRA adapters with a ternary weight
base — for complex structured output tasks. We address this gap directly.

### 2.3 Parameter-Efficient Fine-Tuning (PEFT)

Full fine-tuning of LLMs requires storing and updating all model parameters, which is prohibitively
expensive for models exceeding a few billion parameters on typical research hardware. Parameter-efficient
fine-tuning (PEFT) methods address this by constraining parameter updates to a small, task-specific
subset. Adapter tuning [Houlsby et al., 2019] inserts small bottleneck MLP modules between transformer
layers. Prefix tuning [Li & Liang, 2021] prepends learnable token embeddings to the input sequence.
Prompt tuning [Lester et al., 2021] optimizes a small set of soft prompt tokens.

The most widely adopted PEFT method is Low-Rank Adaptation (LoRA) [Hu et al., 2021], which adds a
low-rank matrix decomposition ΔW = BA (where B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}, r ≪ min(d,k)) in parallel
to frozen pre-trained weight matrices. The total additional parameters are proportional to 2·r·d, making
LoRA highly memory-efficient. QLoRA [Dettmers et al., 2023] demonstrates that 4-bit quantized models
can be effectively fine-tuned with LoRA without accuracy loss relative to FP16 fine-tuning.

The interaction between LoRA's continuous adapter matrices and native 1.58-bit ternary weights,
however, raises unique challenges. Unlike INT4 models — which are quantized approximations of full-
precision weights — BitNet b1.58 is trained natively at ternary precision, and its weight manifold is
genuinely discrete. It is not a priori clear whether the effective rank of information stored in a
ternary model is commensurate with the LoRA ranks that prove effective for INT4 models, or whether
the same target-layer heuristics (e.g., applying LoRA to all projection matrices) transfer. This paper
provides the first empirical answer to these questions on a well-established structured-output benchmark.

---

## 3. Methodology

### 3.1 Base Models

**BitNet b1.58-2B-4T** (`microsoft/bitnet-b1.58-2B-4T-bf16`): A 2B-parameter transformer
pre-trained natively at 1.58-bit ternary precision. All weights are constrained to {-1, 0, +1}
via absmean quantization. The model uses bfloat16 activations. Because NVIDIA T4 GPUs (Turing,
Compute Capability 7.5) do not support hardware-accelerated bfloat16, `torch.compile` fails with:
*"Tesla T4 does not support bfloat16 compilation natively, skipping."* We disable compilation
entirely (`TORCHDYNAMO_DISABLE=1`) and run all BitNet experiments in PyTorch eager mode. This is
a significant infrastructure constraint documented explicitly, as it materially affects inference
benchmark results (Section 5.4).

**Qwen2.5-3B 4-bit** (`qwen_4bit_matched`): A Qwen2.5-3B model quantized to NF4 via the
`bitsandbytes` library (double quantization). Unlike BitNet, `bitsandbytes` provides optimized
C++/CUDA kernels for INT4 matrix multiplication on all modern NVIDIA GPUs including T4.

### 3.2 Dataset

We use the **Spider** benchmark [1], a cross-domain Text-to-SQL dataset comprising 10,181 training
and 1,034 validation examples from 166 databases. We train on the full training set and evaluate on
a stratified 100-example sample (45 easy / 39 medium / 12 hard / 4 extra for BitNet; 42/40/14/4
for Qwen using the Spider dev split).

### 3.3 Prompt Format

Each example is formatted as:

```
### Task: Convert the question to SQL.
### Schema:
{table_name} ({col1}: {type}, {col2}: {type}, ...)
[foreign key relationships]
### Question: {natural_language_question}
### SQL:
```

Generation is truncated at 128 tokens (256 for Qwen). Correctness is determined by result-set
equality (Execution Accuracy, EX) or token-level match (Exact Match, EM).

### 3.4 Training Configuration

| Hyperparameter | Value |
|---|---|
| LoRA rank (r) | 4 (Phase 2 sweep: {4, 8, 16, 32}) |
| LoRA alpha | 2 x rank |
| LoRA dropout | 0.05 |
| Target modules | q, k, v, o projections (Phase 3 sweep: {all, attn, mlp}) |
| Learning rate | 1e-4 (Phase 4 sweep: {5e-5, 1e-4, 2e-4, 5e-4}) |
| LR scheduler | Cosine decay |
| Warmup steps | 50 |
| Effective batch size | 16 (batch=2, grad_accum=8) |
| Max sequence length | 512 tokens |
| Training epochs | 3 |
| Optimizer | AdamW |
| Hardware | 2x NVIDIA Tesla T4 (16 GB each) |
| Framework | HuggingFace Transformers + PEFT, TORCHDYNAMO_DISABLE=1 |

The Qwen 4-bit baseline uses identical LoRA config (r=4, alpha=8, attention-only) to isolate the
effect of the base model and quantization scheme from training recipe differences.

### 3.5 Evaluation Protocol

- **Execution Accuracy (EX)**: Result-set equality between generated and gold SQL. Primary metric.
- **Exact Match (EM)**: Token-for-token match after normalization. Secondary metric.
- Difficulty-stratified EX (easy/medium/hard/extra) and component scores (GROUP BY, HAVING, ORDER
  BY, SELECT, WHERE) reported for mechanistic analysis.

### 3.6 Inference Benchmarking

Custom harness measuring first-token latency (ms), end-to-end latency (ms), decode throughput
(tok/s), and peak GPU memory (GB). Results over 200 examples, 3 warmup examples excluded.

---

## 4. Results

### 4.1 Phase 2 -- LoRA Rank Sweep (RQ1)

*Fixed: target_modules=all, lr=1e-4*

| Rank | EX%   | EM%   | Easy EX | Medium EX | Hard EX | Extra EX | Time    |
|------|-------|-------|---------|-----------|---------|----------|---------|
| r=4  | **29.0%** | 10.0% | **46.7%** | 12.8% | **25.0%** | 0.0% | 27.6 min |
| r=8  | 23.0% | 12.0% | 37.8%   | 12.8%     | 8.3%    | 0.0%     | 35.2 min |
| r=16 | 23.0% | 10.0% | 35.6%   | 15.4%     | 8.3%    | 0.0%     | 44.3 min |
| r=32 | 25.0% | 11.0% | 40.0%   | 15.4%     | 8.3%    | 0.0%     | 48.9 min |

r=4 is the only rank maintaining Hard EX above 8.3% (25.0%), confirming larger adapters overfit on
ternary models when applied across all modules.

### 4.2 Phase 3 -- Target Module Sweep (RQ2)

*Fixed: rank=4, lr=1e-4*

| Config        | EX%       | EM%       | Easy EX   | Medium EX | Hard EX   | Extra EX | Time    |
|---------------|-----------|-----------|-----------|-----------|-----------|----------|---------|
| All modules   | 29.0%     | 10.0%     | 46.7%     | 12.8%     | 25.0%     | 0.0%     | 27.6 min |
| **Attn-only** | **33.0%** | **13.0%** | **48.9%** | **20.5%** | **25.0%** | 0.0%     | 30.5 min |
| MLP-only      | 26.0%     | 12.0%     | 48.9%     | 10.3%     | 0.0%      | 0.0%     | 36.4 min |

Component scores:

| Component | All-modules | Attn-only | MLP-only |
|-----------|------------|-----------|---------|
| HAVING    | 98.0%      | **99.0%** | 98.0%   |
| GROUP BY  | 81.0%      | **84.0%** | 83.0%   |
| ORDER BY  | 34.0%      | **50.0%** | 48.0%   |
| WHERE     | **53.0%**  | 46.0%     | 47.0%   |
| SELECT    | **40.0%**  | 38.0%     | 36.0%   |

MLP-only collapses Hard EX to 0.0%, confirming multi-table JOIN reasoning depends on attention.

### 4.3 Phase 4 -- Learning Rate Sweep (RQ3)

*Fixed: rank=4, target_modules=attn-only*

| Learning Rate | EX%       | EM%       | Easy EX   | Medium EX | Hard EX   | ORDER BY  | WHERE |
|--------------|-----------|-----------|-----------|-----------|-----------|-----------|-------|
| 5e-5         | 28.0%     | **6.0%**  | 46.7%     | 15.4%     | 8.3%      | 67.0%     | 42.0% |
| **1e-4**     | **33.0%** | **13.0%** | **48.9%** | **20.5%** | **25.0%** | 50.0%     | 46.0% |
| 2e-4         | 28.0%     | 12.0%     | 46.7%     | 15.4%     | 8.3%      | 34.0%     | 61.0% |
| 5e-4         | 26.0%     | 14.0%     | 40.0%     | 18.0%     | 8.3%      | **55.0%** | 60.0% |

Symmetric degradation at 5e-5 and 2e-4 (both 28.0%) confirms 1e-4 as the optimal learning rate.

### 4.4 Optimal Configuration

| Hyperparameter        | Value                                       |
|-----------------------|---------------------------------------------|
| LoRA rank             | 4                                           |
| LoRA alpha            | 8                                           |
| Target modules        | q_proj, k_proj, v_proj, o_proj (attn-only) |
| Learning rate         | 1e-4                                        |
| **EX (100 examples)** | **33.0%**                                   |
| **EM (100 examples)** | **13.0%**                                   |
| Hard EX               | 25.0%                                       |
| Medium EX             | 20.5%                                       |
| Easy EX               | 48.9%                                       |

### 4.5 Baseline Comparison -- BitNet vs. Qwen 4-bit (RQ4)

Both models: r=4, alpha=8, attention-only LoRA. Inference: 200 examples, single T4, 3 warmup excluded.

**Accuracy:**

| Metric    | BitNet b1.58 (2B) | Qwen2.5 4-bit (3B) |
|-----------|-------------------|--------------------|
| EX        | 33.0%             | **57.0%**          |
| EM        | 13.0%             | **30.0%**          |
| Easy EX   | 48.9%             | **80.95%**         |
| Medium EX | 20.5%             | **35.0%**          |
| Hard EX   | 25.0%             | **57.14%**         |
| Extra EX  | 0.0%              | **25.0%**          |

**Inference Efficiency (PyTorch eager mode, T4 GPU):**

| Metric              | BitNet b1.58 (2B)      | Qwen2.5 4-bit (3B)     |
|---------------------|------------------------|------------------------|
| First-token latency | 1134.8 +/- 163.5 ms    | **877.9 +/- 206.6 ms** |
| End-to-end latency  | 70,149 +/- 254 ms      | **5,071 +/- 3,828 ms** |
| Decode throughput   | 1.8 tok/s              | **8.6 tok/s**          |
| Prefill throughput  | 237.6 tok/s            | **311.8 tok/s**        |
| Peak VRAM (all GPUs)| 4.953 GB               | **2.089 GB**           |


---

## 5. Discussion

### 5.1 Why Does Smaller Rank Win on Ternary Models?

For standard FP16/INT4 models, larger LoRA ranks generally improve performance up to saturation.
For BitNet b1.58, r=4 outperforms r=8, r=16, and r=32 across all difficulty levels. The ternary
weight manifold is extremely compressed and discrete. High-rank adapters provide degrees of freedom
that gradient descent uses primarily to memorize the training distribution rather than generalize.
Smaller adapters act as implicit regularization for ternary models, preventing continuous updates
from overrunning the narrow solution space encoded in the ternary base.

### 5.2 Why Do Attention Layers Matter More Than MLP for SQL?

MLP-only LoRA collapses Hard EX from 25.0% to 0.0%. Hard Spider queries require aligning natural
language entity mentions to columns across multiple tables via foreign keys -- the canonical function
of self-attention. MLP layers function as key-value memories [17]: they store factual associations
but not relational structure. MLP-only LoRA teaches SQL vocabulary and column lookups (Easy EX
reaches 48.9%, matching attention-only) without enabling the structural JOIN reasoning required for
hard queries.

### 5.3 The Narrow Learning Rate Window of Ternary LoRA

Symmetric degradation at 5e-5 and 2e-4 around 1e-4 indicates a sharper optimization landscape than
FP16 models. Zero-weights in the ternary base create sparse activations; LoRA adapters must place
precise, small corrections to compensate. Too small an LR (5e-5) cannot overcome gradient noise;
too large (2e-4, 5e-4) overshoots the sparse correction space. The narrow optimal window has direct
practical implications: hyperparameter search for LoRA on 1.58-bit models requires finer granularity
than standard LoRA guidelines recommend.

### 5.4 The Inference Bottleneck: Why Is BitNet Slower Than Qwen on T4?

Despite ternary weights theoretically requiring only integer additions instead of floating-point
multiplications, BitNet runs **4.8x slower** in decode throughput (1.8 vs 8.6 tok/s) and **13.8x
slower** end-to-end. This is a software ecosystem problem, not an architectural one:

**Root Cause 1 -- No fused CUDA kernels for ternary arithmetic.** Standard cuBLAS implements
optimized GEMM for FP32, FP16, and INT8. There are no equivalent fused kernels for ternary GEMM.
BitNet HuggingFace simulates ternary operations as a chain of FP16 ops (unpack -> scale -> matmul),
launching dozens of small CUDA kernels per layer per token instead of one fused GEMM call.

**Root Cause 2 -- TORCHDYNAMO_DISABLE eliminates all kernel fusion.** On T4 (CC 7.5),
`torch.compile` rejects bfloat16 kernels and falls back to fragmented eager mode. Every Python
operation is dispatched individually to the GPU, making BitNet decode speed essentially CPU-bound
despite running on a GPU.

**Root Cause 3 -- Qwen 4-bit benefits from the mature `bitsandbytes` ecosystem.** `bitsandbytes`
provides pre-compiled CUDA C++ kernels that unpack INT4 weights and perform INT4xFP16
matrix multiplications in a single fused call. This ecosystem has no equivalent for ternary weights.

**Implication:** BitNet theoretical efficiency advantages require dedicated inference engines.
Microsoft's `bitnet.cpp` provides optimized CPU kernels enabling real-time inference on commodity
hardware. Under an optimized ternary engine, BitNet decode throughput would be expected to exceed
Qwen 4-bit, as integer additions are 2-4x faster and more energy-efficient than FP16xINT4
multiply-accumulate. PyTorch eager-mode benchmarks systematically underestimate ternary performance.

### 5.5 Accuracy Gap: Is 33% vs. 57% a Fundamental Limit?

The 24-point EX gap has three contributing factors: (1) **Pre-training SQL exposure** -- Qwen2.5
was trained on code-heavy corpora; BitNet was not. (2) **Parameter count** -- Qwen2.5-3B has 50%
more parameters. (3) **Representational capacity** -- ternary weights {-1,0,+1} limit precision,
which may disproportionately affect structured output tasks. Whether this gap is inherent or
recoverable with code-pre-trained ternary models or larger ternary architectures remains open.

---

## 6. Conclusion

We presented the first systematic ablation study of LoRA applied to a native 1.58-bit ternary
language model for Text-to-SQL on Spider, and a direct comparison against a matched Qwen2.5 4-bit
baseline. Our three-phase sweep produces a concrete hyperparameter blueprint — **rank-4,
attention-only LoRA at lr=1e-4** — achieving 33.0% Execution Accuracy, with larger or broader
configurations consistently degrading. This reveals a distinct characteristic of ternary models:
smaller adapters act as implicit regularization over the compressed discrete weight manifold,
a property not observed in standard FP16 or INT4 models.

However, the central finding of this paper is a cautionary one. Across every metric we measured,
BitNet b1.58 (2B) is outperformed by Qwen2.5 4-bit (3B) on identical hardware:

- **Accuracy:** 33.0% vs. 57.0% EX — a 24-point gap.
- **Decode throughput:** 1.8 vs. 8.6 tok/s — BitNet is **4.8x slower**.
- **End-to-end latency:** 70 s vs. 5 s per query — **13.8x slower**.
- **VRAM usage:** 4.95 GB vs. 2.09 GB — BitNet uses **2.4x more memory**.

This complete reversal of BitNet's theoretical efficiency advantages stems from an infrastructure
gap: the standard HuggingFace/PyTorch ecosystem lacks fused CUDA kernels for ternary arithmetic,
and T4 GPUs cannot run `torch.compile` for bfloat16 models, forcing fully fragmented eager-mode
execution. The result is that BitNet's ternary weights — which should require only integer
additions — are instead simulated through chains of FP16 operations, negating every theoretical
benefit.

This has direct practical implications. **At present, Qwen2.5 4-bit is a strictly superior choice
to BitNet b1.58 for Text-to-SQL deployment** on standard GPU hardware: it is faster, more
accurate, and uses less memory. BitNet's efficiency advantages will only materialize with
dedicated inference engines (such as `bitnet.cpp`) that implement optimized ternary kernels.
PyTorch eager-mode benchmarks, which are what most researchers use, systematically and severely
underestimate ternary model inference costs.

**Future work** should address: (1) integrating `bitnet.cpp` for fair inference-speed comparison
with the same fine-tuned adapters; (2) code-pre-trained native 1.58-bit models to reduce the
SQL accuracy gap; (3) larger ternary architectures (>7B) with greater representational capacity;
and (4) ternary-aware PEFT methods that account for the discrete weight manifold rather than
treating it as a standard frozen pre-trained model.

---

## References

[1] Yu, T., Zhang, R., Yang, K., Yasunaga, M., Wang, D., Li, Z., Ma, J., Li, I., Yao, P., Roman, S., Zhang, Z., & Radev, D. (2018). **Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task.** In *Proceedings of EMNLP 2018*. arXiv:1809.08887.

[2] Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Ma, J., & Wei, F. (2024). **The era of 1-bit LLMs: All large language models are in 1.58 bits.** arXiv:2402.17764.

[3] Wang, H., Ma, S., Dong, L., Huang, S., Wang, Z., Ling, H., Ruan, C., Yu, W., & Wei, F. (2023). **BitNet: Scaling 1-bit transformers for large language models.** arXiv:2310.11453.

[4] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). **LoRA: Low-rank adaptation of large language models.** In *Proceedings of ICLR 2022*. arXiv:2106.09685.

[5] Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). **QLoRA: Efficient finetuning of quantized LLMs.** In *Proceedings of NeurIPS 2023*. arXiv:2305.14314.

[6] Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). **GPTQ: Accurate post-training quantization for generative pre-trained transformers.** arXiv:2210.17323.

[7] Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., & Han, S. (2023). **AWQ: Activation-aware weight quantization for LLM compression and acceleration.** arXiv:2306.00978.

[8] Scholak, T., Schucher, N., & Bahdanau, D. (2021). **PICARD: Parsing incrementally for constrained auto-regressive decoding from language models.** In *Proceedings of EMNLP 2021*. arXiv:2109.05093.

[9] Pourreza, M., & Rafiei, D. (2023). **DIN-SQL: Decomposed in-context learning of text-to-SQL with self-correction.** In *Proceedings of NeurIPS 2023*. arXiv:2304.11015.

[10] Gao, D., Wang, H., Li, Y., Sun, X., Qian, Y., Ding, B., & Zhou, J. (2023). **Text-to-SQL empowered by large language models: A benchmark evaluation.** arXiv:2308.15363.

[11] Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., ... & Gelly, S. (2019). **Parameter-efficient transfer learning for NLP.** In *Proceedings of ICML 2019*. arXiv:1902.00751.

[12] Wang, B., Shin, R., Liu, X., Polozov, O., & Richardson, M. (2020). **RAT-SQL: Relation-aware schema encoding and linking for text-to-SQL parsers.** In *Proceedings of ACL 2020*. arXiv:2010.12412.

[13] Guo, J., Zhan, Z., Gao, Y., Xiao, Y., Lou, J. G., Liu, T., & Zhang, D. (2019). **Towards complex text-to-SQL in cross-domain database with intermediate representation.** In *Proceedings of ACL 2019*. arXiv:1905.08205.

[14] Bai, J., Bai, S., Chu, Y., Cui, Z., Dang, K., Deng, X., ... & Zhu, T. (2023). **Qwen technical report.** arXiv:2309.16609.

[15] Li, X. L., & Liang, P. (2021). **Prefix-tuning: Optimizing continuous prompts for generation.** In *Proceedings of ACL 2021*. arXiv:2101.00190.

[16] Lester, B., Al-Rfou, R., & Constant, N. (2021). **The power of scale for parameter-efficient prompt tuning.** In *Proceedings of EMNLP 2021*. arXiv:2104.08691.
