# Project Guide & Technical Glossary
## LoRA Fine-Tuning of 1.58-bit Ternary LLMs (BitNet) on Text-to-SQL (Spider)

---

## 1. Project Overview & Executive Summary

### What is this project?
This project is an empirical research study investigating how **Parameter-Efficient Fine-Tuning (PEFT)** via **Low-Rank Adaptation (LoRA)** behaves when applied to a **native 1.58-bit ternary Large Language Model** (`microsoft/bitnet-b1.58-2B-4T-bf16`) on a structured reasoning task: **Text-to-SQL translation** using the industry-standard **Spider benchmark**.

### What problem does it solve?
Standard Large Language Models (LLMs) store weights in 16-bit floating point (`float16` or `bfloat16`) or 32-bit floating point (`float32`). While highly expressive, they require massive GPU memory (VRAM) and compute power. Quantized models (like 4-bit or 8-bit) compress models post-training, but native ternary architectures like **BitNet b1.58** train models where weights take only three discrete states: $\{-1, 0, +1\}$. 

In theory, ternary models eliminate floating-point multiplications entirely (turning matrix multiplication into simple additions and subtractions), dramatically slashing energy and latency. 

However, two critical research questions remained unanswered prior to this study:
1. **Can high-precision continuous adapters (LoRA) effectively steer discrete, heavily quantized ternary weights on complex relational database reasoning?**
2. **Does the theoretical hardware efficiency of 1.58-bit models translate to real-world deployment gains on standard commodity GPUs (e.g., NVIDIA Tesla T4) compared to mature 4-bit models (e.g., Qwen2.5-3B 4-bit)?**

### What are the core findings?
1. **LoRA Successfully Adapts Ternary Models**: Applying LoRA to BitNet b1.58 improves zero-shot Spider Text-to-SQL execution accuracy from ~5–10% to **33.0%**.
2. **Lower Rank is Better ($r=4$)**: Unlike standard 16-bit models where higher rank ($r=16, 32$) often yields higher capacity, BitNet achieves its peak performance at $r=4$. High ranks cause overfitting because the ternary base representations are already low-dimensional and discrete.
3. **Attention Projections Dominate**: Adapting only attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) beats adapting all modules (33% vs. 29% Execution Accuracy). Attention is essential for cross-table token alignment and SQL `JOIN` reasoning. In contrast, adapting only MLP layers collapses Hard query accuracy from 25% to 0%.
4. **Sharp Learning Rate Sensitivity**: $1\times 10^{-4}$ is the optimal learning rate. Moving to $5\times 10^{-5}$ or $2\times 10^{-4}$ results in a symmetric drop to 28% EX.
5. **The Software & Kernel Reality Gap**: While theoretically faster, BitNet on commodity GPUs (2x Tesla T4) achieves only **1.8 tokens/sec** and consumes **4.95 GB VRAM** in PyTorch eager mode. In contrast, **Qwen2.5-3B 4-bit** achieves **8.6 tokens/sec**, uses **2.09 GB VRAM**, and reaches **57.0% Execution Accuracy**. The gap exists because standard deep learning frameworks lack native, fused CUDA kernels for ternary matrix arithmetic, requiring unoptimized fallbacks that erase BitNet's theoretical advantages in current production settings.

---

## 2. Core Concepts & Technical Glossary

### 2.1 Quantization & Number Representations

#### Floating-Point Representation (FP32, FP16, BF16)
- **FP32 (Standard 32-bit Float)**: Uses 1 sign bit, 8 exponent bits, and 23 mantissa bits. High precision, high dynamic range, but memory heavy (4 bytes per parameter).
- **FP16 (Half Precision 16-bit)**: Uses 1 sign bit, 5 exponent bits, and 10 mantissa bits. Cuts memory in half (2 bytes per parameter), but has a small dynamic range (prone to underflow/overflow if gradients or activations become very large or small).
- **BF16 (Brain Floating Point 16-bit)**: Developed by Google Brain. Uses 1 sign bit, 8 exponent bits (same as FP32!), and 7 mantissa bits. Sacrifices some decimal precision to keep the wide dynamic range of FP32. This prevents gradient underflows/overflows during training and fine-tuning.

#### 4-Bit Quantization (NF4 & bitsandbytes)
- **NF4 (NormalFloat4)**: An information-theoretically optimal quantile quantization scheme for normally distributed weights (used in QLoRA).
- **`bitsandbytes`**: A specialized C++/CUDA library that executes 4-bit matrix multiplications directly on GPU tensor cores by dequantizing on the fly using highly optimized fused CUDA kernels.

#### 1.58-Bit Ternary Weights ($\{-1, 0, +1\}$)
- **Why is it called "1.58 bits"?** A single binary bit can store $2^1 = 2$ states (`0` and `1`). A ternary value can store 3 states: $\{-1, 0, +1\}$. The information capacity in bits is:
  $$\log_2(3) \approx 1.58496 \text{ bits}$$
- **The Core Advantage**: In standard matrix multiplication, calculating $Y = W \cdot X$ requires Multiply-Accumulate (MAC) operations:
  $$y_i = \sum_{j} W_{ij} \times x_j$$
  When $W_{ij} \in \{-1, 0, +1\}$, multiplication is eliminated:
  - If $W_{ij} = +1$, add $x_j$.
  - If $W_{ij} = -1$, subtract $x_j$.
  - If $W_{ij} = 0$, skip $x_j$.
  This replaces costly floating-point multipliers with simple integer adders, drastically cutting silicon area and energy consumption.

#### BitNet b1.58 (`microsoft/bitnet-b1.58-2B-4T-bf16`)
- A 2.4-billion parameter language model trained from scratch by Microsoft Research with native ternary weights across 4 trillion tokens.
- In Hugging Face, the model's ternary weights are stored using a `bfloat16` container with `AutoBitLinear` layers to emulate ternary arithmetic during forward passes.

---

### 2.2 Fine-Tuning & Parameter-Efficient Adaptation (PEFT)

#### Full Fine-Tuning vs. PEFT
- **Full Fine-Tuning**: Modifies all 2.4 billion parameters during backpropagation. Requires saving optimizer states (e.g., AdamW needs 8 bytes per parameter), gradients, and activations, demanding tens of gigabytes of VRAM. Furthermore, it alters the base ternary weights, destroying their pristine $\{-1, 0, +1\}$ structure.
- **PEFT (Parameter-Efficient Fine-Tuning)**: Keeps 100% of the base model weights **frozen** (untouched) and trains only a tiny fraction (< 1%) of auxiliary parameters.

#### LoRA (Low-Rank Adaptation)
- **The Hypothesis**: Weight updates $\Delta W$ during domain adaptation have a low "intrinsic rank" (i.e., the useful changes live in a much lower-dimensional subspace than the full matrix).
- **The Mechanism**: Given a frozen weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA decomposes the update $\Delta W$ into two low-rank matrices:
  $$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
  where:
  - $A \in \mathbb{R}^{r \times k}$ is initialized with Gaussian random noise.
  - $B \in \mathbb{R}^{d \times r}$ is initialized to all zeros (ensuring $\Delta W = 0$ at the start of training, so model behavior starts identical to the base model).
  - $r \ll \min(d, k)$ is the **Rank**.

```
Input x
  │
  ├───► [ Frozen Base Weights W_0 (1.58-bit) ] ───► W_0(x)
  │                                                   │
  └───► [ Matrix A (d -> r) ]                         │
              │                                       ▼
        [ Matrix B (r -> k) ] ───► scale (α/r) ───► ( + ) ───► Output y
```

#### LoRA Rank ($r$)
- The inner dimension of matrices $A$ and $B$.
- **High Rank ($r=16, 32$)**: Higher parameter capacity; can represent more complex transformations, but risks overfitting on small or specialized datasets.
- **Low Rank ($r=4, 8$)**: Acts as an **implicit regularizer**. In this project, $r=4$ won because BitNet's discrete ternary weights represent a compressed manifold; larger ranks overfitted to training prompts and degraded generalization.

#### LoRA Alpha ($\alpha$) and Scaling Factor ($\frac{\alpha}{r}$)
- $\alpha$ is a constant scaling hyperparameter.
- The actual adapter output is scaled by $\frac{\alpha}{r}$.
- When you vary $r$, keeping $\alpha = 2 \times r$ (or fixing $\alpha$) controls how aggressively the adapter updates modify the base layer activations.

---

### 2.3 Transformer Architecture & Target Modules

A decoder-only transformer block consists of two primary sub-layers:

#### 1. Multi-Head Self-Attention (MHSA)
- **Purpose**: Computes token-to-token contextual relationships across the entire sequence.
- **Target Modules**:
  - `q_proj` (Query Projection): What a token is searching for.
  - `k_proj` (Key Projection): What features a token possesses to be searched.
  - `v_proj` (Value Projection): The information content transferred when Query and Key match.
  - `o_proj` (Output Projection): Projects the combined multi-head attention back to the residual stream.
- **Role in SQL**: Attention computes **relational schema alignment**. For example, matching the question phrase *"which customers bought shoes"* to the database table `Customers` and joining it to `Orders` on `customer_id`.

#### 2. Feed-Forward Network / Multi-Layer Perceptron (MLP)
- **Purpose**: Acts as a key-value associative memory, processing tokens individually to retrieve factual knowledge and syntactic rules.
- **Target Modules (SwiGLU Architecture)**:
  - `gate_proj`: Selects/filters activation pathways.
  - `up_proj`: Expands the feature dimension (usually by $\approx 2.7\times$).
  - `down_proj`: Projects back down to hidden dimension.
- **Role in SQL**: Handles local token classification, condition filters (`WHERE age > 25`), and basic syntactic clauses.

#### Module Sweep Configurations in this Project:
- **All-Modules**: LoRA placed on all 7 projections (`q, k, v, o, gate, up, down`). Result: 29.0% EX.
- **Attn-Only**: LoRA placed only on attention (`q, k, v, o`). Result: **33.0% EX (Winner)**.
- **MLP-Only**: LoRA placed only on feedforward (`gate, up, down`). Result: 26.0% EX (Hard query accuracy collapsed to 0%).

---

### 2.4 The Task & Evaluation Benchmark

#### Text-to-SQL
The automated translation of natural language queries into syntactically valid and semantically correct SQL queries executable over relational databases (e.g., SQLite).

#### Spider Benchmark
- Created by Yale University, Spider is the standard cross-domain Text-to-SQL benchmark.
- **Key Characteristics**:
  - 10,181 natural language question/SQL pairs.
  - 166 multi-table databases across different domains (flight bookings, colleges, hospitals, sports).
  - **Cross-Domain Evaluation**: Databases in the validation split **do not appear** in the training set. The model must generalize zero-shot to entirely unseen database schemas.

#### Query Difficulty Tiers
Spider categorizes queries into four structural complexity levels based on SQL constructs:
- **Easy**: Single table, basic `SELECT ... WHERE ...`.
- **Medium**: Single table with aggregations (`COUNT`, `AVG`), `GROUP BY`, `ORDER BY`, or simple 2-table `JOIN`.
- **Hard**: Multi-table `JOIN` operations across 3+ tables, `GROUP BY ... HAVING`, subqueries.
- **Extra Hard**: Set operations (`UNION`, `INTERSECT`, `EXCEPT`), nested subqueries, complex conditional aggregations.

#### Evaluation Metrics: EX vs. EM

| Metric | Full Name | How it works | Why it matters |
|---|---|---|---|
| **EX** | **Execution Accuracy** | The predicted SQL is executed against the SQLite database. The resulting table/record set is compared to the result set produced by executing the gold standard SQL. | **The true gold standard**. A query written with different aliases, column orders, or formatting is marked 100% correct if it produces the correct data. |
| **EM** | **Exact Match** | Compares the Abstract Syntax Tree (AST) or token sequence of the predicted SQL directly to the gold reference SQL. | **Very strict and brittle**. If the gold query writes `WHERE age > 18 AND status = 'active'` and the model predicts `WHERE status = 'active' AND age > 18`, EM fails (0%) even though both queries are identical in execution. |

#### Component Matching
Evaluates whether specific SQL clauses are accurately generated:
- `SELECT`: Column selection and aggregation functions.
- `WHERE`: Filter conditions and predicate logic.
- `GROUP BY`: Grouping expressions.
- `HAVING`: Filter conditions applied to aggregated groups.
- `ORDER BY`: Sorting order (`ASC`, `DESC`) and limit constraints.

---

### 2.5 Hardware & Software Ecosystem Realities

#### NVIDIA Tesla T4 GPU
- **Architecture**: Turing (Compute Capability 7.5), 16 GB VRAM.
- Built for FP32, FP16, and INT8/INT4 inference.
- **Lacks native bfloat16 arithmetic acceleration** and does not have specialized hardware instructions for ternary computation.

#### The `torch.compile` & Triton Failure on T4
- BitNet's `AutoBitLinear` layer was designed to use PyTorch 2.0 `torch.compile` (via Triton/Inductor) to generate JIT-compiled CUDA kernels.
- On Tesla T4, Triton cannot compile bfloat16 operations natively. When attempted, it enters an infinite fallback loop, causing the process to hang for 40+ minutes on token 1.
- **The Solution**: Setting `TORCHDYNAMO_DISABLE=1` forces PyTorch into **Eager Mode** (standard uncompiled execution), allowing inference to proceed.

#### Eager Mode vs. Fused CUDA Kernels
- **Fused Kernel** (e.g., `bitsandbytes` in Qwen): A single custom CUDA function loads quantized weights, dequantizes them in GPU registers, performs matrix multiplication, and writes the output back in one pass. Ultra-fast, minimal memory overhead.
- **Eager Mode Fallback** (BitNet in HF): Because no fused ternary kernel exists for standard T4 GPUs in PyTorch, BitNet emulates ternary math using dozens of separate PyTorch tensor operations per layer per token. This causes massive CUDA kernel launch overhead, reducing throughput to just 1.8 tokens/second.

#### Dual-GPU Memory Instrumentation
- PyTorch's `torch.cuda.max_memory_allocated()` without an argument defaults to device `cuda:0` only.
- In multi-GPU setups (`device_map="auto"` across 2x T4), this created a measurement bug: BitNet appeared to take only 2.26 GB and Qwen 0.92 GB.
- Querying all active devices revealed the true total VRAM footprint:
  - **BitNet**: **4.953 GB** (allocated across both GPUs due to layer replication and PyTorch eager activation buffers).
  - **Qwen 4-bit**: **2.089 GB** (compactly packed using optimized 4-bit tensors).

---

## 3. The Experimental Journey & Ablation Matrix

The research was conducted through four structured ablation phases followed by a comparative inference benchmark:

```mermaid
graph TD
    A[Phase 2: LoRA Rank Sweep<br/>r ∈ {4, 8, 16, 32}] -->|Best: r=4, EX=29.0%| B[Phase 3: Module Sweep<br/>All vs Attn-only vs MLP-only]
    B -->|Best: Attn-only, EX=33.0%| C[Phase 4: Learning Rate Sweep<br/>5e-5, 1e-4, 2e-4, 5e-4]
    C -->|Best: 1e-4, EX=33.0%| D[Phase 6: Baseline Benchmark<br/>BitNet Best vs Qwen2.5-3B 4-bit]
```

### 3.1 Phase 2: Rank Sweep ($r \in \{4, 8, 16, 32\}$)
- **Hypothesis**: Will higher rank give the model more capacity to learn SQL grammar?
- **Result**:
  - $r=4$: **29.0% EX** (Winner)
  - $r=8$: 23.0% EX
  - $r=16$: 23.0% EX
  - $r=32$: 25.0% EX
- **Insight**: High ranks cause severe overfitting on discrete ternary weights. The minimal rank ($r=4$) provides the necessary regularization to generalize across unseen schemas.

### 3.2 Phase 3: Module Sweep (All vs. Attn-only vs. MLP-only)
- **Hypothesis**: Should LoRA adapt the entire model or specific functional sub-layers?
- **Result**:
  - Attn-only (`q, k, v, o`): **33.0% EX** (Winner)
  - All modules: 29.0% EX
  - MLP-only (`gate, up, down`): 26.0% EX
- **Key Discovery**:
  - Multi-table `JOIN` reasoning occurs in the self-attention mechanism.
  - Adapting MLP-only resulted in **0.0% accuracy on Hard queries**.
  - Attn-only boosted `ORDER BY` accuracy from 34% to 50% and ran faster (30.3 min vs 36.4 min) due to fewer adapter parameters during backpropagation.

### 3.3 Phase 4: Learning Rate Sweep ($lr \in \{5\text{e-}5, 1\text{e-}4, 2\text{e-}4, 5\text{e-}4\}$)
- **Hypothesis**: What learning rate provides the optimal gradient step size when adapting ternary weights?
- **Result**:
  - $lr = 5\times 10^{-5}$: 28.0% EX
  - $lr = 1\times 10^{-4}$: **33.0% EX** (Winner)
  - $lr = 2\times 10^{-4}$: 28.0% EX
  - $lr = 5\times 10^{-4}$: 26.0% EX
- **Insight**: Symmetrical degradation around $1\times 10^{-4}$. Smaller learning rates fail to adjust attention heads sufficiently for complex multi-table queries (Hard EX dropped to 8.3%), while larger learning rates overfit to superficial SQL templates.

### 3.4 Phase 6: BitNet vs. Qwen 4-bit Baseline Comparison

| Metric | BitNet b1.58 (2B Ternary + LoRA) | Qwen2.5-3B (4-bit NF4 + LoRA) | Why the Difference? |
|---|---|---|---|
| **Execution Accuracy (EX)** | **33.0%** | **57.0%** | Qwen has stronger pre-training in coding and 4-bit weights retain more precision than 1.58-bit. |
| **Decode Throughput** | **1.8 tok/s** | **8.6 tok/s** (~4.8x faster) | Qwen uses fused `bitsandbytes` CUDA kernels; BitNet runs in uncompiled PyTorch eager mode. |
| **First-Token Latency** | **1048.5 ms** | **877.9 ms** | Prompt processing overhead in uncompiled eager mode. |
| **End-to-End Latency** | **69.68 s** | **5.07 s** (~13.7x faster) | BitNet lacked an EOS stop signal (fixed with stopping criteria) and has slow token decode speed. |
| **Total VRAM Footprint** | **4.953 GB** | **2.089 GB** (~2.4x smaller) | Mature 4-bit quantization packs weights tightly; BitNet in eager mode incurs activation memory overhead. |

---

## 4. Key Engineering Lessons & Debugging Log

During the execution of this research, several non-obvious engineering challenges were identified and solved:

1. **The `bfloat16` to `float16` Cast Trap (The "!!!" Bug)**:
   - *Problem*: Attempting to cast BitNet to `float16` to make it compatible with Tesla T4 resulted in the model outputting only exclamation marks (`!!!!!!!!!!!!!!!!`).
   - *Cause*: LoRA adapters were trained in `bfloat16`. `bfloat16` has an 8-bit exponent (matching FP32), while `float16` has only a 5-bit exponent. Casting down caused weights to underflow to 0 or overflow to `NaN`. Softmax collapsed onto the most frequent token in the vocabulary.
   - *Resolution*: Keep the model in `bfloat16` and use `TORCHDYNAMO_DISABLE=1` instead of casting down.

2. **SQLite Query Hangs (Cartesian Explosions)**:
   - *Problem*: The evaluation script froze indefinitely on certain SQL generations.
   - *Cause*: Ill-formed generated SQL queries contained unconstrained cross-joins (Cartesian products), taking hours to execute in SQLite.
   - *Resolution*: Wrapped query execution in a worker thread with an explicit 5-second wall-clock timeout (`thread.join(timeout=5)`).

3. **Prompt Truncation (`max_seq_length=512`)**:
   - *Problem*: All models produced 0.0% Execution Accuracy.
   - *Cause*: Spider database schemas can exceed 600–1000 tokens. A 512-token limit clipped the schema before the actual question or query trigger was fed to the model.
   - *Resolution*: Maintained the standard 2048-token context window.

4. **Missing End-of-Sequence (EOS) Token**:
   - *Problem*: The model repeatedly generated SQL queries separated by `### OR ###` until hitting the maximum 128 tokens.
   - *Resolution*: Implemented custom `StoppingCriteria` that halts generation immediately when encountering `;`, `\n\n`, or `###`.

---

## 5. Summary & How to Use this Repository

### File Map
- **Research Paper**: [`docs/paper.md`](file:///e:/project/conferencepaper/docs/paper.md) (Clean conference-style paper)
- **Draft & Full History**: [`docs/paper-draft2.md`](file:///e:/project/conferencepaper/docs/paper-draft2.md)
- **Quantitative Findings**: [`docs/findings.md`](file:///e:/project/conferencepaper/docs/findings.md)
- **Methodology Chart**: [`docs/methodology_chart.md`](file:///e:/project/conferencepaper/docs/methodology_chart.md)
- **Troubleshooting & Bug Log**: [`docs/problems.md`](file:///e:/project/conferencepaper/docs/problems.md)
- **Result Summaries**: [`all runs results/`](file:///e:/project/conferencepaper/all%20runs%20results/)
- **Inspection Script**: [`outputs/inspect_eval.py`](file:///e:/project/conferencepaper/outputs/inspect_eval.py)

### Takeaway for Future Research
Ternary Large Language Models represent an exciting paradigm shift towards multiplication-free computing. However, **hardware and inference software must evolve together**. Until specialized C++/CUDA inference runtimes (such as `bitnet.cpp` or custom kernel engines) are natively integrated into deployment frameworks, 4-bit quantized models like Qwen remain the practical choice for real-world edge and commodity deployments.
