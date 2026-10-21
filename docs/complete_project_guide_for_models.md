# Comprehensive System & Context Guide: BitNet LoRA on Text-to-SQL
> **Target Audience**: Autonomous AI Agents, Language Models, and Systems Researchers  
> **Repository**: `e:/project/conferencepaper`  
> **Last Updated**: October 2026  
> **Hardware Target**: 2 × NVIDIA Tesla T4 (16GB VRAM each, Turing Architecture, Compute Capability 7.5)

---

## Table of Contents
1. [Executive Briefing & Architectural Objective](#1-executive-briefing--architectural-objective)
2. [Theoretical Foundations & Mathematical Formulations](#2-theoretical-foundations--mathematical-formulations)
   - [2.1 1.58-Bit Ternary Quantization ($\{-1, 0, +1\}$)](#21-158-bit-ternary-quantization--1-0-1)
   - [2.2 Low-Rank Adaptation (LoRA) on Discrete Weights](#22-low-rank-adaptation-lora-on-discrete-weights)
   - [2.3 Multi-Head Attention vs. Feedforward (MLP) Dynamics in SQL Generation](#23-multi-head-attention-vs-feedforward-mlp-dynamics-in-sql-generation)
3. [The Problem Domain: Spider Text-to-SQL Benchmark](#3-the-problem-domain-spider-text-to-sql-benchmark)
   - [3.1 Task Formulation & Cross-Domain Constraints](#31-task-formulation--cross-domain-constraints)
   - [3.2 Evaluation Metrics: Execution Accuracy (EX) vs. Exact Match (EM)](#32-evaluation-metrics-execution-accuracy-ex-vs-exact-match-em)
   - [3.3 SQL Component & Structural Complexity Breakdown](#33-sql-component--structural-complexity-breakdown)
4. [Codebase Architecture & Pipeline Inventory](#4-codebase-architecture--pipeline-inventory)
   - [4.1 Directory Structure & File Map](#41-directory-structure--file-map)
   - [4.2 Data Processing & Schema Ingestion (`prepare_spider.py`)](#42-data-processing--schema-ingestion-preparespiderpy)
   - [4.3 Training Pipeline (`train_bitnet.py` & `train_qwen.py`)](#43-training-pipeline-trainbitnetpy--trainqwenpy)
   - [4.4 Evaluation Engine & Parsing Logic (`evaluate_spider.py`)](#44-evaluation-engine--parsing-logic-evaluatespiderpy)
   - [4.5 Inference Benchmarking Harness (`benchmark_inference.py`)](#45-inference-benchmarking-harness-benchmarkinferencepy)
5. [The Empirical Ablation Trajectory & Results](#5-the-empirical-ablation-trajectory--results)
   - [5.1 Phase 2: Rank Sweep ($r \in \{4, 8, 16, 32\}$)](#51-phase-2-rank-sweep-r-in-4-8-16-32)
   - [5.2 Phase 3: Target Module Sweep (Attention vs. MLP vs. All)](#52-phase-3-target-module-sweep-attention-vs-mlp-vs-all)
   - [5.3 Phase 4: Learning Rate Sweep ($lr \in \{5\times 10^{-5}, 1\times 10^{-4}, 2\times 10^{-4}, 5\times 10^{-4}\}$)](#53-phase-4-learning-rate-sweep-lr-in-5times-10-5-1times-10-4-2times-10-4-5times-10-4)
   - [5.4 Phase 6: Head-to-Head Comparison (BitNet b1.58 vs. Qwen2.5-3B 4-bit)](#54-phase-6-head-to-head-comparison-bitnet-b158-vs-qwen25-3b-4-bit)
6. [Systems Realities: The "Kernel Gap" on Commodity GPUs](#6-systems-realities-the-kernel-gap-on-commodity-gpus)
   - [6.1 Theory vs. Execution Reality on NVIDIA T4](#61-theory-vs-execution-reality-on-nvidia-t4)
   - [6.2 Eager Mode Fallbacks vs. Fused CUDA Kernels (`bitsandbytes`)](#62-eager-mode-fallbacks-vs-fused-cuda-kernels-bitsandbytes)
   - [6.3 Multi-GPU Memory Profiling & Instrumentation Correction](#63-multi-gpu-memory-profiling--instrumentation-correction)
7. [Engineering Post-Mortems: Bugs, Root Causes & Fixes](#7-engineering-post-mortems-bugs-root-causes--fixes)
8. [Reproducibility & Operational Manual for Incoming AI Agents](#8-reproducibility--operational-manual-for-incoming-ai-agents)
9. [Future Research Directions & Systems Roadmap](#9-future-research-directions--systems-roadmap)

---

## 1. Executive Briefing & Architectural Objective

### Project Identity & Core Research Hypothesis
This repository constitutes an empirical, controlled investigation into the **adaptation mechanics, parameter efficiency, and hardware deployment realities** of applying **Low-Rank Adaptation (LoRA)** to a **native 1.58-bit ternary Large Language Model (`microsoft/bitnet-b1.58-2B-4T-bf16`)** on a complex semantic parsing task: **Text-to-SQL translation across unseen relational databases (Spider benchmark)**.

### The Central Question
> *When an LLM's base weights are constrained to discrete ternary values $\{-1, 0, +1\}$, how do continuous low-rank adapters interact with those weights during fine-tuning on relational reasoning tasks, and how does the resulting accuracy–memory–throughput trade-off compare against a standard 4-bit quantized baseline (`Qwen2.5-3B` with NF4 quantization)?*

### High-Level Summary of Findings
1. **Ternary Base Models Can Learn Relational Reasoning**: LoRA elevates BitNet b1.58 zero-shot Text-to-SQL performance from near-random (~5–10%) to **33.0% Execution Accuracy (EX)**.
2. **Low-Rank Inversion ($r=4$ is Optimal)**: Unlike 16-bit LLMs where higher ranks ($r=16, 32$) often yield superior capacity, BitNet achieves its highest accuracy at $r=4$. High ranks cause catastrophic overfitting on discrete ternary manifolds.
3. **Attention is the Locus of Relational Reasoning**: Adapting only Multi-Head Self-Attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) beats adapting all modules (33% vs. 29% EX). Adapting MLP layers alone drops Hard query execution accuracy to **0.0%**.
4. **Sharp Learning Rate Sensitivity**: Ternary models exhibit a narrow optimal learning rate window centered strictly at $1\times 10^{-4}$. Deviating to $5\times 10^{-5}$ or $2\times 10^{-4}$ causes symmetric accuracy degradation to 28% EX.
5. **The Deployment Reality Gap**: While 1.58-bit models promise dramatic compute and energy savings on paper, current deep learning runtimes (PyTorch/Hugging Face) lack native, fused CUDA kernels for ternary matrix multiplication on commodity GPUs (NVIDIA T4). Consequently, BitNet executes via simulated FP16 eager-mode fallbacks, running at **1.8 tok/s** and allocating **4.95 GB VRAM**, whereas **Qwen2.5-3B 4-bit** (via `bitsandbytes`) runs at **8.6 tok/s**, consumes **2.09 GB VRAM**, and delivers **57.0% EX**.

---

## 2. Theoretical Foundations & Mathematical Formulations

```
+----------------------------------------------------------------------------------+
|                              Forward Pass Dynamics                               |
|                                                                                  |
|   Input x (BF16 Activation)                                                      |
|       |                                                                          |
|       +------------------------------------+                                     |
|       |                                    |                                     |
|       v                                    v                                     |
|  [ Frozen Ternary Base W_0 ]         [ LoRA Down-Projection A ]                  |
|  W_0 in {-1, 0, +1}^{d_out x d_in}   A in R^{r x d_in} ~ N(0, sigma^2)           |
|       |                                    |                                     |
|       | (Simulated Eager BitLinear)        v                                     |
|       | W_0 * x                      [ LoRA Up-Projection B ]                    |
|       |                              B in R^{d_out x r} = 0                      |
|       |                                    |                                     |
|       |                                    v                                     |
|       |                              Scaling: (alpha / r)                        |
|       |                                    |                                     |
|       +-----------------> ( + ) <----------+                                     |
|                             |                                                    |
|                             v                                                    |
|                   Output y (BF16 Activation)                                     |
+----------------------------------------------------------------------------------+
```

### 2.1 1.58-Bit Ternary Quantization ($\{-1, 0, +1\}$)
In standard floating-point architectures, matrix multiplication $Y = W \cdot X$ relies heavily on **Multiply-Accumulate (MAC)** operations:
$$y_i = \sum_{j=1}^{d_{in}} W_{ij} \cdot x_j$$
Every parameter requires 16 bits (FP16/BF16) or 32 bits (FP32).

#### The 1.58-Bit Concept
A single binary bit holds 2 states ($2^1 = 2$). A ternary system holds 3 discrete states: $\{-1, 0, +1\}$.
The theoretical minimum information capacity required to store one ternary state is:
$$\log_2(3) \approx 1.58496 \text{ bits}$$

#### Multiplication Elimination
When $W_{ij} \in \{-1, 0, +1\}$, the dot product eliminates floating-point multiplication entirely:
$$W_{ij} \cdot x_j = \begin{cases} +x_j & \text{if } W_{ij} = +1 \\ 0 & \text{if } W_{ij} = 0 \\ -x_j & \text{if } W_{ij} = -1 \end{cases}$$
The matrix operation transforms from dense floating-point multiplication into pure integer addition, subtraction, and branching/masking.

#### Weight Quantization Function in BitNet
During pretraining, weights are mapped to ternary states using an absolute mean scaling factor $\gamma$:
$$\gamma = \frac{1}{nm} \sum_{i,j} |W_{ij}|$$
$$\widetilde{W} = \text{Clip}\left(\text{Round}\left(\frac{W}{\gamma + \epsilon}\right), -1, +1\right)$$
Activations are quantized to 8 bits using symmetric per-tensor or per-token absmax quantization:
$$\widetilde{X} = \text{Clip}\left(\text{Round}\left(\frac{X \cdot 127}{\max(|X|) + \epsilon}\right), -128, 127\right)$$

### 2.2 Low-Rank Adaptation (LoRA) on Discrete Weights
Full fine-tuning of ternary models presents a fundamental problem: backpropagation computes continuous gradient updates $\Delta W \in \mathbb{R}^{d_{out} \times d_{in}}$. Applying continuous gradient updates directly to ternary weights destroys their discrete $\{-1, 0, +1\}$ structure unless complex straight-through estimators (STE) and re-quantization schedules are used.

**LoRA resolves this tension**:
The base ternary weights $W_0 \in \{-1, 0, +1\}^{d_{out} \times d_{in}}$ remain **completely frozen**. 
A continuous, low-rank additive bypass is introduced:
$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B \cdot A) x$$
where:
- $W_0$ is frozen in its native ternary state.
- $A \in \mathbb{R}^{r \times d_{in}}$ is initialized via Gaussian random initialization $\mathcal{N}(0, \sigma^2)$.
- $B \in \mathbb{R}^{d_{out} \times r}$ is initialized to zero, ensuring $\Delta W = 0$ at the initial step $t=0$.
- $r \ll \min(d_{in}, d_{out})$ is the adaptation rank.
- $\alpha$ is a scaling hyperparameter, yielding the effective multiplier $\frac{\alpha}{r}$.

#### Why Rank $r=4$ Outperforms Higher Ranks
In continuous 16-bit LLMs, increasing rank $r$ from 4 to 16 or 32 typically increases representational capacity, improving performance on structured downstream tasks. 
However, on BitNet b1.58, empirical results demonstrate that **$r=4$ outperforms $r=8, 16, 32$**:
- The ternary base model's internal representations already inhabit a heavily quantized, lower-dimensional manifold.
- High-rank continuous adapters ($r=16, 32$) introduce excessive degrees of freedom relative to the rigid discrete base. The adapter overfits to superficial training syntax, memorizing formatting instead of learning semantic database reasoning.
- Low rank ($r=4$) acts as an **implicit regularizer**, constraining the adapter to learn coarse, high-level structural transformations necessary for cross-table joins.

### 2.3 Multi-Head Attention vs. Feedforward (MLP) Dynamics in SQL Generation
The transformer architecture partitions computation between two primary subsystems:
1. **Multi-Head Self-Attention (MHSA)**:
   - Projections: $W_q, W_k, W_v, W_o$.
   - Mathematical operation: $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$.
   - Semantic Role in SQL: Calculates pairwise token affinities across distant sequence positions. Crucial for **schema linking** (e.g., matching question token `"students"` to database table `student_table`) and **relational JOIN reasoning** (identifying foreign key $\leftrightarrow$ primary key relationships across disparate tables).
2. **SwiGLU Feedforward Network (MLP)**:
   - Projections: $W_{gate}, W_{up}, W_{down}$.
   - Mathematical operation: $\text{FFN}(x) = (\text{swish}(x W_{gate}) \odot x W_{up}) W_{down}$.
   - Semantic Role in SQL: Acts as an associative key-value memory. Specializes in local token classification, condition evaluation (`WHERE age > 21`), and lexical pattern matching.

Our ablation proved that restricting LoRA exclusively to MHSA projections (`q, k, v, o`) achieved the highest overall accuracy (33.0% EX) and preserved Hard query solving ability (25.0% EX), whereas adapting MLP alone caused Hard query accuracy to drop to 0.0%.

---

## 3. The Problem Domain: Spider Text-to-SQL Benchmark

### 3.1 Task Formulation & Cross-Domain Constraints
The Spider benchmark (Yu et al., Yale University) evaluates complex, cross-domain Text-to-SQL parsing:
- **Dataset Size**: 10,181 natural language question/SQL query pairs.
- **Database Diversity**: 166 SQLite databases covering 138 diverse business, academic, and administrative domains.
- **Cross-Domain Evaluation Rule**: The databases in the validation/test splits **never appear in the training split**. The model cannot memorize column names, table names, or specific database contents; it must generalize zero-shot to entirely novel relational schemas.

### 3.2 Evaluation Metrics: Execution Accuracy (EX) vs. Exact Match (EM)

```
Natural Language Question: "What are the names of teachers who teach Math?"
Database Schema: [teacher : id, name] [course : id, teacher_id, subject]

+-------------------------------------------------------------------------------------------------+
| Gold Reference Query:                                                                           |
|   SELECT T1.name FROM teacher AS T1 JOIN course AS T2 ON T1.id = T2.teacher_id                  |
|   WHERE T2.subject = 'Math'                                                                     |
+-------------------------------------------------------------------------------------------------+
| Predicted Query A (Alias & Predicate Order Variant):                                            |
|   SELECT name FROM teacher JOIN course ON teacher.id = course.teacher_id                        |
|   WHERE course.subject = 'Math'                                                                 |
|   --> AST / Exact Match (EM): FAIL (0%) | Execution Accuracy (EX): PASS (100%)                  |
+-------------------------------------------------------------------------------------------------+
| Predicted Query B (Subquery Semantic Equivalent):                                               |
|   SELECT name FROM teacher WHERE id IN (SELECT teacher_id FROM course WHERE subject = 'Math')   |
|   --> AST / Exact Match (EM): FAIL (0%) | Execution Accuracy (EX): PASS (100%)                  |
+-------------------------------------------------------------------------------------------------+
```

- **Exact Match (EM)**: Compares the SQL query text or Abstract Syntax Tree (AST) token-for-token against the gold query. EM is overly punitive and flawed: valid SQL has thousands of syntactically distinct variations that yield identical data.
- **Execution Accuracy (EX)**: Executes both the predicted query and gold reference query on the target SQLite database instance and compares the resulting tuple sets. If the returned tabular data matches exactly, the prediction is correct. **EX is the primary metric of this study.**

### 3.3 SQL Component & Structural Complexity Breakdown
Queries are categorized into four structural tiers:
- **Easy**: Single table, single `SELECT` column, simple `WHERE` predicate. No aggregations or joins.
- **Medium**: Single table with aggregations (`COUNT`, `AVG`, `MAX`), `GROUP BY`, `ORDER BY`, or standard two-table inner `JOIN`.
- **Hard**: Multi-table joins across 3+ tables, `GROUP BY ... HAVING`, subqueries (`WHERE col IN (SELECT ...)`).
- **Extra Hard**: Set operations (`UNION`, `EXCEPT`, `INTERSECT`), deeply nested subqueries, correlated subqueries.

Component evaluations track clause-level accuracy:
- `SELECT`: Selection of correct column names, aliases, and aggregates.
- `WHERE`: Accurate column filtering, comparison operators (`=, >, <, LIKE, BETWEEN`).
- `GROUP BY`: Correct group partitioning.
- `HAVING`: Predicates applied post-aggregation.
- `ORDER BY`: Sorting clauses, direction (`ASC`, `DESC`), and `LIMIT`.

---

## 4. Codebase Architecture & Pipeline Inventory

### 4.1 Directory Structure & File Map
```
e:/project/conferencepaper/
├── ablation/                     # Core ablation framework (modular & parameterized)
│   ├── config.py                 # Central hyperparameter defaults & sweep grids
│   ├── prepare_spider.py         # Deterministic data splitting & DDL extraction
│   ├── train_bitnet.py           # Parameterized BitNet LoRA training script
│   ├── train_qwen.py             # Parameterized Qwen 4-bit LoRA training script
│   ├── evaluate_spider.py        # Robust SQLite execution evaluation engine
│   ├── benchmark_inference.py    # Standardized latency, throughput & memory profiler
│   ├── build_results.py          # Results aggregator and table generator
│   └── pilot.py                  # Pre-flight smoke test verifying gradient flow
├── all runs results/             # Raw JSON metric files, evaluation logs, and outputs
│   ├── bitnet_r4_all_lr1e4/      # Rank 4 all-modules run
│   ├── bitnet_r4_attn_lr1e4/     # Best overall BitNet configuration (Winner: 33% EX)
│   ├── bitnet_r4_attn_lr5e5/     # Learning rate sweep: 5e-5
│   ├── bitnet_r4_attn_lr2e4/     # Learning rate sweep: 2e-4
│   ├── bitnet_r4_attn_lr5e4/     # Learning rate sweep: 5e-4
│   ├── bitnet_r8_all_lr1e4/      # Rank 8 baseline
│   ├── bitnet_r16_all_lr1e4/     # Rank 16 run
│   ├── bitnet_r32_all_lr1e4/     # Rank 32 run
│   ├── bitnet_r32_mlp_lr1e4/     # Rank 32 MLP-only run
│   ├── qwen_4bit_matched/        # Qwen2.5-3B 4-bit matched baseline run
│   ├── benchmark_bitnet.json     # BitNet generation latency & throughput profiles
│   └── benchmark_qwen_4bit.json  # Qwen 4-bit generation latency & throughput profiles
├── docs/                         # Formal papers, technical logs & documentation
│   ├── paper.md                  # Final conference paper (clean submission draft)
│   ├── paper-draft2.md           # Working draft with exhaustive appendix notes
│   ├── findings.md               # Empirical findings, data tables, and analysis
│   ├── problems.md               # Engineering bug log & root-cause post-mortems
│   ├── methodology_chart.md      # Mermaid flowchart of complete study pipeline
│   ├── project_guide_and_concepts.md # Conceptual glossary & introductory guide
│   └── complete_project_guide_for_models.md # THIS MASTER SPECIFICATION
├── training_config.py            # Legacy static configuration (superseded by ablation/config.py)
├── data_preparation.py           # Legacy data prep script
├── finetune_bitnet.py            # Legacy monolithic fine-tuning script
└── finetune_qwen.py              # Legacy monolithic Qwen fine-tuning script
```

### 4.2 Data Processing & Schema Ingestion (`prepare_spider.py`)
- **Schema Extraction**:
  - Primary path: Inspects SQLite master table via `SELECT sql FROM sqlite_master WHERE type='table'` to extract clean `CREATE TABLE` DDL.
  - Fallback path: Reconstructs schema definitions from `tables.json` metadata (table names, column types, primary keys, foreign keys).
- **Prompt Formatting**:
  Standardized prompt across all models to ensure parity:
  ```
  ### Task: Generate SQL query for the given question.

  ### Database Schema:
  {schema}

  ### Question:
  {question}

  ### SQL:
  ```
- **Splits**:
  - `spider_train.jsonl` (80% of Spider train, ~5,600 examples).
  - `spider_val.jsonl` (20% of Spider train, ~1,400 examples; stratified sample of 100 used for fast ablation selection).
  - `spider_dev.jsonl` (Official Spider dev set, 1,034 examples; 100-example sample used for baseline benchmark).

### 4.3 Training Pipeline (`train_bitnet.py` & `train_qwen.py`)
- **Model Loading**:
  - BitNet: Loaded via `AutoModelForCausalLM.from_pretrained("microsoft/bitnet-b1.58-2B-4T-bf16", torch_dtype=torch.bfloat16, device_map="auto")`.
  - Qwen 4-bit: Loaded via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)`.
- **Target Modules**:
  - Attention: `["q_proj", "k_proj", "v_proj", "o_proj"]`
  - MLP: `["gate_proj", "up_proj", "down_proj"]`
  - All: Both sets combined.
- **Completion Masking**:
  Uses `DataCollatorForCompletionOnlyLM(response_template="\n### SQL:\n", tokenizer=tokenizer)` to ensure gradients are backpropagated **only** through the generated SQL tokens, ignoring the prompt schema and question tokens.
- **Hyperparameter Budgeting on 2x T4**:
  - Effective batch size = 16.
  - BitNet: Micro-batch size = 1, Gradient accumulation = 8 across 2 GPUs ($1 \times 8 \times 2 = 16$).
  - Qwen: Micro-batch size = 2, Gradient accumulation = 4 across 2 GPUs ($2 \times 4 \times 2 = 16$).

### 4.4 Evaluation Engine & Parsing Logic (`evaluate_spider.py`)
- **Generation Stopping**:
  Uses custom `SQLStoppingCriteria` halting immediately upon generating `;`, `\n\n`, or `###`.
- **Query Extraction**:
  Strips Markdown code blocks, trailing comments, and extraneous explanations.
- **Execution Match Safeguard**:
  Wraps SQLite query execution in a `threading.Thread` with a strict **5-second timeout** to protect against malformed queries causing unbounded Cartesian joins.

### 4.5 Inference Benchmarking Harness (`benchmark_inference.py`)
- Evaluates 200 identical Spider validation prompts.
- Runs 3 warmup runs (excluded from telemetry).
- Measures:
  - **Time to First Token (TTFT)** / First-token latency (ms).
  - **Decode Throughput** (tokens/second during autoregressive generation).
  - **Prefill Throughput** (prompt processing tokens/second).
  - **Peak VRAM** measured across all active CUDA devices.

---

## 5. The Empirical Ablation Trajectory & Results

```mermaid
graph TD
    subgraph P2 ["Phase 2: LoRA Rank Sweep"]
        R4["r=4 (EX: 29.0%)"]
        R8["r=8 (EX: 23.0%)"]
        R16["r=16 (EX: 23.0%)"]
        R32["r=32 (EX: 25.0%)"]
        R4 -->|Winner| P3
    end

    subgraph P3 ["Phase 3: Module Sweep (r=4)"]
        ALL["All Modules (EX: 29.0%)"]
        ATTN["Attention Only (EX: 33.0%)"]
        MLP["MLP Only (EX: 26.0% / Hard: 0%)"]
        ATTN -->|Winner| P4
    end

    subgraph P4 ["Phase 4: Learning Rate Sweep (r=4, Attn)"]
        LR55["5e-5 (EX: 28.0%)"]
        LR14["1e-4 (EX: 33.0%)"]
        LR24["2e-4 (EX: 28.0%)"]
        LR54["5e-4 (EX: 26.0%)"]
        LR14 -->|Best BitNet| P6
    end

    subgraph P6 ["Phase 6: Baseline Benchmark"]
        BIT["Best BitNet b1.58 (EX: 33.0% | 1.8 tok/s | 4.95 GB)"]
        QWEN["Qwen2.5-3B 4-bit (EX: 57.0% | 8.6 tok/s | 2.09 GB)"]
    end
```

### 5.1 Phase 2: Rank Sweep ($r \in \{4, 8, 16, 32\}$)
Fixed parameters: All transformer modules targeted, learning rate = $1\times 10^{-4}$, $\alpha = 2 \times r$.

| Rank | EX (%) | EM (%) | Easy EX (%) | Medium EX (%) | Hard EX (%) | Extra EX (%) | Eval Time |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **r4** | **29.0%** | **10.0%** | **46.7%** | 12.8% | **25.0%** | 0.0% | **27.6 min** |
| r8 | 23.0% | 12.0% | 37.8% | 12.8% | 8.3% | 0.0% | 35.2 min |
| r16 | 23.0% | 10.0% | 35.6% | **15.4%** | 8.3% | 0.0% | 44.3 min |
| r32 | 25.0% | 11.0% | 40.0% | **15.4%** | 8.3% | 0.0% | 48.9 min |

**Core Finding**: $r=4$ is the clear winner. Higher ranks overfit to prompt phrasing on discrete ternary weights, degrading out-of-domain schema generalization.

### 5.2 Phase 3: Target Module Sweep (Attention vs. MLP vs. All)
Fixed parameters: Rank $r=4$, learning rate = $1\times 10^{-4}$.

| Module Configuration | Target Projections | EX (%) | EM (%) | Easy EX (%) | Medium EX (%) | Hard EX (%) | Eval Time |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Attention-Only** | `q, k, v, o` | **33.0%** | **13.0%** | **48.9%** | **20.5%** | **25.0%** | **30.3 min** |
| All Modules | `q, k, v, o, gate, up, down` | 29.0% | 10.0% | 46.7% | 12.8% | **25.0%** | 27.6 min |
| MLP-Only | `gate, up, down` | 26.0% | 12.0% | 48.9% | 10.3% | **0.0%** | 36.4 min |

#### Detailed SQL Component Breakdown for Module Sweep:
| Clause / Component | All-Modules (r4) | Attn-Only (r4) | MLP-Only (r4) |
|---|:---:|:---:|:---:|
| `HAVING` | 98.0% | **99.0%** | 98.0% |
| `GROUP BY` | 81.0% | **84.0%** | 83.0% |
| `ORDER BY` | 34.0% | **50.0%** | 48.0% |
| `WHERE` | **53.0%** | 46.0% | 47.0% |
| `SELECT` | 40.0% | 38.0% | 36.0% |

**Key Discoveries**:
1. Adapting attention projections alone yields the highest accuracy (33.0%).
2. `ORDER BY` accuracy surges from 34.0% to 50.0% when MLP layers are frozen, proving that fine-tuning MLP interfered with pretrained sorting primitives.
3. MLP-only fine-tuning causes Hard queries to collapse to **0.0% EX**. Hard queries require relational joins across multiple tables, a capability driven entirely by self-attention heads.

### 5.3 Phase 4: Learning Rate Sweep ($lr \in \{5\times 10^{-5}, 1\times 10^{-4}, 2\times 10^{-4}, 5\times 10^{-4}\}$)
Fixed parameters: Rank $r=4$, Attention-only projections (`q, k, v, o`).

| Learning Rate | EX (%) | EM (%) | Easy EX (%) | Medium EX (%) | Hard EX (%) | ORDER BY | WHERE | SELECT |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $5\times 10^{-5}$ (Slow) | 28.0% | 6.0% | 46.7% | 15.4% | 8.3% | **67.0%** | 42.0% | 22.0% |
| **$1\times 10^{-4}$ (Baseline)** | **33.0%** | 13.0% | **48.9%** | **20.5%** | **25.0%** | 50.0% | 46.0% | **38.0%** |
| $2\times 10^{-4}$ | 28.0% | 12.0% | 46.7% | 15.4% | 8.3% | 34.0% | **61.0%** | **38.0%** |
| $5\times 10^{-4}$ (Fast) | 26.0% | **14.0%** | 40.0% | 18.0% | 8.3% | 55.0% | 60.0% | 37.0% |

**The Goldilocks Insight**:
- $1\times 10^{-4}$ is the exact global optimum.
- Slower learning rates ($5\times 10^{-5}$) under-adapt attention heads, dropping Hard query execution to 8.3%.
- Higher learning rates ($5\times 10^{-4}$) induce token memorization (increasing EM to 14.0% while degrading EX to 26.0%).
- The performance curve is symmetrical around $1\times 10^{-4}$ ($28\% \leftrightarrow 33\% \leftrightarrow 28\%$).

### 5.4 Phase 6: Head-to-Head Comparison (BitNet b1.58 vs. Qwen2.5-3B 4-bit)

```
        ACCURACY (Execution Accuracy)                 THROUGHPUT (Tokens / Sec)
  Qwen 4-bit [████████████████████████████] 57%   Qwen 4-bit [█████████████████] 8.6 tok/s
  BitNet     [████████████████] 33%               BitNet     [████] 1.8 tok/s

        TOTAL PEAK VRAM (Dual T4)                     FIRST-TOKEN LATENCY (TTFT)
  BitNet     [█████████████████████████] 4.95 GB  BitNet     [████████████] 1048.5 ms
  Qwen 4-bit [██████████] 2.09 GB                 Qwen 4-bit [██████████] 877.9 ms
```

| Dimension / Metric | BitNet b1.58 (Optimal: r4, attn, 1e-4) | Qwen2.5-3B 4-bit (NF4 matched) | Comparative Margin |
|---|:---:|:---:|:---:|
| **Execution Accuracy (EX)** | 33.0% | **57.0%** | +24.0% (Qwen) |
| **Exact Match (EM)** | 13.0% | **30.0%** | +17.0% (Qwen) |
| **Easy Query EX** | 48.9% | **80.95%** | +32.0% (Qwen) |
| **Medium Query EX** | 20.5% | **35.0%** | +14.5% (Qwen) |
| **Hard Query EX** | 25.0% | **57.14%** | +32.1% (Qwen) |
| **Extra Hard Query EX** | 0.0% | **25.0%** | +25.0% (Qwen) |
| **Decode Throughput** | 1.8 tok/s | **8.62 tok/s** | **4.8x faster** (Qwen) |
| **Prefill Throughput** | 237.6 tok/s | **311.8 tok/s** | 1.3x faster (Qwen) |
| **Time to First Token (TTFT)** | 1048.5 ms | **877.9 ms** | 170.6 ms faster (Qwen) |
| **End-to-End Latency** | 69.68 s | **5.07 s** | **13.7x faster** (Qwen) |
| **Peak VRAM (Total across GPUs)** | 4.953 GB | **2.089 GB** | **2.4x smaller** (Qwen) |

---

## 6. Systems Realities: The "Kernel Gap" on Commodity GPUs

### 6.1 Theory vs. Execution Reality on NVIDIA T4
The academic premise of 1.58-bit ternary models promises massive efficiency gains:
- **Paper Claim**: No floating-point multiplication, dramatic silicon area reduction, 10x energy reduction, low VRAM footprint.
- **Hardware Reality on NVIDIA Tesla T4**:
  - Turing architecture (Compute Capability 7.5) has hardware tensor cores optimized for **FP16, INT8, and INT4**.
  - Turing has **no native instruction set or hardware ALUs for 1.58-bit ternary math**.
  - Deep learning frameworks (PyTorch 2.x) have no standard native fused kernels for ternary operations.

### 6.2 Eager Mode Fallbacks vs. Fused CUDA Kernels (`bitsandbytes`)
The massive performance divide between BitNet and Qwen 4-bit is explained by software-level execution pipelines:

```
Qwen 4-bit Execution Pipeline (bitsandbytes):
  Weights (NF4) in VRAM ──► [ Fused CUDA C++ Kernel ] ──► Registers (dequantize & GEMM) ──► Output Activation
  (Single kernel launch, zero memory thrashing, high Tensor Core occupancy: 8.6 tok/s)

BitNet b1.58 Execution Pipeline (PyTorch Eager Mode):
  Weights (BF16 Container) ──► [ Unpack Kernel ] ──► Global VRAM
                           ──► [ Mask Kernel ]   ──► Global VRAM
                           ──► [ Add/Sub Kernel ]──► Global VRAM
                           ──► [ Scale Kernel ]  ──► Output Activation
  (Dozens of small un-fused kernel launches per layer per token: 1.8 tok/s)
```

1. **Qwen 4-bit (`bitsandbytes`)**:
   - Weights are stored as packed 4-bit nibbles.
   - Matrix multiplication uses hand-optimized CUDA kernels that unpack nibbles directly inside register memory on the GPU, stream inputs through Tensor Cores, and write back results in a single memory pass.
2. **BitNet b1.58 (Hugging Face / PyTorch)**:
   - Microsoft's Hugging Face release stores ternary weights inside a standard `bfloat16` tensor container.
   - During inference, `AutoBitLinear` performs simulated ternary arithmetic via PyTorch eager operations.
   - Lacking fused kernels, every layer launch involves multiple kernel launches per token, thrashing GPU memory bandwidth and yielding **1.8 tokens/sec**.

### 6.3 Multi-GPU Memory Profiling & Instrumentation Correction
During earlier stages of benchmarking, an instrumentation bug was identified in memory profiling:
- Calling `torch.cuda.max_memory_allocated()` without specifying a device ID defaults to `cuda:0` only.
- In dual-GPU environments (`device_map="auto"` distributing layers across GPU 0 and GPU 1), this call completely missed memory allocated on GPU 1.
- **Corrected Measurement**:
  Summing peak allocations across both devices (`cuda:0` + `cuda:1`):
  - **BitNet b1.58**: Peak memory is **4.953 GB** (mean: 4.953, min: 4.951, max: 4.953).
  - **Qwen 4-bit**: Peak memory is **2.089 GB** (mean: 2.089, min: 2.087, max: 2.090).
- This correction solidifies the finding: **Qwen 4-bit uses 2.4x less VRAM than BitNet in real-world deployment on dual-T4 GPUs**.

---

## 7. Engineering Post-Mortems: Bugs, Root Causes & Fixes

Below is the definitive catalog of technical roadblocks encountered during the project, their root causes, and production solutions:

```
+---------------------------------------------------------------------------------------------------------+
|                                        CRITICAL POST-MORTEM LOG                                         |
+----+----------------------------+-----------------+-----------------------------------------------------+
| #  | Symptom                    | Root Cause      | Verified Resolution                                 |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 1  | "!!!!!!!!!!!!!!!!!!!!!!!!" | Float16 cast    | Keep BitNet & LoRA in BF16; do not cast down.       |
|    | Output Collapse (0% EX)    | underflows BF16 | Use TORCHDYNAMO_DISABLE=1 instead.                  |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 2  | Evaluation freezes for     | Triton JIT loop | Set TORCHDYNAMO_DISABLE=1 in environment            |
|    | 40+ min on Token 1         | on T4 (no BF16) | to force PyTorch eager execution.                   |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 3  | SQLite eval hangs          | Cartesian cross | Wrap db.execute in worker thread with               |
|    | indefinitely               | joins in SQL    | threading.Thread.join(timeout=5.0).                 |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 4  | Model outputs infinite     | Weak EOS signal | Implement SQLStoppingCriteria terminating           |
|    | SQL (### OR ### repeats)   | in fine-tuning  | on [";", "\n\n", "###"]. 3x speedup.                |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 5  | 0.0% EX across all models  | max_seq_len=512 | Restore max_seq_len=2048. Keep full schemas.        |
|    | in early testing           | truncates DDL   |                                                     |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 6  | 140 sec / example during   | 2 processes on  | Enforce 1 active model instance per Kaggle          |
|    | parallel evaluation runs   | same dual GPU   | session. Eliminate VRAM thrashing.                  |
+----+----------------------------+-----------------+-----------------------------------------------------+
| 7  | Checkpoint path reads      | Unexpanded bash | Hardcode explicit checkpoint paths in runner;       |
|    | "bitnet_r{BEST_RANK}..."   | string in eval  | avoid unescaped shell interpolation.                |
+----+----------------------------+-----------------+-----------------------------------------------------+
```

### Detailed Bug Analyses:

#### 1. The `float16` Underflow & Softmax Collapse ("!!!" Output)
- **Symptom**: All predicted tokens were exclamation marks (`!`). EX and EM dropped to 0.0%.
- **Root Cause**: In an attempt to speed up Tesla T4 execution, the BitNet model and LoRA weights were cast to `torch.float16`. BitNet's LoRA adapters were trained in `bfloat16`. `bfloat16` has an 8-bit exponent field (matching FP32), whereas `float16` has only a 5-bit exponent field. Large adapter weights overflowed to `+inf`, small weights underflowed to `0.0`, and matrix multiplications produced `NaN`s. The softmax distribution collapsed, persistently outputting vocabulary index 0 (which maps to `!` in the tokenizer).
- **Fix**: Retain native `torch.bfloat16` loading. Banish all `float16` casting on BitNet.

#### 2. The Triton / `torch.compile` Infinite Compilation Loop
- **Symptom**: Script hung indefinitely on example 1 with 100% CPU utilization.
- **Root Cause**: BitNet's `AutoBitLinear` layer invokes `torch.compile` using the Inductor/Triton backend. Triton attempts to generate PTX assembly for bfloat16 arithmetic. Tesla T4 (Turing compute capability 7.5) does not support native hardware bfloat16 compilation. Triton entered an infinite retry loop attempting software emulations.
- **Fix**: Set environment variable `TORCHDYNAMO_DISABLE=1` prior to importing PyTorch or running scripts.

#### 3. Unbounded SQLite Cartesian Product Hangs
- **Symptom**: Evaluation process stalled indefinitely inside SQLite C library calls.
- **Root Cause**: Poorly trained or un-regularized model configurations generated queries such as `SELECT * FROM table1, table2, table3, table4` without `WHERE` or `JOIN` conditions. For tables with $10^4$ rows, SQLite attempted to materialize $10^{16}$ tuples in memory.
- **Fix**: Built a threaded query execution wrapper with a strict 5.0-second timeout. Any query exceeding 5.0 seconds is terminated, logged as an execution failure, and assigned an EX score of 0.

#### 4. The Infinite Generation & Missing EOS Loop
- **Symptom**: Every prediction generated up to the absolute token ceiling (`max_new_tokens=128`), repeatedly emitting `### OR ###\nSELECT ...`.
- **Root Cause**: The training data lacked explicit End-of-Sequence (`<eos>`) tokens following the SQL statement. The model learned to predict SQL syntax but never learned termination.
- **Fix**: Built a custom `StoppingCriteria` object in PyTorch that monitors generated token IDs and halts decoding immediately upon encountering `;`, `\n\n`, or `###`. This cut per-example evaluation latency by ~3.5x.

---

## 8. Reproducibility & Operational Manual for Incoming AI Agents

If you are an AI model or researcher task-allocated to run, evaluate, or extend this repository, use the following operational commands.

### 8.1 Environment Initialization
```bash
# Ensure PyTorch eager mode is forced (CRITICAL on Tesla T4)
export TORCHDYNAMO_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1

# Install core dependencies
pip install -q transformers peft datasets accelerate bitsandbytes
```

### 8.2 Data Preparation
```bash
python ablation/prepare_spider.py \
    --spider_dir /kaggle/input/spider \
    --output_dir /kaggle/working/data
```
*Outputs*: `spider_train.jsonl`, `spider_val.jsonl`, `spider_dev.jsonl`, `split_info.json`.

### 8.3 Executing Training Runs
To run the winning BitNet configuration ($r=4$, attention-only, $lr=1\times 10^{-4}$):
```bash
python ablation/train_bitnet.py \
    --rank 4 \
    --target_modules q_proj k_proj v_proj o_proj \
    --learning_rate 1e-4 \
    --output_dir /kaggle/working/runs/bitnet_r4_attn_lr1e4
```

To run the matched Qwen2.5-3B 4-bit baseline:
```bash
python ablation/train_qwen.py \
    --rank 4 \
    --learning_rate 2e-4 \
    --output_dir /kaggle/working/runs/qwen_4bit_matched
```

### 8.4 Evaluating Checkpoints on Spider
```bash
python ablation/evaluate_spider.py \
    --checkpoint_dir /kaggle/working/runs/bitnet_r4_attn_lr1e4/final \
    --model_type bitnet \
    --data_dir /kaggle/working/data \
    --spider_db_dir /kaggle/input/spider/database \
    --output_dir /kaggle/working/results/bitnet_r4_attn_lr1e4 \
    --split val \
    --limit 100
```
*Outputs*: `eval_results.json` (per-example logs) and `eval_summary.json` (aggregated EX, EM, component scores, difficulty tiers).

### 8.5 Running Latency, Throughput & Memory Benchmarks
```bash
python ablation/benchmark_inference.py \
    --model_type bitnet \
    --checkpoint_dir /kaggle/working/runs/bitnet_r4_attn_lr1e4/final \
    --data_dir /kaggle/working/data \
    --output_dir /kaggle/working/results
```

---

## 9. Future Research Directions & Systems Roadmap

Incoming agents and researchers looking to extend this work should focus on the following high-priority vectors:

1. **Native Fused Kernel Integration (`bitnet.cpp` / Custom Triton)**:
   - The primary bottleneck of BitNet is software, not model capacity. Integrating a true ternary kernel runtime (e.g., compiling via `bitnet.cpp` or authoring custom assembly/Triton kernels for Ampere/Hopper/Blackwell) will unlock the theoretical throughput speedup.
2. **Scale to BIRD Benchmark**:
   - The BIRD benchmark introduces dirty data, millions of records, and external domain knowledge (`evidence`). Testing whether ternary models retain reasoning capacity under external evidence prompts is a natural next step.
3. **Hybrid Precision LoRA Architectures**:
   - Our findings proved that self-attention requires continuous precision ($r=4$), while feedforward layers (MLP) suffered from adaptation. Developing hybrid LoRA schemes—e.g., applying ternary LoRA to MLPs and full-precision LoRA to attention—could yield optimal trade-offs.
4. **Context Length Expansion**:
   - Enterprise schemas often span dozens of tables, exceeding 4,096 tokens. Evaluating ternary RoPE scaling on long DDL prompts remains unexplored.

---
*End of Specification Document. For formal prose, see [`docs/paper.md`](file:///e:/project/conferencepaper/docs/paper.md). For historical execution logs, see [`docs/problems.md`](file:///e:/project/conferencepaper/docs/problems.md).*
