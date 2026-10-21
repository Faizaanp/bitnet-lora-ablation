# Project: Parameter-Efficient Adaptation of Native 1.58-bit BitNet for Text-to-SQL

## 1. Research Objective

This project will systematically investigate how **LoRA configuration affects the adaptation of a native 1.58-bit ternary language model to Text-to-SQL**, and characterize the resulting accuracy–parameter–memory–latency trade-offs.

The study will use:

* **BitNet b1.58-2B-4T** as the primary model
* **Spider** as the Text-to-SQL benchmark
* **LoRA/PEFT** for parameter-efficient adaptation
* **Qwen2.5-3B-4bit** as a conventional low-bit comparison baseline

The paper's central research question will be:

> **How do LoRA rank, target-layer selection, and learning rate affect the accuracy and efficiency of task adaptation for a native 1.58-bit language model on structured SQL generation?**

A secondary question is:

> **How does the resulting BitNet accuracy–efficiency trade-off compare with LoRA adaptation of a conventional 4-bit LLM of similar scale?**

### Important positioning

This paper will **not** claim that LoRA fine-tuning of BitNet is new by itself. Public 2026 work already demonstrates LoRA fine-tuning for BitNet models, including GPU/edge implementations.

Instead, the contribution is the **controlled, task-specific ablation and efficiency characterization of LoRA adaptation on native 1.58-bit BitNet for Text-to-SQL**.

---

# 2. Expected Contributions

The paper will target four contributions.

### Contribution 1 — BitNet LoRA ablation

A systematic study of:

* LoRA rank
* adapter placement
* learning rate

for Text-to-SQL adaptation of a native ternary LLM.

### Contribution 2 — Parameter/accuracy trade-off

Measure how much additional trainable capacity is actually useful.

The analysis will include:

* trainable parameter count
* adapter size
* accuracy
* training memory
* training time

This allows us to identify the **Pareto-efficient LoRA configurations**, rather than simply selecting the configuration with the highest accuracy.

### Contribution 3 — Accuracy/efficiency characterization

For the selected BitNet configuration, characterize:

* task accuracy
* training memory
* inference memory
* training time
* generation latency
* prompt-processing throughput
* decoding throughput

### Contribution 4 — Controlled 4-bit baseline

Compare the selected BitNet configuration with LoRA adaptation of Qwen2.5-3B-4bit under a matched experimental protocol.

The comparison will be presented as an **accuracy-efficiency comparison**, not as a claim that one model is universally superior.

---

# 3. Hardware and Software Environment

## Hardware

Primary environment:

* 2 × NVIDIA T4
* Kaggle
* CUDA
* mixed/low precision as supported by the model implementation

## Primary model

`microsoft/bitnet-b1.58-2B-4T-bf16`

The BF16 repository is explicitly intended for training/fine-tuning, while the packed/quantized variants are intended for deployment/inference. The model uses native 1.58-bit ternary weights rather than being a conventional model post-quantized to 1.58 bits.

## Comparison model

`Qwen2.5-3B-Instruct` or the corresponding base model, loaded using:

* bitsandbytes
* NF4 4-bit quantization
* LoRA via PEFT

The exact Qwen variant will be locked before experiments begin.

## Dataset

Spider Text-to-SQL.

Use:

* Spider train for training
* a held-out validation subset from Spider train for hyperparameter selection
* official Spider dev for the **final locked evaluation**

This replaces the original plan of repeatedly selecting models on Spider dev.

---

# 4. Critical Evaluation Protocol Change

## Do NOT use Spider dev for hyperparameter selection

The original plan selected the best rank, layer configuration, and learning rate using the Spider dev set.

That introduces repeated evaluation-set optimization.

Instead:

### Training set

Spider official train split.

### Validation set

Create a fixed validation subset from the training data.

This validation split must be:

* created once
* saved
* identical for every experiment
* stratified or otherwise documented if appropriate

### Final evaluation

Spider official dev set.

The Spider official evaluator reports:

* Test Suite Accuracy
* Exact Matching
* Execution Accuracy
* component matching

and identifies Test Suite Accuracy as its official metric.

Therefore the paper will report:

**Primary:**

* Test Suite Accuracy

**Secondary:**

* Exact Matching
* Execution Accuracy

**Additional:**

* SELECT accuracy
* WHERE accuracy
* GROUP BY accuracy
* HAVING accuracy
* ORDER BY accuracy
* other available component-level measures

---

# 5. Fixed Experimental Defaults

These parameters remain fixed unless they are the variable under investigation.

### BitNet

* Model: `microsoft/bitnet-b1.58-2B-4T-bf16`
* LoRA rank: 8
* Target modules:

  * q_proj
  * k_proj
  * v_proj
  * o_proj
  * gate_proj
  * up_proj
  * down_proj
* LoRA alpha: 2 × rank
* LoRA dropout: 0.05
* Learning rate: baseline validated during pilot experiment
* Optimizer: fixed
* Scheduler: fixed
* Warmup: fixed
* Maximum sequence length: fixed
* Number of training steps: fixed
* Effective batch size: fixed
* Gradient accumulation: fixed
* Gradient checkpointing: enabled if needed
* Seed: fixed for sweep experiments

The model's documented maximum context length is 4096 tokens.

### Important rule

Once the baseline training schedule has been validated, **training steps/epochs must remain fixed across the entire sweep**.

Do not use early stopping based on Spider dev.

Early stopping, if used, must use the held-out validation split and must be standardized across runs.

---

# 6. Pilot Stage — Required Before the Main Experiments

Before running the full sweep, perform a short pilot.

### Pilot objectives

Verify:

1. BitNet loads correctly.
2. LoRA targets resolve correctly.
3. All intended modules are trainable.
4. GQA dimensions are correct.
5. Forward pass works.
6. Backward pass works.
7. Optimizer updates LoRA parameters.
8. Loss decreases.
9. Checkpoint can be saved.
10. Checkpoint can be reloaded.
11. Generated SQL can be evaluated.
12. GPU memory is within T4 limits.

The actual BitNet architecture should be inspected programmatically rather than assuming the target names.

The HF model is based on modified Transformer/BitLinear components and is provided in a BF16 training/fine-tuning form.

### Pilot output

Produce:

`pilot_metrics.json`

containing:

* model loading status
* module names
* trainable parameter count
* total parameter count
* trainable percentage
* peak memory
* loss before/after training
* generation sanity check
* software versions

No paper result will be taken from the pilot.

---

# 7. Experiment 1 — Baseline

Configuration:

* rank = 8
* attention + MLP
* baseline LR

Measure:

* Test Suite Accuracy
* Exact Match
* Execution Accuracy
* component matching
* training loss
* wall-clock training time
* peak GPU memory
* trainable parameter count
* adapter/checkpoint size

This becomes the reference configuration.

---

# 8. Experiment 2 — LoRA Rank Sweep

Keep everything fixed except rank.

Run:

* r = 4
* r = 8
* r = 16
* r = 32

The r=8 result comes from the baseline run.

### Questions

* Does increasing LoRA capacity improve Text-to-SQL accuracy?
* At what rank does performance saturate?
* Does higher rank substantially increase memory or time?
* Which ranks lie on the accuracy/efficiency Pareto frontier?

### Required outputs

1. Rank vs Test Suite Accuracy
2. Rank vs Exact Match
3. Rank vs trainable parameters
4. Rank vs GPU memory
5. Rank vs training time
6. Accuracy vs trainable parameters

---

# 9. Experiment 3 — Target-Layer Sweep

Select the best-performing rank from Experiment 2 based on the validation protocol.

Run:

### Attention only

* q_proj
* k_proj
* v_proj
* o_proj

### MLP only

* gate_proj
* up_proj
* down_proj

### Attention + MLP

Already available from the corresponding rank experiment.

### Questions

* Is adaptation concentrated in attention or MLP layers?
* Is full attention+MLP adaptation necessary?
* Can substantially fewer trainable parameters achieve comparable SQL accuracy?

### Required outputs

* target type vs Test Suite Accuracy
* target type vs Exact Match
* target type vs trainable parameters
* target type vs GPU memory
* target type vs training time

---

# 10. Experiment 4 — Learning-Rate Sweep

Select:

**best rank + best target-layer configuration**

from Experiments 2–3.

Run:

* 0.5 × baseline LR
* 1.0 × baseline LR
* 2.0 × baseline LR

If the baseline LR is near a suspected stability boundary, a finer sweep may be used, but the total number of runs should remain controlled.

### Questions

* How sensitive is BitNet LoRA adaptation to optimization rate?
* Does larger LoRA capacity require a different LR?
* Is there a broad stable region or a narrow optimum?

### Output

LR vs:

* Test Suite Accuracy
* Exact Match
* Execution Accuracy
* validation performance
* training loss
* training time

This stage locks the final BitNet configuration.

---

# 11. Final BitNet Configuration

The final configuration will be determined using only the held-out validation set.

Record:

* rank
* target modules
* learning rate
* alpha
* dropout
* optimizer
* scheduler
* batch size
* gradient accumulation
* sequence length
* steps/epochs
* seed

After this point:

> **No hyperparameter changes are allowed based on Spider dev performance.**

Run the final configuration once or, preferably, across multiple seeds.

---

# 12. Repeated-Seed Validation

To address variance, run the final BitNet configuration with:

* Seed 1
* Seed 2
* Seed 3

Report:

**mean ± standard deviation**

for:

* Test Suite Accuracy
* Exact Match
* Execution Accuracy

The sweep itself can remain single-seed to control compute, while the most important configurations receive repeated runs.

---

# 13. Spider Difficulty Analysis

For the final BitNet configuration and Qwen baseline, evaluate performance by Spider difficulty:

* Easy
* Medium
* Hard
* Extra Hard

This gives the paper a deeper result than a single aggregate accuracy number.

Example table:

| Model      | Easy | Medium | Hard | Extra Hard |
| ---------- | ---: | -----: | ---: | ---------: |
| BitNet     |      |        |      |            |
| Qwen 4-bit |      |        |      |            |

This analysis can reveal whether low-bit adaptation particularly affects complex SQL generation.

---

# 14. Experiment 5 — Qwen2.5-3B-4bit Baseline

Fine-tune Qwen using LoRA.

The primary comparison should use the **same final LoRA rank, target-module pattern, and LR selected for BitNet**, while keeping model-specific implementation requirements explicit.

Measure:

* Test Suite Accuracy
* Exact Match
* Execution Accuracy
* trainable parameters
* adapter size
* training time
* peak GPU memory
* final loss

### Important interpretation

This is a **matched deployment-oriented comparison**, not a perfectly controlled causal comparison.

Differences in architecture, pretraining, parameter count, tokenizer, instruction tuning, and runtime must be acknowledged.

---

# 15. Efficiency Evaluation

## BitNet

Use the validated `bitnet.cpp`/`llama-cli` deployment path.

The official BitNet ecosystem provides optimized inference implementations, and the HF model documentation explicitly points to `bitnet.cpp` for deployment.

## Qwen

Use one fixed inference stack:

* Hugging Face `generate()`, or
* vLLM if it can be reliably configured on the target hardware

Do not change inference frameworks during the final comparison.

---

# 16. Standardized Throughput Protocol

For both models, keep:

* same GPU
* same input prompts
* same output token limit
* same decoding strategy
* same batch size
* same number of warm-up runs
* same number of timed runs
* same prompt lengths where possible

Measure separately:

### Prefill throughput

tokens/second

### Decode throughput

tokens/second

### End-to-end latency

milliseconds/query

### Memory

peak inference GPU memory

### Optional

* first-token latency
* total generated tokens
* energy, if measurable reliably

Do not present a single throughput number without defining what it measures.

Because BitNet and Qwen use different runtimes, the paper must clearly distinguish **model efficiency** from **runtime/software optimization effects**.

---

# 17. Main Metrics Table

Every run must automatically generate a machine-readable record containing:

| Field               | Description                 |
| ------------------- | --------------------------- |
| run_id              | Unique run identifier       |
| model               | BitNet/Qwen                 |
| model_revision      | Exact model revision        |
| dataset             | Spider                      |
| split               | Train/validation/dev        |
| seed                | Random seed                 |
| rank                | LoRA rank                   |
| target_modules      | Exact modules               |
| alpha               | LoRA alpha                  |
| dropout             | LoRA dropout                |
| learning_rate       | LR                          |
| batch_size          | Micro batch                 |
| grad_accum          | Gradient accumulation       |
| max_seq_len         | Maximum sequence length     |
| steps               | Training steps              |
| trainable_params    | Number                      |
| trainable_pct       | Percentage                  |
| final_loss          | Final loss                  |
| validation_score    | Validation metric           |
| test_suite_accuracy | Official Spider metric      |
| exact_match         | Spider exact matching       |
| execution_accuracy  | Spider execution score      |
| training_time_sec   | Wall-clock time             |
| peak_gpu_mem_gb     | Maximum memory              |
| adapter_size_mb     | Saved adapter size          |
| git_commit          | Experiment code revision    |
| environment         | Package/version information |

This becomes the authoritative experiment log.

---

# 18. Required Visualizations

The paper should contain approximately 5–7 core figures/tables.

### Figure 1

**Rank vs Test Suite Accuracy**

### Figure 2

**Accuracy vs Trainable Parameters**

### Figure 3

**Target-layer configuration vs Accuracy**

### Figure 4

**Learning rate vs Accuracy**

### Figure 5

**Accuracy vs Peak GPU Memory**

### Figure 6

**BitNet vs Qwen throughput/latency**

### Table 1

Full ablation results.

### Table 2

Final BitNet vs Qwen comparison.

---

# 19. Deliverables

## Deliverable 1 — BitNet training script

Single parameterized training script:

```text
train_bitnet.py
```

CLI arguments:

```text
--model
--dataset
--output_dir
--rank
--target_modules
--learning_rate
--alpha
--dropout
--batch_size
--gradient_accumulation
--max_seq_length
--num_train_steps
--seed
```

The script must save:

* LoRA adapter
* tokenizer
* training configuration
* loss curve
* metrics JSON
* environment information

---

# 20. Deliverable 2 — Evaluation script

```text
evaluate_spider.py
```

Inputs:

* model/checkpoint
* adapter
* Spider dev
* database directory
* official Spider evaluation files

Outputs:

```text
{
  "test_suite_accuracy": ...,
  "exact_match": ...,
  "execution_accuracy": ...,
  "component_scores": {...}
}
```

The official Spider evaluation implementation will be used rather than a custom SQL string-comparison implementation.

---

# 21. Deliverable 3 — Qwen Training Script

```text
train_qwen.py
```

Same experiment interface as BitNet.

Difference:

* Qwen model
* bitsandbytes NF4
* QLoRA/LoRA-compatible loading
* same dataset formatting
* same evaluation pipeline

---

# 22. Deliverable 4 — Throughput Benchmark

```text
benchmark_bitnet.py
benchmark_qwen.py
```

or a unified:

```text
benchmark_inference.py
```

Outputs:

```text
prefill_tok_s
decode_tok_s
first_token_latency_ms
end_to_end_latency_ms
peak_gpu_memory_gb
```

---

# 23. Deliverable 5 — Master Results Generator

```text
build_results.py
```

Reads:

```text
runs/*/metrics.json
```

and automatically produces:

```text
results_all.csv
rank_sweep.csv
layer_sweep.csv
lr_sweep.csv
final_comparison.csv
```

and the publication figures.

---

# 24. Reproducibility Requirements

Every run must record:

* random seed
* Python version
* PyTorch version
* Transformers version
* PEFT version
* bitsandbytes version
* CUDA version
* GPU model
* model revision/hash
* dataset version
* Git commit
* command line used
* configuration JSON

This is especially important because BitNet implementations and Transformers support are evolving.

The BF16 model is specifically designated for training/fine-tuning, while other released variants target inference/deployment.

---

# 25. Known Technical Risks

### Risk 1 — Transformers/torchao compatibility

Pin the environment before experiments.

### Risk 2 — Incorrect LoRA targeting

Automatically print and validate all matched target modules before training.

### Risk 3 — GQA dimensions

Validate q/k/v shapes programmatically during the pilot.

### Risk 4 — GPU OOM

Use, in order:

1. gradient checkpointing
2. smaller micro-batch
3. gradient accumulation
4. reduced sequence length

Do not alter the effective batch size between sweep points unless unavoidable.

### Risk 5 — BitNet training/deployment format mismatch

Keep:

**BF16 checkpoint → training**

and

**packed/GGUF/BitNet runtime format → inference**

strictly separated.

### Risk 6 — Runtime unfairness

Document the exact inference engines and distinguish implementation effects from model-level effects.

---

# 26. Out of Scope

Remain intentionally focused.

Do not add:

* BIRD
* additional Text-to-SQL datasets
* multiple non-BitNet baselines
* full fine-tuning
* extensive prompt engineering
* RLHF/DPO
* architectural modifications
* new quantization algorithms
* reuse of code/checkpoints/data pipelines from the prior journal project

---

# 27. Paper Structure

Target 6–10 pages.

## 1. Introduction

Problem → low-bit LLMs → PEFT → Text-to-SQL → research gap → contributions.

## 2. Background

BitNet b1.58
LoRA
Text-to-SQL
Spider evaluation

## 3. Related Work

Native low-bit LLMs
BitNet
PEFT/LoRA
Efficient Text-to-SQL
Existing BitNet LoRA work

The related-work section must explicitly acknowledge existing BitNet LoRA implementations rather than presenting LoRA support itself as the novelty.

## 4. Methodology

Model
Dataset
LoRA configurations
Experimental controls
Evaluation protocol
Hardware/software

## 5. Results

Rank ablation
Layer ablation
LR ablation
Difficulty analysis
Efficiency analysis
Qwen comparison

## 6. Discussion

Why particular layers/ranks work
Accuracy/efficiency trade-offs
Limitations

## 7. Conclusion

Main findings and implications for efficient task adaptation.

---

# 28. Four-Week Execution Schedule

## Week 1 — Infrastructure

Complete:

* environment lock
* Spider preprocessing
* train/validation split
* BitNet loading
* LoRA targeting
* pilot
* evaluation pipeline
* metrics logging

Deliverable:

**One reproducible baseline run.**

## Week 2 — Main BitNet Ablation

Run:

* baseline
* rank sweep
* target-layer sweep

Generate preliminary plots.

## Week 3 — Optimization + Qwen

Run:

* LR sweep
* final multi-seed BitNet
* Qwen fine-tuning
* inference benchmarks

Generate final tables.

## Week 4 — Paper

Complete:

* statistical analysis
* figures
* tables
* methodology
* results
* discussion
* limitations
* reproducibility appendix
* final proofreading

---

# 29. Final Experiment Count

Minimum:

### BitNet

1 baseline
3 additional rank runs
2 layer runs
3 LR runs

= **9 BitNet runs**

### Final validation

3 seeds for the chosen BitNet configuration

= **3 additional runs**

### Qwen

1 matched baseline

Potential total:

**13 training runs**

The additional three BitNet seed runs are strongly recommended but can be reduced to two if compute becomes restrictive.

---

# 30. Acceptance-Oriented Success Criteria

The paper should not depend on BitNet achieving the highest raw Spider accuracy.

A successful paper would demonstrate at least one or more of:

### Finding A

A low-rank adapter achieves nearly the same accuracy as a much larger adapter while substantially reducing trainable parameters.

### Finding B

A particular layer family is disproportionately important for Text-to-SQL adaptation.

### Finding C

BitNet reaches a competitive accuracy while substantially reducing memory or inference cost.

### Finding D

The accuracy-efficiency frontier of BitNet differs systematically from conventional 4-bit Qwen adaptation.

### Finding E

Performance exhibits a rank or learning-rate saturation point that provides a practical recommendation for BitNet LoRA adaptation.

The paper's scientific value comes from these findings, **not from simply identifying the highest-scoring configuration**.

---

# 31. Proposed Paper Thesis

The paper should ultimately aim to support a statement of this form:

> Native 1.58-bit language models can be effectively adapted to structured Text-to-SQL generation using low-rank parameter-efficient updates, but adaptation capacity and layer placement produce measurable accuracy-efficiency trade-offs. A systematic LoRA ablation identifies configurations that approach the task performance of a conventional 4-bit LLM while reducing the resource requirements associated with adaptation and/or deployment.

The actual wording will be determined by the experimental results rather than decided in advance.

---

# 32. Final Go/No-Go Rule

After the main experiments, the project should continue toward submission only if the results provide at least one clear, defensible empirical finding beyond:

> "LoRA works on BitNet."

For example:

> "Attention-only LoRA at rank 8 achieves comparable Spider accuracy to full-layer adaptation with substantially fewer trainable parameters."

or:

> "Increasing LoRA rank beyond 16 provides diminishing returns while increasing memory and training cost."

or:

> "BitNet provides a superior accuracy-efficiency frontier under the evaluated low-resource deployment setting."

If the experiments show no meaningful pattern and only produce small noisy differences, the paper should be reframed as a **benchmark/engineering study** rather than making strong scientific claims.

---

## Target Paper Positioning

**Primary category:** Efficient LLMs / Parameter-Efficient Fine-Tuning

**Secondary category:** Text-to-SQL / NLP systems

**Core novelty:** Systematic characterization of LoRA adaptation behavior and accuracy-efficiency trade-offs for a native 1.58-bit LLM on structured SQL generation.

**Not claimed as novelty:** LoRA itself, BitNet itself, or the first implementation of BitNet LoRA.
