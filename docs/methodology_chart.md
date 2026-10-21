# Methodology Flowchart

```mermaid
flowchart TD
    %% Base Models
    subgraph Models ["1. Base Models"]
        M1[/"BitNet b1.58-2B-4T<br/>(1.58-bit Ternary Base)"/]
        M2[/"Qwen2.5-3B 4-bit<br/>(NF4 Quantized Baseline)"/]
    end

    %% Dataset Preparation
    subgraph Data ["2. Dataset Preparation (Spider)"]
        D1["Train Split<br/>(10,181 examples)"]
        D2["Validation Split<br/>(Stratified 100-example sample)"]
        D1 -.-> D2
    end

    %% Training Pipeline (LoRA)
    subgraph LoRA ["3. Training Pipeline (LoRA Ablation)"]
        P2["Phase 2: Rank Sweep<br/>r ∈ {4, 8, 16, 32}"]
        P3["Phase 3: Module Sweep<br/>modules ∈ {all, attn-only, mlp-only}"]
        P4["Phase 4: Learning Rate Sweep<br/>lr ∈ {5e-5, 1e-4, 2e-4, 5e-4}"]
        
        P2 --> P3
        P3 --> P4
    end

    %% Hardware & Software Constraints
    subgraph Environment ["4. Hardware & Ecosystem"]
        HW["Hardware: 2x NVIDIA Tesla T4 (16GB)"]
        SW["Ecosystem Constraint:<br/>TORCHDYNAMO_DISABLE=1<br/>(No bfloat16 kernel fusion)"]
        HW -.-> SW
    end

    %% Evaluation
    subgraph Eval ["5. Evaluation & Benchmarking"]
        E1["Accuracy Metrics<br/>Execution Accuracy (EX)<br/>Exact Match (EM)"]
        E2["Mechanistic Analysis<br/>(Difficulty levels, SQL components)"]
        E3["Inference Efficiency<br/>(Latency, Throughput, VRAM)"]
    end

    %% Connections
    Models --> LoRA
    Data --> LoRA
    Environment --> LoRA
    LoRA --> Eval
    
    %% Styling
    classDef model fill:#f9f,stroke:#333,stroke-width:2px;
    classDef data fill:#bbf,stroke:#333,stroke-width:2px;
    classDef lora fill:#dfd,stroke:#333,stroke-width:2px;
    classDef eval fill:#ffd,stroke:#333,stroke-width:2px;
    
    class M1,M2 model;
    class D1,D2 data;
    class P2,P3,P4 lora;
    class E1,E2,E3 eval;
```
