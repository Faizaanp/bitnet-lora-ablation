## Table 10 — Multi-task transfer (CoNLL-2003-as-JSON and Banking77)

| task | metric | model | val-selected config | val (n=100) | test mean ± s.d. (3 seeds) | zero-shot | Δ vs zero-shot | test n | per-seed test |
|---|---|---|---|---|---|---|---|---|---|
| extraction | entity F1 | bitnet | r16/all | 83.6% | 77.8% ± 1.4 pp | 26.1% | +51.7 pp | 200 | 42: 79.0%, 123: 76.2%, 456: 78.2% |
| extraction | entity F1 | qwen_4bit | r16/all | 97.1% | 90.5% ± 0.9 pp | 25.3% | +65.2 pp | 200 | 42: 89.7%, 123: 91.5%, 456: 90.4% |
| classification | accuracy | bitnet | r16/all | 64.0% | 57.8% ± 2.5 pp | 14.0% | +43.8 pp | 200 | 42: 60.5%, 123: 55.5%, 456: 57.5% |
| classification | accuracy | qwen_4bit | r16/attn | 88.0% | 91.2% ± 0.8 pp | 28.5% | +62.7 pp | 200 | 42: 92.0%, 123: 90.5%, 456: 91.0% |

_Val-selected config = best seed-42 model on the 100-example validation split (`phase3_val_metrics.json`); test = same config retrained at seeds 42/123/456 on the 200-example task test subset (`phase3_metrics.json`). Zero-shot = base model with no adapters on the same 200-example test subset (`phase3_zero_shot.json`). Extraction reports micro entity F1; classification reports exact label accuracy after normalization._
