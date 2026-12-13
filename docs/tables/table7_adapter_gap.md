## Table 7 — Adapter–kernel gap

| quantity | value |
|---|---|
| adapter | /content/runs/bitnet_r4_all_lr1e4/checkpoint-2100 |
| scaling (alpha/r) | 2.000 |
| gamma (ternary scale) | 2.17291 |
| rounding fraction (|ΔW| < γ/2) | 1.0000 |
| layers collapsing | 210/210 |
| margin min (max|ΔW| / (γ/2)) | 0.0065 |
| margin max (max|ΔW| / (γ/2)) | 0.0630 |
| mean ||ΔW|| | 10.260595 |
| layer (lowest margins) | gamma | max|ΔW| | margin |
|---|---|---|---|
| L14.k_proj | 3.0346 | 0.00991 | 0.0065 |
| L20.k_proj | 2.9853 | 0.01012 | 0.0068 |
| L15.k_proj | 2.7185 | 0.00987 | 0.0073 |
| L8.k_proj | 2.2747 | 0.00989 | 0.0087 |
| L15.v_proj | 4.4939 | 0.01956 | 0.0087 |
