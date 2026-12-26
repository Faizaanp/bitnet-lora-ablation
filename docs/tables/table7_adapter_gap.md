## Table 7 - Adapter-kernel gap

| quantity | value |
|---|---|
| adapter | /content/runs/bitnet_r32_all_lr1e4/checkpoint_epoch3 |
| scaling (alpha/r) | 2.000 |
| gamma (ternary scale) | 2.17291 |
| rounding fraction (|ΔW| < γ/2) | 1.0000 |
| layers collapsing | 210/210 |
| margin min (max|ΔW| / (γ/2)) | 0.0095 |
| margin max (max|ΔW| / (γ/2)) | 0.1469 |
| mean ||ΔW|| | 19.233154 |
| layer (lowest margins) | gamma | max|ΔW| | margin |
|---|---|---|---|
| L14.k_proj | 3.0346 | 0.01447 | 0.0095 |
| L16.k_proj | 3.0555 | 0.01812 | 0.0119 |
| L2.k_proj | 1.4827 | 0.00961 | 0.0130 |
| L18.v_proj | 4.3377 | 0.02841 | 0.0131 |
| L14.v_proj | 4.2071 | 0.02877 | 0.0137 |
