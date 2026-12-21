## Table 2 - Target-module ablation at rank 4 (lr 1e-4, seed 42)

| target modules | rank | curve best EX | Stage-A re-eval EX | re-eval EM | best epoch | n | run |
|---|---|---|---|---|---|---|---|
| all † | r=4 | 40.0% | 41.0% | 28.0% | 2 | 100 | bitnet_r4_all_lr1e4 |
| attn | r=4 | 26.0% | 21.0% | 12.0% | 2 | 100 | bitnet_r4_attn_lr1e4 |
| mlp | r=4 | 34.0% | 33.0% | 23.0% | 3 | 100 | bitnet_r4_mlp_lr1e4 |

_† measured on the newest surviving checkpoint, not the best epoch: `bitnet_r4_all_lr1e4` (checkpoint-2100). The B1 per-epoch curve is the selection evidence for those runs._

_Anchor: r=4 by design, so modules vary one at a time. The selected configuration is Table 1's result, not this table's._
