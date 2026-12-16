## Table 1 - LoRA rank sweep (all modules, lr 1e-4, seed 42)

| rank | val EX | val EM | best epoch | n | run |
|---|---|---|---|---|---|
| r=4 † | 41.0% | 28.0% | 2 | 100 | bitnet_r4_all_lr1e4 |
| r=8 † | 44.0% | 30.0% | 2 | 100 | bitnet_r8_all_lr1e4 |
| r=16 | 55.0% | 34.0% | 3 | 100 | bitnet_r16_all_lr1e4 |
| r=32 | 49.0% | 33.0% | 3 | 100 | bitnet_r32_all_lr1e4 |

_† measured on the newest surviving checkpoint, not the best epoch: `bitnet_r4_all_lr1e4` (checkpoint-2100), `bitnet_r8_all_lr1e4` (checkpoint-1300). The B1 per-epoch curve is the selection evidence for those ranks._

_val EX is the standalone B2 Stage-A re-evaluation (n=100). The selection decision uses `selection_score` — the B1 per-epoch curve best EX — so where the two harnesses disagree (r16 55.0 re-eval vs 50.0 curve; r32 49.0 vs 52.0) the curve is the selection basis and the winner here (r32) follows it._
