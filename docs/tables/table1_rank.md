## Table 1 - LoRA rank sweep (all modules, lr 1e-4, seed 42)

| rank | curve best EX | Stage-A re-eval EX | re-eval EM | best epoch | n | run |
|---|---|---|---|---|---|---|
| r=4 † | 40.0% | 41.0% | 28.0% | 2 | 100 | bitnet_r4_all_lr1e4 |
| r=8 † | 48.0% | 44.0% | 30.0% | 2 | 100 | bitnet_r8_all_lr1e4 |
| r=16 | 50.0% | 55.0% | 34.0% | 3 | 100 | bitnet_r16_all_lr1e4 |
| r=32 | 52.0% | 49.0% | 33.0% | 3 | 100 | bitnet_r32_all_lr1e4 |

_Selection basis is the B1 per-epoch curve best EX (`selection_score`, locked n=100 sample); the Stage-A column is the standalone re-evaluation of the surviving checkpoint (harness variance is visible where the two disagree). Rows measured on a substitute checkpoint are daggered below._

_† measured on the newest surviving checkpoint, not the best epoch: `bitnet_r4_all_lr1e4` (checkpoint-2100), `bitnet_r8_all_lr1e4` (checkpoint-1300). The B1 per-epoch curve is the selection evidence for those ranks._

_val EX is the standalone B2 Stage-A re-evaluation (n=100). The selection decision uses `selection_score` — the B1 per-epoch curve best EX — so where the two harnesses disagree (r16 55.0 re-eval vs 50.0 curve; r32 49.0 vs 52.0) the curve is the selection basis and the winner here (r32) follows it._
