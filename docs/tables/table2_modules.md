## Table 2 - Target-module ablation at rank 4 (lr 1e-4, seed 42)

| target modules | epochs (val EX) | best epoch | best val EX | hours | status |
|---|---|---|---|---|---|
| all | 32.0, 40.0, 37.0 | 2 | 40.0% | 4.99 | COMPLETE |
| attn | 23.0, 26.0, 24.0 | 2 | 26.0% | 4.46 | COMPLETE |
| mlp | 27.0, 31.0, 34.0 | 3 | 34.0% | 3.80* | COMPLETE |

_\* wall-clock estimated: part of this run's training time was not recorded in metrics.json (interrupted and resumed)._

_Partial: built from `b1_running_curves.json` while the sweep runs; the selection table supersedes it._

_Anchor: r=4 by design, so modules vary one at a time. The selected configuration is Table 1's result, not this table's._
