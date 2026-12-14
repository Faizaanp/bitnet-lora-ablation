## Table 1 — LoRA rank sweep (all modules, lr 1e-4, seed 42)

| rank | epochs (val EX) | best epoch | best val EX | hours | status |
|---|---|---|---|---|---|
| r=4 | 32.0, 40.0, 37.0 | 2 | 40.0% | 4.99 | COMPLETE |
| r=8 | 36.0, 48.0, 44.0 | 2 | 48.0% | 5.23 | COMPLETE |
| r=16 | 38.0, 48.0, 50.0 | 3 | 50.0% | 4.62 | COMPLETE |
| r=32 | 41.0, —, 52.0 | 3 | 52.0% | 3.02* | COMPLETE |

_\* wall-clock estimated: the run was interrupted and resumed, so part of its training time was not recorded in metrics.json._

_Partial: built from `b1_running_curves.json` because the sweep is still running; the selection table supersedes this once B2 stage B runs._
