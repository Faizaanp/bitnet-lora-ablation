#!/usr/bin/env python3
"""B2 + B3 pipeline: selection evals -> finalists -> full-dev -> statistics.

Runs after the 9 B1 sweep runs. Every stage is idempotent (skips completed
work) so it can be re-run after a runtime reclaim.

Stages
  A  selection evals: each B1 run's best epoch checkpoint on the locked
     100-example val sample (--use_sample_manifest)
  B  selection table -> best rank / module set / LR  (writes selection.md/json)
  C  zero-shot baselines on full dev (bitnet, qwen_4bit)
  D  finalists: best BitNet config x seeds {123,456}; Qwen matched x seeds {42,123,456}
  E  full-dev (1034) evaluations for all finalists
  F  statistics: paired bootstrap + approximate randomization, seed aggregation

Usage on the runtime:
    cd /content/bitnet_v2
    python -u notebooks/b2_pipeline.py --stage all            # everything
    python -u notebooks/b2_pipeline.py --stage A              # just selection evals
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

# E56: `colab exec -f <file>` executes the source without defining __file__,
# so a path built from it raises NameError on the exact channel the supervisor
# uses. Probe for the file instead of trusting where we think we are.
_HERE = (os.path.dirname(os.path.abspath(__file__))
         if "__file__" in globals() else os.getcwd())
for _cand in (os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "src"),
              "/content/bitnet_v2/src"):
    if os.path.isfile(os.path.join(_cand, "checkpoint_select.py")):
        sys.path.insert(0, os.path.abspath(_cand))
        break
from checkpoint_select import (  # noqa: E402
    select_eval_checkpoint, selection_report)

REPO = "/content/bitnet_v2"
DATA = "/content/data"
DB = "/content/spider/database"
RUNS = "/content/runs"
RES = "/content/results"

# Stage-level failures, so a phase cannot report success after a crashed job (E42).
FAILED = []
SAMPLE = os.path.join(DATA, "val_sample_100.jsonl")

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

# label -> (rank, target_modules, learning_rate). Mirrors b1_local_runner.SWEEP.
SWEEP = {
    "bitnet_r4_all_lr1e4": (4, ALL, "1e-4"),
    "bitnet_r8_all_lr1e4": (8, ALL, "1e-4"),
    "bitnet_r16_all_lr1e4": (16, ALL, "1e-4"),
    "bitnet_r32_all_lr1e4": (32, ALL, "1e-4"),
    "bitnet_r4_attn_lr1e4": (4, ATTN, "1e-4"),
    "bitnet_r4_mlp_lr1e4": (4, MLP, "1e-4"),
    "bitnet_r4_attn_lr5e5": (4, ATTN, "5e-5"),
    "bitnet_r4_attn_lr2e4": (4, ATTN, "2e-4"),
    "bitnet_r4_attn_lr5e4": (4, ATTN, "5e-4"),
}
SEEDS_FINAL = [123, 456]
SEEDS_QWEN = [42, 123, 456]


def log(msg):
    print(msg, flush=True)


def run(cmd, timeout=None):
    log(f"\n$ {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print("  " + line.rstrip(), flush=True)
    rc = proc.wait()
    log(f"  rc={rc} in {(time.time()-t0)/60:.1f} min")
    return rc


def ensure_dirs():
    for d in (RES, RUNS, os.path.join(RES, "b1"), os.path.join(RES, "b2")):
        os.makedirs(d, exist_ok=True)


def model_ckpt_dir(run_label):
    """Best epoch checkpoint for a run (highest val_ex, spec 5.2).

    E55: the trainer writes ``checkpoint-N`` directories, not
    ``checkpoint_epoch{N}``/``final``. Delegating to the shared selector keeps
    B2, Phase-2 and Phase-3 from disagreeing about which weights to evaluate.
    """
    d = os.path.join(RUNS, run_label)
    path, epoch, best_ex = select_eval_checkpoint(d)
    return path or os.path.join(d, "final"), epoch, best_ex


# ---------------------------------------------------------------------------
# Stage A — selection evals on the locked 100-example sample
# ---------------------------------------------------------------------------

def _summary_ok(path):
    """A summary counts as produced only if it parses and has a count (E77).

    An existence check alone let a truncated JSON (reclaim mid-write) satisfy
    every skip-check forever and crash stage B's json.load.
    """
    if not os.path.isfile(path):
        return False
    try:
        d = json.load(open(path))
    except Exception:  # noqa: BLE001
        return False
    return (isinstance(d, dict) and "execution_accuracy" in d
            and bool(d.get("total_examples")))


def stage_a():
    log("\n" + "=" * 70)
    log("  STAGE A — selection evals (locked 100-sample)")
    log("=" * 70)
    done = 0
    for label in SWEEP:
        run_dir = os.path.join(RUNS, label)
        if not os.path.isfile(os.path.join(run_dir, "metrics.json")):
            log(f"[skip] {label}: B1 run incomplete (no metrics.json)")
            continue
        out = os.path.join(RES, "b1", label)
        summary = os.path.join(out, "eval_summary_val.json")
        if _summary_ok(summary):
            log(f"[skip] {label}: {summary} exists")
            done += 1
            continue
        ckpt, epoch, ex = model_ckpt_dir(label)
        log(f"[eval] {label}: ckpt={os.path.basename(ckpt)} "
            f"(best epoch {epoch}, val_ex {ex})")
        rc = run([sys.executable, "src/evaluate_spider.py",
                  "--checkpoint_dir", ckpt, "--model_type", "bitnet",
                  "--data_dir", DATA, "--spider_db_dir", DB,
                  "--output_dir", out, "--use_sample_manifest",
                  "--seed", "42", "--run_label", label])
        if rc == 0:
            done += 1
        else:
            FAILED.append(f"{label}: selection eval rc={rc}")
    log(f"\nSTAGE A: {done}/{len(SWEEP)} selection evals available")
    return done


# ---------------------------------------------------------------------------
# Stage B — selection table + best configuration
# ---------------------------------------------------------------------------

def stage_b(allow_partial=False):
    log("\n" + "=" * 70)
    log("  STAGE B — selection table")
    log("=" * 70)
    rows = []
    for label in SWEEP:
        p = os.path.join(RES, "b1", label, "eval_summary_val.json")
        if not _summary_ok(p):
            continue
        s = json.load(open(p))
        rep = selection_report(os.path.join(RUNS, label))
        epoch = None
        curve_best = None
        hist_p = os.path.join(RUNS, label, "eval_history.json")
        if os.path.isfile(hist_p):
            try:
                hist = json.load(open(hist_p))
                best_h = max(hist, key=lambda h: h.get("val_ex", -1))
                epoch = best_h.get("epoch")
                curve_best = best_h.get("val_ex")
            except Exception:
                pass
        # E78: decide the winner on B1's own per-epoch measurement when it
        # exists. The re-evaluation loads whatever adapter survived, which for
        # r4/r8 is not the best epoch; ranking by it would let a substitute
        # score decide the winner. The re-eval still supplies EM/details.
        score = curve_best if curve_best is not None else s.get("execution_accuracy")
        rows.append({
            "run": label,
            "rank": SWEEP[label][0],
            "modules": ("attn" if SWEEP[label][1] == ATTN else
                        "mlp" if SWEEP[label][1] == MLP else "all"),
            "lr": SWEEP[label][2],
            "val_ex": s.get("execution_accuracy"),
            "val_em": s.get("exact_match"),
            "best_epoch": epoch,
            "n": s.get("total_examples"),
            "ex_timeouts": s.get("ex_timeouts", 0),
            "db_missing": s.get("db_missing", 0),
            "selection_score": score,
            "selection_basis": ("b1_curve" if curve_best is not None
                                else "reeval"),
            # E64: say which weights produced this number. For runs whose
            # epoch-level save was lost, the surviving checkpoint is not the
            # best epoch and the row must not pretend otherwise.
            "checkpoint": os.path.basename(rep["path"]) if rep["path"] else None,
            "matches_best_epoch": rep["matches_best_epoch"],
            "actual_step": rep["actual_step"],
        })
    if not rows:
        log("STAGE B: no selection evals yet — run stage A first")
        return None

    # E44: a selection table built from a subset of the sweep is not a
    # selection. Every run that finished training must have been evaluated,
    # otherwise the "winner" can be the best of two survivors instead of the
    # best of nine.
    finished = [lbl for lbl in SWEEP
                if os.path.isfile(os.path.join(RUNS, lbl, "metrics.json"))]
    have = {r["run"] for r in rows}
    missing = [lbl for lbl in finished if lbl not in have]
    if missing:
        msg = (f"STAGE B: {len(missing)} finished run(s) have no selection eval: "
               f"{', '.join(missing)}")
        if not allow_partial:
            log(msg + "\n[stop] refusing to select on partial evidence "
                      "(pass --allow-partial to override)")
            return None
        log("[warn] " + msg)

    rows.sort(key=lambda r: (-(r.get("selection_score") if r.get("selection_score") is not None
                                 else (r.get("val_ex") or -1)), r["run"]))
    md = ["| run | rank | modules | lr | val EX | val EM | best epoch | n | timeouts | db-missing |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {r['rank']} | {r['modules']} | {r['lr']} | "
                  f"{r['val_ex']} | {r['val_em']} | {r['best_epoch']} | {r['n']} | "
                  f"{r['ex_timeouts']} | {r['db_missing']} |")
    best = rows[0]
    shown = best.get("selection_score") if best.get("selection_score") is not None else best["val_ex"]
    basis = best.get("selection_basis", "reeval")
    md += ["", f"**Selected:** `{best['run']}` — rank {best['rank']}, "
               f"{best['modules']}, lr {best['lr']}, val EX {shown}% "
               f"(selection basis: {basis})."]
    mismatched = [r for r in rows if not r.get("matches_best_epoch", True)]
    if mismatched:
        md += ["", "_Checkpoint note:_ the following runs were evaluated from "
               "their newest surviving checkpoint because the best-epoch save "
               "was lost when a runtime died; their numbers are not directly "
               "comparable to runs evaluated at their best epoch:"]
        md += [f"- `{r['run']}`: best epoch {r['best_epoch']} but measured "
               f"`{r['checkpoint']}`" for r in mismatched]
    out = os.path.join(RES, "selection.md")
    with open(out, "w") as f:
        f.write("# B1 Selection (locked 100-example val sample)\n\n"
                + "\n".join(md) + "\n")
    with open(os.path.join(RES, "selection.json"), "w") as f:
        json.dump({"rows": rows, "best": best}, f, indent=2)
    log("\n".join(md))
    log(f"\nSTAGE B: wrote {out}")
    return best


# ---------------------------------------------------------------------------
# Stage C — zero-shot baselines on full dev
# ---------------------------------------------------------------------------

def stage_c():
    log("\n" + "=" * 70)
    log("  STAGE C — zero-shot baselines on full dev (1034)")
    log("=" * 70)
    for mt in ("bitnet", "qwen_4bit"):
        out = os.path.join(RES, "b2", f"zero_shot_{mt}")
        if _summary_ok(os.path.join(out, "eval_summary_dev.json")):
            log(f"[skip] zero_shot_{mt}: summary exists")
            continue
        rc = run([sys.executable, "src/evaluate_spider.py",
                  "--checkpoint_dir", "/content/none", "--model_type", mt,
                  "--data_dir", DATA, "--spider_db_dir", DB,
                  "--output_dir", out, "--eval_split", "dev", "--max_examples", "0",
                  "--zero_shot", "--run_label", f"zero_shot_{mt}"])
        if rc != 0:
            FAILED.append(f"zero_shot_{mt}: rc={rc}")


# ---------------------------------------------------------------------------
# Stage D — finalist training (BitNet best x2 seeds, Qwen x3 seeds)
# ---------------------------------------------------------------------------

def stage_d(best):
    log("\n" + "=" * 70)
    log("  STAGE D — finalist training")
    log("=" * 70)
    rank, modules, lr = SWEEP[best["run"]]
    mods_name = ("attn" if modules == ATTN else "mlp" if modules == MLP else "all")

    for seed in SEEDS_FINAL:
        label = f"bitnet_best_{mods_name}_r{rank}_{lr}_seed{seed}"
        out = os.path.join(RUNS, label)
        if os.path.isfile(os.path.join(out, "metrics.json")):
            log(f"[skip] {label}: done")
            continue
        cmd = [sys.executable, "src/train_bitnet.py",
               "--rank", str(rank), "--target_modules", *modules,
               "--learning_rate", lr, "--seed", str(seed),
               "--output_dir", out, "--data_dir", DATA, "--spider_db_dir", DB]
        if os.path.isdir(out) and glob.glob(os.path.join(out, "checkpoint-[0-9]*")):
            cmd.append("--resume")
        rc = run(cmd)
        if rc != 0:
            FAILED.append(f"{label}: train rc={rc}")

    for seed in SEEDS_QWEN:
        label = f"qwen_4bit_seed{seed}"
        out = os.path.join(RUNS, label)
        if os.path.isfile(os.path.join(out, "metrics.json")):
            log(f"[skip] {label}: done")
            continue
        cmd = [sys.executable, "src/train_qwen.py",
               "--rank", "4", "--target_modules", *ATTN,
               "--learning_rate", "2e-4", "--seed", str(seed),
               "--output_dir", out, "--data_dir", DATA, "--spider_db_dir", DB]
        if os.path.isdir(out) and glob.glob(os.path.join(out, "checkpoint-[0-9]*")):
            cmd.append("--resume")
        rc = run(cmd)
        if rc != 0:
            FAILED.append(f"{label}: train rc={rc}")


# ---------------------------------------------------------------------------
# Stage E — full-dev evaluations for all finalists
# ---------------------------------------------------------------------------

def finalist_runs(best):
    """(run_label, model_type, seed) for every model needing a full-dev eval."""
    rank, modules, lr = SWEEP[best["run"]]
    mods_name = ("attn" if modules == ATTN else "mlp" if modules == MLP else "all")
    out = [(best["run"], "bitnet", 42)]
    for seed in SEEDS_FINAL:
        out.append((f"bitnet_best_{mods_name}_r{rank}_{lr}_seed{seed}", "bitnet", seed))
    for seed in SEEDS_QWEN:
        out.append((f"qwen_4bit_seed{seed}", "qwen_4bit", seed))
    return out


def stage_e(best):
    log("\n" + "=" * 70)
    log("  STAGE E — full-dev evaluations (1034 examples)")
    log("=" * 70)
    for label, mt, seed in finalist_runs(best):
        run_dir = os.path.join(RUNS, label)
        if not os.path.isfile(os.path.join(run_dir, "metrics.json")):
            log(f"[skip] {label}: training incomplete")
            # E42: skipping is legitimate on a partial rerun, but it must not
            # look like a complete finalist roster to any caller.
            FAILED.append(f"{label}: no metrics.json (not evaluated)")
            continue
        out = os.path.join(RES, "b2", label)
        if _summary_ok(os.path.join(out, "eval_summary_dev.json")):
            log(f"[skip] {label}: full-dev summary exists")
            continue
        ckpt, epoch, ex = model_ckpt_dir(label)
        log(f"[eval] {label} ({mt}, seed {seed}) ckpt={os.path.basename(ckpt)}")
        rc = run([sys.executable, "src/evaluate_spider.py",
                  "--checkpoint_dir", ckpt, "--model_type", mt,
                  "--data_dir", DATA, "--spider_db_dir", DB,
                  "--output_dir", out, "--eval_split", "dev", "--max_examples", "0",
                  "--seed", str(seed), "--run_label", label])
        if rc != 0:
            FAILED.append(f"{label}: full-dev eval rc={rc}")


# ---------------------------------------------------------------------------
# Stage F — statistics
# ---------------------------------------------------------------------------

def stage_f(best):
    log("\n" + "=" * 70)
    log("  STAGE F — significance + seed aggregation")
    log("=" * 70)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "stats_mod", os.path.join(REPO, "src", "stats.py"))
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)

    runs = finalist_runs(best)
    by_model = {"bitnet": [], "qwen_4bit": []}
    missing = []
    for label, mt, seed in runs:
        p = os.path.join(RES, "b2", label, "eval_summary_dev.json")
        if os.path.isfile(p):
            by_model[mt].append((label, json.load(open(p))))
        else:
            missing.append(label)
    if missing:
        # E42: aggregates over an incomplete roster are not the final numbers.
        log(f"[warn] stage F: {len(missing)} finalist(s) without full-dev "
            f"summary: {', '.join(missing)}")
        FAILED.append(f"stage F incomplete roster ({len(missing)} missing)")

    agg = {}
    for mt, items in by_model.items():
        if items:
            agg[mt] = st.aggregate_seeds([s for _, s in items],
                                         ["execution_accuracy", "exact_match"])
    if agg:
        with open(os.path.join(RES, "b2", "seed_aggregate.json"), "w") as f:
            json.dump(agg, f, indent=2)
        log(json.dumps(agg, indent=2))

    def first_result(mt):
        for label, _ in by_model[mt]:
            p = os.path.join(RES, "b2", label, "eval_results_dev.json")
            if os.path.isfile(p):
                return p
        return None

    a, b = first_result("bitnet"), first_result("qwen_4bit")
    if a and b:
        try:
            st.assert_pairable(a, b)
            res = {
                "a": a, "b": b,
                "bootstrap": st.paired_bootstrap(st.load_correctness(a),
                                                 st.load_correctness(b)),
                "randomization": st.approximate_randomization(
                    st.load_correctness(a), st.load_correctness(b)),
            }
            with open(os.path.join(RES, "b2", "stats_pair_best_qwen.json"), "w") as f:
                json.dump(res, f, indent=2)
            log(json.dumps(res, indent=2))
        except Exception as exc:  # noqa: BLE001
            log(f"[warn] pair test skipped: {exc}")
            # E42: a skipped significance test is a missing paper artifact, not
            # a success. Without this, B2 exits 0 with no stats_pair file.
            FAILED.append(f"pair test skipped: {exc}")
    else:
        log("[skip] pair test: need both models' dev results")


def preflight():
    """Read-only readiness report for a B2 launch (E63).

    Run this at done=9 before spending ~40 GPU-hours: it resolves the actual
    checkpoint each stage would load, shows which selection evals still need to
    run, and checks the data files the evaluator needs. Returns the report and
    a boolean "everything stage A needs is present".
    """
    runs = []
    ready = True
    warnings = []
    for label in SWEEP:
        run_dir = os.path.join(RUNS, label)
        has_metrics = os.path.isfile(os.path.join(run_dir, "metrics.json"))
        rep = selection_report(run_dir)
        ckpt = rep["path"]
        sel_eval = os.path.isfile(
            os.path.join(RES, "b1", label, "eval_summary_val.json"))
        if has_metrics and not ckpt:
            ready = False
        if has_metrics and ckpt and not rep["matches_best_epoch"]:
            warnings.append(
                f"{label}: best epoch {rep['epoch']} is step "
                f"{rep['expected_step']} but only step {rep['actual_step']} "
                f"({os.path.basename(ckpt)}) is available")
        runs.append({
            "run": label,
            "trained": has_metrics,
            "checkpoint": os.path.basename(ckpt) if ckpt else None,
            "best_epoch": rep["epoch"],
            "best_val_ex": rep["val_ex"],
            "actual_step": rep["actual_step"],
            "matches_best_epoch": rep["matches_best_epoch"],
            "selection_eval": sel_eval,
        })

    data = {name: os.path.isfile(os.path.join(DATA, name)) for name in
            ("val_sample_100.jsonl", "spider_dev.jsonl")}
    db_ok = os.path.isdir(DB)
    trained = [r for r in runs if r["trained"]]
    to_eval = [r["run"] for r in trained if not r["selection_eval"]]

    selection = None
    sel_path = os.path.join(RES, "selection.json")
    if os.path.isfile(sel_path):
        try:
            selection = json.load(open(sel_path)).get("best")
        except Exception:  # noqa: BLE001
            selection = None

    report = {
        "b1_trained": len(trained),
        "b1_expected": len(SWEEP),
        "selection_evals_pending": to_eval,
        "data": data,
        "db_dir": db_ok,
        "selection_on_disk": selection,
        "finalists_when_selected": (
            [r[0] for r in finalist_runs(selection)] if selection else None),
        "checkpoint_warnings": warnings,
        "runs": runs,
    }
    log("PREFLIGHT:\n" + json.dumps(report, indent=2))
    for w in warnings:
        log(f"[warn] {w}")
    ok = len(trained) == len(SWEEP) and all(data.values()) and db_ok and \
        all(r["checkpoint"] for r in trained)
    log("\n" + ("READY: all nine runs trained with loadable checkpoints; "
                f"{len(to_eval)} selection eval(s) to run first."
                if ok else
                "NOT READY: see the run rows above (missing metrics.json, "
                "missing checkpoint, or missing data file)."))
    return report, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["plan", "A", "B", "C", "D", "E", "F", "all"])
    ap.add_argument("--allow-partial", action="store_true",
                    help="accept a selection table that is missing runs which "
                         "already have metrics.json (default: refuse)")
    args = ap.parse_args()
    if args.stage == "plan":
        _report, ok = preflight()
        return 0 if ok else 2
    ensure_dirs()
    best = None
    selection_on_disk = os.path.join(RES, "selection.json")

    if args.stage in ("A", "all"):
        stage_a()
        if args.stage == "A":
            # E77: a single-stage invocation must not fall through to the
            # "no selection yet" gate and exit 1 after doing its work.
            return 1 if FAILED else 0
    if args.stage in ("B", "all"):
        best = stage_b(allow_partial=args.allow_partial)
        # E44: in `all` mode a failed/incomplete selection must stop the run.
        # Previously a stale selection.json from an earlier session was loaded
        # silently and stage D trained finalists for the wrong config, then
        # reported DONE.
        if best is None:
            log("\n[stop] stage B produced no selection — refusing to continue "
                "into C/D/E/F with a config that is not supported by this run's "
                "selection evidence")
            return 1
        if args.stage == "B":
            return 1 if FAILED else 0

    if best is None and args.stage in ("D", "E", "F"):
        # Explicit single-stage invocation may reuse a previous selection.
        if os.path.isfile(selection_on_disk):
            best = json.load(open(selection_on_disk)).get("best")
            if best:
                log(f"[info] using selection.json best={best.get('run')}")

    if args.stage in ("C", "all"):
        stage_c()
        if args.stage == "C":
            return 1 if FAILED else 0
    if best is None:
        log("\n[stop] no selection (stage B) yet — run stages A+B first")
        return 1
    if args.stage in ("D", "all"):
        stage_d(best)
    if args.stage in ("E", "all"):
        stage_e(best)
    if args.stage in ("F", "all"):
        stage_f(best)
    if FAILED:
        log("\n[failed] " + "; ".join(FAILED))
        return 1
    log(f"\nDONE stage={args.stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

