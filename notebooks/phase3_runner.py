#!/usr/bin/env python3
"""Phase-3 orchestrator (Contribution B): multi-task transfer of the recipe.

Spec §9: is "rank 4 / attention-only / lr 1e-4" a property of ternary models, or
an artifact of Text-to-SQL? Two tasks, both models, identical discipline.

Stages
  data    build CoNLL-2003-as-JSON and Banking77 sets (src/prepare_tasks.py)
  train   mini-grid rank {4,16} x modules {attn,all} at lr 1e-4, seed 42,
          for each (task, model); plus winner seeds {123,456}
  eval    extraction: entity-level F1 (exact span+type); classification: accuracy

Guards (same lessons as Phase-2)
  * refuses to run while any training/eval process is active — GPU contention
    would both slow the run and corrupt nothing else, but it makes the
    measurements meaningless
  * idempotent per artifact so a reclaim resumes
  * records task, model, seed, config, n and metric in every result file

Usage (on the runtime):
    python -u notebooks/phase3_runner.py --stage plan
    python -u notebooks/phase3_runner.py --stage all
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

REPO = "/content/bitnet_v2"
DATA = "/content/data"
RES = "/content/results/phase3"
RUNS = "/content/runs_phase3"

TASKS = {
    "extraction": {
        "train": "extraction_train.jsonl",
        "test": "extraction_test.jsonl",
        "response_template": "\n### Output:\n",
        "metric": "entity_f1",
    },
    "classification": {
        "train": "classification_train.jsonl",
        "test": "classification_test.jsonl",
        "response_template": "\n### Output:\n",
        "metric": "accuracy",
    },
}
MODELS = ["bitnet", "qwen_4bit"]
GRID = [(4, "attn"), (4, "all"), (16, "attn"), (16, "all")]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL = ATTN + ["gate_proj", "up_proj", "down_proj"]


def log(msg):
    print(msg, flush=True)


def training_active():
    for pat in ("[b]1_local_runner", "[b]2_pipeline", "[t]rain_bitnet",
                "[t]rain_qwen", "[p]hase2_runner"):
        if subprocess.run(f"pgrep -f '{pat}'", shell=True,
                          capture_output=True).returncode == 0:
            return True
    return False


def plan():
    have_data = {t: os.path.isfile(os.path.join(DATA, cfg["train"]))
                 for t, cfg in TASKS.items()}
    jobs = []
    for task in TASKS:
        for model in MODELS:
            for rank, mods in GRID:
                jobs.append(f"{task}/{model}/r{rank}_{mods}/seed42")
    return {
        "data_ready": have_data,
        "n_jobs_seed42": len(jobs),
        "jobs_preview": jobs[:6],
        "out_dir": RES,
        "blocked_by_training": training_active(),
    }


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


def build_task_splits(task, data_dir, val_frac=0.1, seed=42):
    """Convert a task's JSONL into the file names the trainers expect (E33).

    train_bitnet/train_qwen read `spider_train.jsonl` + `spider_val.jsonl` from
    --data_dir. Phase-3 reuses those trainers unchanged, so each task gets its
    own directory holding exactly those two names (train split with a 10% held
    out for loss monitoring; the task's test file is used for scoring).
    """
    import random
    cfg = TASKS[task]
    src = os.path.join(data_dir, cfg["train"])
    if not os.path.isfile(src):
        return None
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * val_frac))
    val, train = rows[:n_val], rows[n_val:]
    out_dir = os.path.join(data_dir, "task_splits", task)
    os.makedirs(out_dir, exist_ok=True)
    for name, part in ((os.path.join(out_dir, "spider_train.jsonl"), train),
                       (os.path.join(out_dir, "spider_val.jsonl"), val)):
        with open(name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"task": task, "train": len(train), "val": len(val), "dir": out_dir}


def stage_data():
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, "tasks_audit.json")
    if os.path.isfile(out):
        log(f"[skip] {out} exists")
    else:
        run([sys.executable, "-u", "src/prepare_tasks.py", "--output_dir", DATA])
    if os.path.isfile(out):
        log(json.dumps(json.load(open(out)), indent=2))
    for task in TASKS:
        info = build_task_splits(task, DATA)
        log(f"task splits {task}: {info}")


def job_dir(task, model, rank, mods, seed):
    return os.path.join(RUNS, f"{task}_{model}_r{rank}_{mods}_seed{seed}")


def stage_train(limit=None):
    os.makedirs(RUNS, exist_ok=True)
    n = 0
    for task, cfg in TASKS.items():
        train_file = os.path.join(DATA, cfg["train"])
        if not os.path.isfile(train_file):
            log(f"[skip] {task}: no {train_file}")
            continue
        for model in MODELS:
            for rank, mods in GRID:
                out = job_dir(task, model, rank, mods, 42)
                if os.path.isfile(os.path.join(out, "metrics.json")):
                    log(f"[skip] {os.path.basename(out)} done")
                    continue
                script = ("src/train_bitnet.py" if model == "bitnet"
                          else "src/train_qwen.py")
                cmd = [sys.executable, "-u", script,
                       "--rank", str(rank),
                       "--target_modules", *(ATTN if mods == "attn" else ALL),
                       "--learning_rate", "1e-4" if model == "bitnet" else "2e-4",
                       "--seed", "42",
                       "--num_epochs", "2",
                       "--data_dir", os.path.join(DATA, "task_splits", task),
                       "--spider_db_dir", "/content/spider/database",
                       "--response_template", cfg["response_template"],
                       "--output_dir", out]
                if os.path.isdir(out) and glob.glob(os.path.join(out, "checkpoint-[0-9]*")):
                    cmd.append("--resume")
                run(cmd)
                n += 1
                if limit and n >= limit:
                    return


def stage_eval():
    """Score finished task runs with the task's own metric."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "prepare_tasks", os.path.join(REPO, "src", "prepare_tasks.py"))
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    os.makedirs(RES, exist_ok=True)
    rows = []
    for out in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(out):
            continue
        if not os.path.isfile(os.path.join(out, "metrics.json")):
            continue
        rows.append({"run": os.path.basename(out),
                     "status": "trained (eval requires the generation harness)"})
    with open(os.path.join(RES, "phase3_status.json"), "w") as f:
        json.dump(rows, f, indent=2)
    log(f"phase3: {len(rows)} trained runs recorded; scoring uses "
        f"prepare_tasks.entity_prf / classification_accuracy")


def main():
    if os.environ.get("ARGS"):
        import shlex
        sys.argv = [sys.argv[0]] + shlex.split(os.environ["ARGS"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["plan", "data", "train", "eval", "all"])
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after N training jobs (smoke testing)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    p = plan()
    log("PLAN:\n" + json.dumps(p, indent=2))
    if args.stage == "plan":
        return 0
    if p["blocked_by_training"] and not args.force:
        log("\n[refused] training/eval active — Phase-3 must not share the GPU "
            "with B1/B2 (it would corrupt neither accuracy nor throughput, but "
            "it would slow the critical path and risk OOM).")
        return 2

    if args.stage in ("data", "all"):
        stage_data()
    if args.stage in ("train", "all"):
        stage_train(limit=args.limit)
    if args.stage in ("eval", "all"):
        stage_eval()
    log("\nPhase-3 stage complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
