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
from checkpoint_select import select_eval_checkpoint  # noqa: E402

REPO = "/content/bitnet_v2"
DATA = "/content/data"
RES = "/content/results/phase3"
RUNS = "/content/runs_phase3"

# Failures collected so the phase cannot report success after a crash (E42).
FAILED = []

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


def best_checkpoint(run_dir):
    """Evaluate the best-val-EX epoch (E55: shared selector).

    Kept as a thin wrapper so the Phase-3 code path and its tests stay readable.
    """
    path, _epoch, _ex = select_eval_checkpoint(run_dir)
    return path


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
        rc = run([sys.executable, "-u", "src/prepare_tasks.py", "--output_dir", DATA])
        if rc != 0:
            FAILED.append(f"prepare_tasks rc={rc}")
            log("[stop] multi-task data build failed; Phase-3 cannot train. "
                "Fix the loader before spending GPU time.")
            return False
    if not os.path.isfile(out):
        FAILED.append("tasks_audit.json missing")
        log("[stop] prepare_tasks produced no tasks_audit.json")
        return False
    log(json.dumps(json.load(open(out)), indent=2))

    missing = [t for t, cfg in TASKS.items()
               if not os.path.isfile(os.path.join(DATA, cfg["train"]))]
    if missing:
        # E46: previously this returned "complete" with zero jobs.
        FAILED.append(f"missing task data: {', '.join(missing)}")
        log(f"[stop] task data missing for: {', '.join(missing)}")
        return False

    for task in TASKS:
        info = build_task_splits(task, DATA)
        log(f"task splits {task}: {info}")
    return True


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
                rc = run(cmd)
                if rc != 0:
                    FAILED.append(f"{os.path.basename(out)}: rc={rc}")
                n += 1
                if limit and n >= limit:
                    return


def stage_eval(max_examples=200):
    """Score finished task runs with the task's own metric (E47).

    Previously this wrote ``"status": "trained (eval requires the generation
    harness)"`` -- sixteen training jobs produced adapters and zero task
    numbers, so contribution B was unanswerable while looking done. This
    generates on the held-out task test split and scores with the same
    functions the data builder defines.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "prepare_tasks", os.path.join(REPO, "src", "prepare_tasks.py"))
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    os.makedirs(RES, exist_ok=True)

    rows = []
    model = tokenizer = None
    loaded_for = None
    for out in sorted(glob.glob(os.path.join(RUNS, "*"))):
        label = os.path.basename(out)
        if not os.path.isdir(out):
            continue
        task = label.split("_", 1)[0]
        if task not in TASKS or not os.path.isfile(os.path.join(out, "metrics.json")):
            continue
        summary_path = os.path.join(RES, f"{label}_task_eval.json")
        if os.path.isfile(summary_path):
            rows.append(json.load(open(summary_path)))
            continue

        ckpt = best_checkpoint(out)
        if ckpt is None:
            FAILED.append(f"{label}: no usable checkpoint for eval")
            continue
        model_type = "bitnet" if label.split("_")[1] == "bitnet" else "qwen_4bit"
        if loaded_for != (model_type, ckpt):
            model, tokenizer = _load_eval_model(ckpt, model_type)
            loaded_for = (model_type, ckpt)

        test_file = os.path.join(DATA, TASKS[task]["test"])
        examples = [json.loads(line) for line in open(test_file, encoding="utf-8")]
        examples = examples[:max_examples]
        labels = sorted({e["gold"] for e in examples}) if task == "classification" else None

        gold_pairs, ext_gold, ext_pred = [], [], []
        for ex in examples:
            generated = _generate(model, tokenizer, model_type, ex["prompt"])
            if task == "extraction":
                ext_gold.append(json.loads(ex["gold"]).get("entities", []))
                ext_pred.append(pt.parse_extraction_prediction(generated))
            else:
                gold_pairs.append((ex["gold"],
                                   pt.parse_classification_prediction(generated, labels)))

        if task == "extraction":
            per = [pt.entity_prf(g, p) for g, p in zip(ext_gold, ext_pred)]
            metric = {"entity_f1": round(sum(m["f1"] for m in per) / len(per), 4),
                      "precision": round(sum(m["precision"] for m in per) / len(per), 4),
                      "recall": round(sum(m["recall"] for m in per) / len(per), 4)}
        else:
            metric = pt.classification_accuracy(gold_pairs)

        row = {"run": label, "task": task, "checkpoint": ckpt,
               "n_examples": len(examples), **metric}
        with open(summary_path, "w") as f:
            json.dump(row, f, indent=2)
        rows.append(row)
        log(f"[eval] {label}: {json.dumps(metric)}")

    with open(os.path.join(RES, "phase3_metrics.json"), "w") as f:
        json.dump(rows, f, indent=2)
    if not rows:
        FAILED.append("phase3: no run produced task metrics")
    log(f"phase3: {len(rows)} run(s) scored -> {RES}/phase3_metrics.json")


def _load_eval_model(checkpoint_dir, model_type):
    """Lazy import so --stage plan/train never pays for torch."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evaluate_spider", os.path.join(REPO, "src", "evaluate_spider.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev.load_model(checkpoint_dir, model_type, engine="eager")


def _generate(model, tokenizer, model_type, prompt, max_new_tokens=64):
    import torch
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    # E66: `pad_token_id or eos_token_id` treats pad id 0 as absent and would
    # pass eos instead; check for None explicitly.
    pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
              else tokenizer.eos_token_id)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens,
                             do_sample=False, num_beams=1,
                             pad_token_id=pad_id)
    new = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True)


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
        if not stage_data():
            return 1
    if args.stage in ("train", "all"):
        stage_train(limit=args.limit)
    if args.stage in ("eval", "all"):
        stage_eval()
    if FAILED:
        log("\n[failed] " + "; ".join(FAILED))
        return 1
    log("\nPhase-3 stage complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
