#!/usr/bin/env python3
"""Phase-3 orchestrator (Contribution B): multi-task transfer of the recipe.

Spec §9: does the ternary LoRA recipe transfer to other structured tasks, or
is it an artifact of Text-to-SQL? Two tasks, both models, identical discipline.

Stages
  data      build CoNLL-2003-as-JSON and Banking77 sets (src/prepare_tasks.py)
  train     mini-grid rank {4,16} x modules {attn,all} at lr 1e-4, seed 42,
            for each (task, model)
  eval-val  score seed-42 grid configs on the task validation split (selection)
  winners   train the val-selected winner configs with seeds 123/456
  eval-test score winner configs (seeds 42/123/456) on the test split
  extraction: entity-level micro F1; classification: accuracy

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
import re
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
        "n_winner_seed_jobs": len(TASKS) * len(MODELS) * len(WINNER_SEEDS),
        "n_zero_shot_jobs": len(TASKS) * len(MODELS),
        "zero_shot_jobs": [f"{t}/{m}" for t in TASKS for m in MODELS],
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
    """Evaluation checkpoint for a finished Phase-3 run.

    Phase-3 has no per-epoch task-EX callback (the Spider val sample is not
    applicable to extraction/classification), so ``select_eval_checkpoint``
    falls through to the run's ``final/`` adapter (or latest complete
    checkpoint). Configuration selection is done on the task validation split
    by ``winner_configs``; no best-epoch selection is claimed.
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


def _valid_phase3_audit(audit):
    """True only for a seed-locked, all-label Phase-3 data audit (E110)."""
    cls = (audit or {}).get("classification") or {}
    n = cls.get("n_labels")
    return bool(
        n and cls.get("sampling_seed") is not None
        and cls.get("train_sampling") == "seeded random sample"
        and cls.get("test_sampling") == "full test split"
        and cls.get("n_train_labels_seen") == n
        and cls.get("n_test_labels_seen") == n)


def stage_data():
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, "tasks_audit.json")
    need_build = not os.path.isfile(out)
    if not need_build:
        try:
            existing = json.load(open(out, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing = None
        if not _valid_phase3_audit(existing):
            log("[rebuild] stale/invalid tasks_audit.json (missing seed-locked "
                "all-label Banking77 sampling metadata) — rebuilding data")
            need_build = True
    if need_build:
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

    missing = [t for t, cfg in TASKS.items()
               if not os.path.isfile(os.path.join(DATA, cfg["train"]))]
    if missing:
        # E46: previously this returned "complete" with zero jobs.
        FAILED.append(f"missing task data: {', '.join(missing)}")
        log(f"[stop] task data missing for: {', '.join(missing)}")
        return False

    audit = json.load(open(out, encoding="utf-8"))
    if not _valid_phase3_audit(audit):
        FAILED.append("invalid Banking77 sampling audit")
        log("[stop] tasks_audit.json does not certify seeded all-label "
            "Banking77 sampling (train 5000 + full 3080 test); refusing to run.")
        return False
    log(json.dumps(audit, indent=2))

    for task in TASKS:
        info = build_task_splits(task, DATA)
        log(f"task splits {task}: {info}")
    return True


def job_dir(task, model, rank, mods, seed):
    return os.path.join(RUNS, f"{task}_{model}_r{rank}_{mods}_seed{seed}")


WINNER_SEEDS = (123, 456)


def _run_task_job(task, model, rank, mods, seed):
    """One training job; returns True when the run has metrics.json (E84)."""
    cfg = TASKS[task]
    out = job_dir(task, model, rank, mods, seed)
    if os.path.isfile(os.path.join(out, "metrics.json")):
        log(f"[skip] {os.path.basename(out)} done")
        return True
    script = ("src/train_bitnet.py" if model == "bitnet"
              else "src/train_qwen.py")
    cmd = [sys.executable, "-u", script,
           "--rank", str(rank),
           "--target_modules", *(ATTN if mods == "attn" else ALL),
           "--learning_rate", "1e-4" if model == "bitnet" else "2e-4",
           "--seed", str(seed),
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
    return rc == 0


def stage_train(limit=None):
    os.makedirs(RUNS, exist_ok=True)
    n = 0
    for task, cfg in TASKS.items():
        train_file = os.path.join(DATA, cfg["train"])
        if not os.path.isfile(train_file):
            log(f"[skip] {task}: no {train_file}")
            FAILED.append(f"{task}: missing {train_file}")
            continue
        for model in MODELS:
            for rank, mods in GRID:
                _run_task_job(task, model, rank, mods, 42)
                n += 1
                if limit and n >= limit:
                    return


def winner_configs():
    """Per (task, model): the seed-42 grid config with the best VALIDATION metric.

    Reads phase3_val_metrics.json (validation split, seed-42 subset). Test
    metrics are never used for selection.
    """
    res = os.path.join(RES, "phase3_val_metrics.json")
    if not os.path.isfile(res):
        return {}
    metric_key = {"extraction": "entity_f1", "classification": "accuracy"}
    try:
        rows = json.load(open(res))
    except Exception:  # noqa: BLE001
        return {}
    best = {}
    for r in rows:
        if r.get("seed") != 42 or r.get("model") is None:
            continue
        task = r.get("task")
        if task not in metric_key:
            continue
        val = r.get(metric_key[task])
        if val is None:
            continue
        key = (task, r["model"])
        if key not in best or val > best[key][0]:
            best[key] = (val, r.get("rank"), r.get("mods"), r.get("run"))
    return {f"{t}/{m}": {"metric": v[0], "rank": v[1], "mods": v[2], "run": v[3]}
            for (t, m), v in best.items()}


def stage_winners(seeds=WINNER_SEEDS):
    """Train the winning seed-42 config with seeds 123/456 (spec §9, E84)."""
    winners = winner_configs()
    if not winners:
        log("[skip] winners: no seed-42 eval metrics yet — run train+eval first")
        FAILED.append("winners: no seed-42 metrics to select from")
        return
    log("winners: " + json.dumps(winners, indent=2))
    for key in sorted(winners):
        task, model = key.split("/")
        w = winners[key]
        for seed in seeds:
            _run_task_job(task, model, w["rank"], w["mods"], seed)


_RUN_LABEL_RE = re.compile(
    r"^(?P<task>[a-z0-9]+)_(?P<model>.+?)_r(?P<rank>\d+)"
    r"_(?P<mods>attn|all|mlp)_seed(?P<seed>\d+)$")


def parse_run_label(label):
    """'{task}_{model}_r{rank}_{mods}_seed{seed}' -> dict, or None.

    Model names contain underscores (e.g. ``qwen_4bit``), so splitting on
    ``_`` breaks Qwen labels; use a regex anchored on the rank/mods/seed tail.
    """
    m = _RUN_LABEL_RE.match(label or "")
    if not m:
        return None
    out = m.groupdict()
    out["rank"] = int(out["rank"])
    out["seed"] = int(out["seed"])
    return out


def _select_examples(rows, max_examples, seed=42):
    """Deterministic seed-locked subset of task rows for eval."""
    import random
    if not max_examples or max_examples >= len(rows):
        return rows
    rng = random.Random(int(seed))
    idx = sorted(rng.sample(range(len(rows)), int(max_examples)))
    return [rows[i] for i in idx]


def _task_examples(task, split, max_examples):
    """Rows for selection (val split from task_splits) or final test split."""
    if split == "val":
        path = os.path.join(DATA, "task_splits", task, "spider_val.jsonl")
    else:
        path = os.path.join(DATA, TASKS[task]["test"])
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in open(path, encoding="utf-8")
            if line.strip()]
    return _select_examples(rows, max_examples, seed=42)


def _run_matches_winner(label, task, model, winners):
    """True when this run's (rank, mods) is the val-selected winner config."""
    w = winners.get(f"{task}/{model}")
    if not w:
        return False
    parsed = parse_run_label(label) or {}
    return (parsed.get("rank") == w.get("rank")
            and parsed.get("mods") == w.get("mods"))


def stage_eval(max_examples=None, split="test"):
    """Score task runs on the task's own metric (E47), split-disciplined.

    Selection uses the task validation split (spider_val.jsonl from
    task_splits, seed-42 subset) for the seed-42 grid; the test split is
    scored only for the val-selected winner configurations (seeds 42/123/456)
    so model/config selection never peeks at test metrics.
    """
    os.makedirs(RES, exist_ok=True)
    if max_examples is None:
        max_examples = 100 if split == "val" else 200
    winners = winner_configs() if split == "test" else {}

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
        parsed = parse_run_label(label) or {}
        model_type = ("bitnet" if label.split("_")[1] == "bitnet"
                      else "qwen_4bit")
        if split == "val" and parsed.get("seed") != 42:
            continue
        if split == "test" and not _run_matches_winner(
                label, task, parsed.get("model"), winners):
            continue
        summary_name = (f"{label}_task_eval.json" if split == "test"
                        else f"{label}_task_eval_val.json")
        summary_path = os.path.join(RES, summary_name)
        if os.path.isfile(summary_path):
            rows.append(json.load(open(summary_path)))
            continue

        ckpt = best_checkpoint(out)
        if ckpt is None:
            FAILED.append(f"{label}: no usable checkpoint for eval")
            continue
        if loaded_for != (model_type, ckpt):
            # E84: free the previous model before loading the next one.
            if model is not None:
                del model
                model = tokenizer = None
                try:
                    import gc
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            model, tokenizer = _load_eval_model(ckpt, model_type)
            loaded_for = (model_type, ckpt)

        try:
            examples = _task_examples(task, split, max_examples)
        except FileNotFoundError as exc:
            FAILED.append(f"{label}: missing eval data {exc}")
            continue

        metric, records = _score_examples(
            task, model, tokenizer, model_type, examples)

        row = {"run": label, "task": task, "checkpoint": ckpt,
               "checkpoint_selection_basis":
                   "final-epoch artifact (Phase-3 has no per-epoch task-EX "
                   "callback; config chosen on val split)",
               "split": split, "n_examples": len(examples),
               "model": parsed.get("model"), "rank": parsed.get("rank"),
               "mods": parsed.get("mods"), "seed": parsed.get("seed"),
               **metric}
        results_path = summary_path[:-5] + "_results.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2)
        rows.append(row)
        log(f"[eval:{split}] {label}: {json.dumps(metric)}")

    out_name = ("phase3_metrics.json" if split == "test"
                else "phase3_val_metrics.json")
    with open(os.path.join(RES, out_name), "w") as f:
        json.dump(rows, f, indent=2)
    if not rows:
        FAILED.append(f"phase3: no run produced {split} task metrics")
    log(f"phase3: {len(rows)} run(s) scored ({split}) -> {RES}/{out_name}")


def _import_prepare_tasks():
    import importlib.util
    src = os.path.join(REPO, "src", "prepare_tasks.py")
    for cand in (src,
                 os.path.join(_HERE, "..", "src", "prepare_tasks.py"),
                 os.path.join(_HERE, "src", "prepare_tasks.py")):
        if os.path.isfile(cand):
            src = os.path.abspath(cand)
            break
    spec = importlib.util.spec_from_file_location("prepare_tasks", src)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    return pt


def _classification_labels(examples):
    """All 77 labels from the prompt schema, falling back to gold labels."""
    if examples:
        m = re.search(r"### Schema:\nOne of: (.+?)\n\n### Input:",
                      examples[0].get("prompt", ""), re.S)
        if m:
            labels = [x.strip() for x in m.group(1).split(",") if x.strip()]
            if labels:
                return labels
    return sorted({e["gold"] for e in examples})


def _score_examples(task, model, tokenizer, model_type, examples):
    """Generate and score one task evaluation, returning (metric, records).

    Records keep per-example gold/pred/raw generations so failure-mode
    analysis and paired tests do not require re-running the GPU.
    """
    pt = _import_prepare_tasks()
    labels = (_classification_labels(examples)
              if task == "classification" else None)
    gold_pairs, ext_gold, ext_pred, records = [], [], [], []
    for i, ex in enumerate(examples):
        generated = _generate(model, tokenizer, model_type, ex["prompt"],
                              task=task)
        if task == "extraction":
            gold_ents = json.loads(ex["gold"]).get("entities", [])
            pred_ents = pt.parse_extraction_prediction(generated)
            ext_gold.append(gold_ents)
            ext_pred.append(pred_ents)
            records.append({"idx": i, "input": ex.get("input_text"),
                            "gold": gold_ents, "pred": pred_ents,
                            "generated": generated, "parse_ok":
                                pred_ents is not None})
        else:
            pred = pt.parse_classification_prediction(generated, labels)
            gold_pairs.append((ex["gold"], pred))
            records.append({"idx": i, "input": ex.get("input_text"),
                            "gold": ex["gold"], "pred": pred,
                            "generated": generated,
                            "parse_ok": pred is not None})
    if task == "extraction":
        metric = pt.entity_micro_prf(ext_gold, ext_pred)
    else:
        metric = pt.classification_accuracy(gold_pairs)
    return metric, records


def stage_zero_shot(max_examples=None):
    """Zero-shot base task baselines for the adaptation-delta table.

    Evaluated on the same task test split (seed-42 200-example subset) as the
    fine-tuned winners; never used for config selection.
    """
    import gc
    os.makedirs(RES, exist_ok=True)
    if max_examples is None:
        max_examples = 200
    rows = []
    model = tokenizer = None
    for task in TASKS:
        try:
            examples = _task_examples(task, "test", max_examples)
        except FileNotFoundError as exc:
            FAILED.append(f"zero-shot {task}: missing eval data {exc}")
            continue
        for model_type in ("bitnet", "qwen_4bit"):
            name = f"phase3_zero_shot_{task}_{model_type}.json"
            summary_path = os.path.join(RES, name)
            results_path = summary_path[:-5] + "_results.json"
            if os.path.isfile(summary_path):
                rows.append(json.load(open(summary_path)))
                continue
            if model is not None:
                del model
                model = tokenizer = None
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            try:
                model, tokenizer = _load_eval_model(
                    "", model_type, zero_shot=True)
                metric, records = _score_examples(
                    task, model, tokenizer, model_type, examples)
            except Exception as exc:  # noqa: BLE001
                FAILED.append(f"zero-shot {task}/{model_type}: "
                              f"{type(exc).__name__}: {exc}")
                model = tokenizer = None
                continue
            row = {"run": f"{task}_{model_type}_zero_shot", "task": task,
                   "model": model_type, "zero_shot": True, "split": "test",
                   "checkpoint": None, "rank": None, "mods": None,
                   "seed": None, "n_examples": len(examples), **metric}
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(row, f, indent=2)
            rows.append(row)
            log(f"[zero-shot] {task}/{model_type}: {json.dumps(metric)}")
    with open(os.path.join(RES, "phase3_zero_shot.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    if not rows:
        FAILED.append("phase3: no zero-shot task metrics produced")
    log(f"phase3: {len(rows)} zero-shot run(s) scored -> "
        f"{RES}/phase3_zero_shot.json")


def _load_eval_model(checkpoint_dir, model_type, zero_shot=False):
    """Lazy import so --stage plan/train never pays for torch."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evaluate_spider", os.path.join(REPO, "src", "evaluate_spider.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    base_dir = None
    if zero_shot and model_type == "bitnet" and os.path.isdir(
            "/content/bitnet_bf16"):
        base_dir = "/content/bitnet_bf16"
    return ev.load_model(checkpoint_dir, model_type, zero_shot=zero_shot,
                         engine="eager", base_model_dir=base_dir)


def _json_object_complete(text):
    """True once *text* contains a balanced top-level JSON object.

    Extraction outputs are nested JSON (``{"entities": [{"text": ..., "type":
    ...}]}``); stopping at the first ``}`` truncates the first entity object
    and makes every prediction unparsable (E117).
    """
    s = text or ""
    start = s.find("{")
    if start < 0:
        return False
    depth = 0
    in_str = False
    esc = False
    for ch in s[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
            if depth < 0:
                return False
    return False


def _make_stop_criteria(tokenizer, prompt_len, task):
    """Stop generation at the task's first structural boundary (spec §9.3)."""
    if task not in ("extraction", "classification"):
        return None
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:  # noqa: BLE001
        return None

    class _TaskStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            try:
                text = tokenizer.decode(input_ids[0][prompt_len:],
                                        skip_special_tokens=True)
            except Exception:  # noqa: BLE001
                return False
            if task == "extraction":
                return _json_object_complete(text)
            return "\n" in text

    return StoppingCriteriaList([_TaskStop()])


def _generate(model, tokenizer, model_type, prompt, max_new_tokens=None,
              task=None):
    import torch
    if max_new_tokens is None:
        max_new_tokens = {"extraction": 320, "classification": 32}.get(task, 64)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    # E66: `pad_token_id or eos_token_id` treats pad id 0 as absent and would
    # pass eos instead; check for None explicitly.
    pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
              else tokenizer.eos_token_id)
    gen_kw = {"max_new_tokens": max_new_tokens, "do_sample": False,
              "num_beams": 1, "pad_token_id": pad_id}
    stop = _make_stop_criteria(tokenizer, enc["input_ids"].shape[1], task)
    if stop is not None:
        gen_kw["stopping_criteria"] = stop
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw)
    new = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True)


def main():
    if os.environ.get("ARGS"):
        import shlex
        sys.argv = [sys.argv[0]] + shlex.split(os.environ["ARGS"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["plan", "data", "train", "eval-val",
                             "eval-test", "eval", "winners", "zero-shot",
                             "all"])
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
    if args.stage in ("eval-val", "all"):
        stage_eval(split="val")
    if args.stage in ("winners", "all"):
        stage_winners()
    if args.stage in ("eval", "eval-test", "all"):
        # seed-123/456 winners + seed-42 winner evaluated on the test split
        stage_eval(split="test")
    if args.stage in ("zero-shot", "all"):
        stage_zero_shot()
    if FAILED:
        log("\n[failed] " + "; ".join(FAILED))
        return 1
    log("\nPhase-3 stage complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
