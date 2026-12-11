#!/usr/bin/env python3
"""B1 sweep runner for a Colab runtime driven over SSH (no Google Drive).

Same idempotent semantics as notebooks/b1_session_cell.py but rooted on the
runtime's local disk (faster than Drive FUSE, and Drive needs interactive
OAuth which SSH can't provide).

Usage (on the runtime):
    cd /content/bitnet_v2 && nohup python -u notebooks/b1_local_runner.py \
        > /content/runs/b1_batch.log 2>&1 &

Skips labels that already have metrics.json; resumes interrupted ones from
their latest checkpoint-N. Writes a machine-readable status file.
"""
import json
import os
import subprocess
import sys
import time

REPO = "/content/bitnet_v2"
DATA = "/content/data"
DB = "/content/spider/database"
RUNS = "/content/runs"
STATUS = os.path.join(RUNS, "b1_status.json")

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

SWEEP = [
    ("bitnet_r4_all_lr1e4",  dict(rank=4,  target_modules=ALL,  learning_rate="1e-4")),
    ("bitnet_r8_all_lr1e4",  dict(rank=8,  target_modules=ALL,  learning_rate="1e-4")),
    ("bitnet_r16_all_lr1e4", dict(rank=16, target_modules=ALL,  learning_rate="1e-4")),
    ("bitnet_r32_all_lr1e4", dict(rank=32, target_modules=ALL,  learning_rate="1e-4")),
    ("bitnet_r4_attn_lr1e4", dict(rank=4,  target_modules=ATTN, learning_rate="1e-4")),
    ("bitnet_r4_mlp_lr1e4",  dict(rank=4,  target_modules=MLP,  learning_rate="1e-4")),
    ("bitnet_r4_attn_lr5e5", dict(rank=4,  target_modules=ATTN, learning_rate="5e-5")),
    ("bitnet_r4_attn_lr2e4", dict(rank=4,  target_modules=ATTN, learning_rate="2e-4")),
    ("bitnet_r4_attn_lr5e4", dict(rank=4,  target_modules=ATTN, learning_rate="5e-4")),
]


def latest_numeric_ckpt(run_dir):
    """Highest checkpoint-N (E17 B4: numeric only, never checkpoint_epochN)."""
    if not os.path.isdir(run_dir):
        return None
    cands = [d for d in os.listdir(run_dir)
             if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()]
    if not cands:
        return None
    return os.path.join(run_dir, sorted(cands, key=lambda d: int(d.split("-")[-1]))[-1])


def write_status(status):
    os.makedirs(RUNS, exist_ok=True)
    with open(STATUS, "w") as f:
        json.dump(status, f, indent=2)


def pending_configs(sweep, runs_root):
    """Configs still needing work, in sweep order (E26).

    A config is finished iff its run dir has metrics.json (written by the
    trainer only after a successful run). This is the exact predicate that
    must make the runner advance from config 1 to config 2 the moment run 1
    writes its metrics, and is unit-tested rather than assumed.
    """
    out = []
    for label, cfg in sweep:
        d = os.path.join(runs_root, label)
        if os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        out.append((label, cfg, latest_numeric_ckpt(d)))
    return out


def main():
    os.makedirs(RUNS, exist_ok=True)
    status = {}
    if os.path.isfile(STATUS):
        try:
            status = json.load(open(STATUS))
        except Exception:
            status = {}

    for label, cfg in SWEEP:
        out = os.path.join(RUNS, label)
        # Completed?
        if os.path.isfile(os.path.join(out, "metrics.json")):
            status[label] = status.get(label, "DONE")
            print(f"[SKIP] {label} — metrics.json present", flush=True)
            write_status(status)
            continue

        ckpt = latest_numeric_ckpt(out)
        cmd = [sys.executable, "-u", "src/train_bitnet.py",
               "--rank", str(cfg["rank"]),
               "--target_modules", *cfg["target_modules"],
               "--learning_rate", cfg["learning_rate"],
               "--seed", "42",
               "--output_dir", out,
               "--data_dir", DATA,
               "--spider_db_dir", DB]
        if ckpt:
            cmd.append("--resume")

        print(f"\n{'='*70}\n[RUN] {label}"
              f"{' (resume from ' + os.path.basename(ckpt) + ')' if ckpt else ''}\n{'='*70}",
              flush=True)
        t0 = time.time()
        ok = False
        try:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
            ok = proc.wait() == 0
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {label}: {exc}", flush=True)

        hours = (time.time() - t0) / 3600.0
        status[label] = ("OK" if ok else "FAILED")
        status[label + "__hours"] = round(hours, 3)
        print(f"[{'OK' if ok else 'FAILED'}] {label} in {hours:.2f} h", flush=True)
        write_status(status)
        if not ok:
            print(f"[WARN] {label} failed; continuing (re-run this script to retry)",
                  flush=True)

    done = sum(1 for k, v in status.items()
               if not k.endswith("__hours") and v == "OK")
    print(f"\n{'='*70}\nB1 COMPLETE: {done}/9 successful\n{'='*70}", flush=True)
    write_status(status)


if __name__ == "__main__":
    main()
