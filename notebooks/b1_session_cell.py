# ═══════════════════════════════════════════════════════════════════════════
# BitNet v2 — B1 SWEEP, one-click session cell (idempotent + resume-aware)
#
# Prerequisites (per session):
#   1. Upload conferencepaper.zip to /content/ via the Files panel
#   2. Spider data + prepped splits already on Drive from earlier sessions
#      (if not, this cell extracts and preps them itself)
#
# Re-run this cell after any disconnect — completed runs are skipped,
# interrupted ones resume from their latest checkpoint. ~2 GPU-h per run,
# 9 runs total (~18 GPU-h); a single Colab session can't hold that, so
# this cell is designed to be re-run until the summary says ALL DONE.
# ═══════════════════════════════════════════════════════════════════════════
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess, sys, time, json

WORK = "/content/drive/MyDrive/bitnet_v2"
REPO = "/content/bitnet_v2"
DB = f"{WORK}/spider/database"
CULOG = f"{WORK}/results/cu-log-b1.md"

# Concurrency guard with heartbeat: never run two sweep cells at once
# (same-label writes would corrupt each other's Drive checkpoints), but a
# hard-killed session must NOT leave a stale lock that blocks resume.
LOCK = f"{WORK}/results/b1_sweep.lock"
STALE_MIN = 20
def lock_alive():
    if not os.path.isfile(LOCK):
        return False
    try:
        d = json.load(open(LOCK))
        hb = d.get("heartbeat", d.get("started", 0))
    except Exception:
        return False
    return (time.time() - hb) < STALE_MIN * 60
def touch_lock():
    with open(LOCK, "w") as f:
        json.dump({"pid": os.getpid(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "heartbeat": time.time()}, f)
if lock_alive():
    sys.exit(f"[FATAL] another sweep cell is alive (heartbeat < {STALE_MIN} min): "
             f"{LOCK} — wait for it or delete it on Drive.")
touch_lock()

def sh(cmd, timeout=14400):
    """Run a shell command, STREAMING output live (flush per line) so a
    60-90 min training run shows loss lines and progress bars as they
    happen instead of printing everything at completion. 4h cap per step —
    an interrupted run resumes from its latest checkpoint on re-run."""
    import threading
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    def _reader():
        for line in proc.stdout:
            print("  " + line.rstrip(), flush=True)
            lines.append(line)
    t = threading.Thread(target=_reader)
    t.start()
    t.join(timeout)
    if proc.poll() is None:
        proc.kill()
        t.join()
        raise subprocess.TimeoutExpired(cmd, timeout)
    return proc.returncode, "".join(lines)

def culog(line):
    os.makedirs(f"{WORK}/results", exist_ok=True)
    with open(CULOG, "a") as f:
        f.write(line + "\n")

# ─── 1. Per-session preflight ─────────────────────────────────────────────
ZIP = "/content/conferencepaper.zip"
if not os.path.isfile(ZIP):
    sys.exit(f"[FATAL] {ZIP} not found — upload conferencepaper.zip via the Files panel, then re-run this cell.")
shutil_needed = not os.path.isdir(REPO)
if shutil_needed:
    rc, _ = sh(f"cd /content && unzip -q {ZIP} -d {REPO}")
    if rc != 0:
        sys.exit("[FATAL] repo extraction failed")
rc, _ = sh(f"cd {REPO} && pip -q install -r requirements.txt")   # cwd = REPO (E18)
if rc != 0:
    print("  [WARN] pip install failed — Colab preinstalls most deps; OK for "
          "train_bitnet (B1), but train_qwen needs bitsandbytes and figures "
          "need matplotlib. Re-check before B2 / Phase 2.")
sh("pip -q uninstall -y torchao")

# E18: fail fast before the sweep if the runtime has no L4 — accelerate maps
# everything to cpu and BitNet's loader rejects cpu-mapped device_maps,
# which burned 6 doomed runs in session 2026-11-09.
_gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader",
                      shell=True, capture_output=True, text=True).stdout.strip()
if "L4" not in _gpu:
    sys.exit(f"[FATAL] runtime GPU is '{_gpu or 'NONE'}' — BitNet needs the L4. "
             f"Fix: Runtime -> Change runtime type -> L4 GPU, then re-run this cell.")
print(f"  runtime GPU: {_gpu}")

# Heartbeat during long runs (E18): the lock must prove aliveness even while
# a 60-90 min training command is in flight, or a second session's re-run
# could launch the same label concurrently and corrupt its checkpoints.
import threading
_stop = {"v": False}
def _heartbeat():
    while not _stop["v"]:
        try: touch_lock()
        except Exception: pass
        time.sleep(300)
threading.Thread(target=_heartbeat, daemon=True).start()

# ─── 2. Data guard (extract + prep only if Drive lacks it) ────────────────
if not os.path.isfile(f"{WORK}/data/spider_train.jsonl"):
    if not os.path.isfile(f"{WORK}/spider/train_spider.json"):
        if not os.path.isfile(f"{WORK}/archive.zip"):
            sys.exit("[FATAL] no Spider data on Drive — upload the Spider archive as "
                     f"{WORK}/archive.zip via the Files panel, then re-run.")
        sh(f"cd {REPO} && python notebooks/extract_spider.py --work {WORK} --archive {WORK}/archive.zip")
    sh(f"cd {REPO} && python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir {WORK}/data")
audit = json.load(open(f"{WORK}/data/data_audit.json"))
print(f"  data audit: train={audit['train']} val={audit['val']} dev={audit['dev']} "
      f"sample={audit['sample']} stratified={audit.get('stratified')}")

# ─── 3. B1 sweep: 9 runs (rank / modules / LR), seed 42 ───────────────────
Q = lambda *xs: [str(x) for x in xs]
ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

RUNS = [
    ("bitnet_r4_all_lr1e4",  Q("--rank", 4, "--target_modules", *ALL,  "--learning_rate", "1e-4")),
    ("bitnet_r8_all_lr1e4",  Q("--rank", 8, "--target_modules", *ALL,  "--learning_rate", "1e-4")),
    ("bitnet_r16_all_lr1e4", Q("--rank", 16, "--target_modules", *ALL, "--learning_rate", "1e-4")),
    ("bitnet_r32_all_lr1e4", Q("--rank", 32, "--target_modules", *ALL, "--learning_rate", "1e-4")),
    ("bitnet_r4_attn_lr1e4", Q("--rank", 4, "--target_modules", *ATTN, "--learning_rate", "1e-4")),
    ("bitnet_r4_mlp_lr1e4",  Q("--rank", 4, "--target_modules", *MLP,  "--learning_rate", "1e-4")),
    ("bitnet_r4_attn_lr5e5", Q("--rank", 4, "--target_modules", *ATTN, "--learning_rate", "5e-5")),
    ("bitnet_r4_attn_lr2e4", Q("--rank", 4, "--target_modules", *ATTN, "--learning_rate", "2e-4")),
    ("bitnet_r4_attn_lr5e4", Q("--rank", 4, "--target_modules", *ATTN, "--learning_rate", "5e-4")),
]

print("\n" + "=" * 70)
print("  B1 SWEEP — 9 runs, idempotent (skip done / resume interrupted)")
print("=" * 70)
status = {}
for label, extra in RUNS:
    out = f"{WORK}/runs/{label}"
    if os.path.isfile(f"{out}/metrics.json"):
        status[label] = "DONE (skipped)"
        print(f"\n[SKIP] {label} — metrics.json present")
        continue
    resume = any(d.startswith("checkpoint-") and d.split("-")[-1].isdigit()
                 for d in (os.listdir(out) if os.path.isdir(out) else []))
    cmd = (f"cd {REPO} && python src/train_bitnet.py "
           f"{' '.join(extra)} --seed 42 "
           f"--output_dir {out} --data_dir {WORK}/data --spider_db_dir {DB}"
           + (" --resume" if resume else ""))
    print(f"\n[RUN] {label}{' (resuming)' if resume else ''}")
    t0 = time.time()
    try:
        rc, _ = sh(cmd)
    except subprocess.TimeoutExpired:
        rc, elapsed = "TIMEOUT", time.time() - t0
        culog(f"| 2026-11-session | {label} | {elapsed/3600:.2f} GPU-h | rc=TIMEOUT (re-run cell to resume) |")
        status[label] = "TIMEOUT — re-run this cell"
        continue
    elapsed = time.time() - t0
    culog(f"| 2026-11-session | {label} | {elapsed/3600:.2f} GPU-h | rc={rc} |")
    status[label] = "OK" if rc == 0 else f"FAILED rc={rc} — re-run this cell"
    if rc != 0:
        print(f"  [WARN] {label} failed (rc={rc}); continuing to next run — "
              f"re-run this cell afterwards to retry it.")

print("\n" + "=" * 70)
print("  B1 STATUS")
print("=" * 70)
for label, st in status.items():
    print(f"  {label:26s} {st}")
done = sum(1 for st in status.values() if st.startswith(("DONE", "OK")))
print(f"\n  {done}/9 complete. CU log: {CULOG}")
if os.path.isfile(LOCK):
    os.remove(LOCK)   # normal completion releases the lock
if done == 9:
    print("\n  ALL 9 DONE. Next step: selection evals on the locked 100-sample:")
    print(f"    see notebooks/runbooks/b1_sweep.md (Step 'Selection evals')")
else:
    print("\n  Re-run this cell (in a new session if Colab disconnected) — "
          "completed runs are skipped automatically.")
