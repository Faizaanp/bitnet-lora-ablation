# ═══════════════════════════════════════════════════════════════════════════
# BitNet v2 — ONE CELL: setup + B1 sweep (9 configs) in the background.
# Safe to re-run at any time; skips finished runs, resumes interrupted ones.
#
# One-time prerequisite:
#   Upload conferencepaper.zip to Drive:  MyDrive/bitnet_v2/conferencepaper.zip
#   (Spider + prepared splits are already in MyDrive/bitnet_v2/ from earlier.)
# ═══════════════════════════════════════════════════════════════════════════
import os, subprocess, sys, time, json, shutil, glob

WORK = "/content/drive/MyDrive/bitnet_v2"
REPO = "/content/bitnet_v2"
RUNS = "/content/runs"
DATA = "/content/data"
SPIDER = "/content/spider"
MIRROR = f"{WORK}/colab_runs"


def sh(cmd, show=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if show or r.returncode != 0:
        out = (r.stdout or "") + (r.stderr or "")
        print(f"[rc={r.returncode}] {cmd}\n{out[-1200:]}")
    return r.returncode


def have(pattern):
    return subprocess.run(f"pgrep -f '{pattern}'", shell=True,
                          capture_output=True).returncode == 0


# ── 0. preconditions ──────────────────────────────────────────────────────
assert os.path.isdir("/content/drive/MyDrive"), "Run drive.mount('/content/drive') first"
import torch
assert torch.cuda.is_available(), ("No GPU on this runtime. Runtime ▸ Change runtime "
                                  "type ▸ L4 GPU, then re-run this cell.")
print("GPU:", torch.cuda.get_device_name(0))

# ── 1. repo (zip may live on Drive so new runtimes need no upload) ────────
zips = [f"{WORK}/conferencepaper.zip", "/content/conferencepaper.zip"]
src = next((p for p in zips if os.path.isfile(p)), None)
if src is None:
    raise SystemExit(f"Upload conferencepaper.zip to {WORK}/ (once) and re-run.")
if not os.path.isdir(f"{REPO}/src"):
    os.chdir("/content")
    shutil.rmtree(REPO, ignore_errors=True)
    os.makedirs(REPO, exist_ok=True)
    sh(f"unzip -q -o '{src}' -d {REPO}", show=True)

sh(f"pip -q install -r {REPO}/requirements.txt")
sh("pip -q uninstall -y torchao")          # E11 guard (code also patches peft)

# ── 2. data: copy Drive → local disk (fast IO during training) ────────────
if not os.path.isfile(f"{DATA}/spider_train.jsonl"):
    if not os.path.isdir(f"{WORK}/data"):
        raise SystemExit("No prepared splits in Drive; run prepare_spider first.")
    shutil.copytree(f"{WORK}/data", DATA, dirs_exist_ok=True)
if not os.path.isfile(f"{SPIDER}/train_spider.json"):
    if not os.path.isdir(f"{WORK}/spider"):
        raise SystemExit("No spider/ on Drive; upload archive.zip and extract first.")
    shutil.copytree(f"{WORK}/spider", SPIDER, dirs_exist_ok=True)
audit = json.load(open(f"{DATA}/data_audit.json"))
print("data:", {k: audit[k] for k in ("train", "val", "dev", "sample", "stratified")})

# ── 3. mirror loop: local run artifacts → Drive every 5 min ───────────────
if not have("mirror_runs.sh"):
    mirror_src = f"""#!/bin/bash
DEST={MIRROR}
while true; do
  mkdir -p "$DEST"
  for d in {RUNS}/*/; do
    [ -d "$d" ] || continue
    n=$(basename "$d"); mkdir -p "$DEST/$n"
    for f in metrics.json eval_history.json loss_history.json run_config.json; do
      [ -f "$d$f" ] && cp -f "$d$f" "$DEST/$n/$f"
    done
    # finished adapters once (marker-gated)
    if [ -f "$d/metrics.json" ] && [ ! -f "$DEST/$n/.w" ]; then
      mkdir -p "$DEST/$n/final" "$DEST/$n/checkpoint_epoch1"
      cp -f "$d"final/adapter_* "$DEST/$n/final/" 2>/dev/null
      cp -f "$d"checkpoint_epoch1/adapter_* "$DEST/$n/checkpoint_epoch1/" 2>/dev/null
      touch "$DEST/$n/.w"
    fi
  done
  sleep 300
done"""
    open("/content/mirror_runs.sh", "w").write(mirror_src)
    sh("chmod +x /content/mirror_runs.sh; "
       "setsid nohup /content/mirror_runs.sh </dev/null >/dev/null 2>&1 &")
    print("mirror loop started (Drive ← local every 5 min)")

# ── 4. launch B1 (or report that it is already running) ───────────────────
os.makedirs(RUNS, exist_ok=True)
if have("b1_local_runner"):
    print("B1 runner already active — not launching a second copy")
else:
    sh(f"cd {REPO} && setsid nohup python -u notebooks/b1_local_runner.py "
       f"</dev/null > {RUNS}/b1_batch.log 2>&1 &")
    time.sleep(4)
    print("B1 sweep launched in background")

# ── 5. compact status ────────────────────────────────────────────────────
done, running = [], []
for d in sorted(glob.glob(f"{RUNS}/*/")):
    n = os.path.basename(d.rstrip("/"))
    if not n.startswith("bitnet_"):
        continue
    (done if os.path.isfile(f"{d}metrics.json") else running).append(n)
print(f"\nB1 complete: {len(done)}/9")
for n in done:
    print("  ✔", n)
if running:
    print("in progress / partial:", ", ".join(running))
log = f"{RUNS}/b1_batch.log"
if os.path.isfile(log):
    tail = subprocess.run(f"grep -a loss {log} | tail -3", shell=True,
                          capture_output=True, text=True).stdout.strip()
    if tail:
        print("\nrecent loss:\n" + tail)
    print(f"\nWatch progress later with:\n  !tail -n 30 {log}\n"
          f"  !grep -a 'val EX' {log} | tail -5")
print("\nRe-run this cell after any disconnect — it resumes automatically.")
