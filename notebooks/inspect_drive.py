# ═══════════════════════════════════════════════════════════════════════════
# BitNet v2 — Drive audit cell (READ-ONLY: inspects, never writes)
# Run any time — especially before/after the B1 sweep — to verify that
# checkpoints and results are per-label and not overwriting each other.
# ═══════════════════════════════════════════════════════════════════════════
from google.colab import drive
drive.mount('/content/drive')
import os, json, hashlib

WORK = "/content/drive/MyDrive/bitnet_v2"

def sizeof(path):
    tot = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                tot += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return tot

def sha_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]

# ─── 1. Expected B1 labels vs. what's on Drive ────────────────────────────
B1 = ["bitnet_r4_all_lr1e4", "bitnet_r8_all_lr1e4", "bitnet_r16_all_lr1e4",
      "bitnet_r32_all_lr1e4", "bitnet_r4_attn_lr1e4", "bitnet_r4_mlp_lr1e4",
      "bitnet_r4_attn_lr5e5", "bitnet_r4_attn_lr2e4", "bitnet_r4_attn_lr5e4"]

print("=" * 76)
print("  B1 RUN DIRECTORIES — {WORK}/runs/")
print("=" * 76)
print(f"  {'label':26s} {'MB':>7s} {'final':>6s} {'metrics':>8s} "
      f"{'ckpt-N':>8s} {'ep-ckpts':>9s} epochs")
runs_root = f"{WORK}/runs"
on_disk = sorted(os.listdir(runs_root)) if os.path.isdir(runs_root) else []
unexpected = [d for d in on_disk if d not in B1]
if unexpected:
    print(f"  [WARN] unexpected dirs: {unexpected}")
for label in B1:
    d = os.path.join(runs_root, label)
    if not os.path.isdir(d):
        print(f"  {label:26s} {'-':>7s} {'MISSING':>6s}")
        continue
    entries = os.listdir(d)
    ckpts = sorted(e for e in entries if e.startswith("checkpoint-"))
    ep = sorted(e for e in entries if e.startswith("checkpoint_epoch"))
    has_final = "final" in entries
    has_metrics = "metrics.json" in entries
    n_epoch = "-"
    if has_metrics:
        m = json.load(open(f"{d}/metrics.json"))
        n_epoch = len(m.get("val_ex_history", []))
    print(f"  {label:26s} {sizeof(d)/1e6:7.1f} {str(has_final):>6s} "
          f"{str(has_metrics):>8s} {len(ckpts):>8d} {len(ep):>9d} {n_epoch}")

# ─── 2. Content-duplication check across run dirs ─────────────────────────
# If two run dirs contain byte-identical metrics.json, a real overwrite
# happened (or two configs were launched into one dir).
print("\n  metrics.json hashes (identical hash = same run twice):")
seen = {}
for label in B1:
    p = f"{runs_root}/{label}/metrics.json"
    if os.path.isfile(p):
        h = sha_of(p)
        flag = "  <-- DUPLICATE of " + seen[h] if h in seen else ""
        seen[h] = label
        print(f"    {label:26s} {h}{flag}")

# ─── 3. eval_history sanity (epochs strictly increasing, no dupes) ────────
print("\n  eval_history.json entries per run:")
for label in B1:
    p = f"{runs_root}/{label}/eval_history.json"
    if os.path.isfile(p):
        hist = json.load(open(p))
        epochs = [h.get("epoch") for h in hist]
        dup = len(epochs) != len(set(epochs))
        print(f"    {label:26s} epochs={epochs} dup={dup}")

# ─── 4. results/ tree (selection evals, pilot artifacts) ──────────────────
print("\n  results/ tree:")
res = f"{WORK}/results"
if os.path.isdir(res):
    for dp, dns, fns in os.walk(res):
        rel = os.path.relpath(dp, res)
        if fns:
            print(f"    {rel}/: {sorted(fns)[:6]}")
else:
    print("    (none)")

# ─── 5. data + models + lock ──────────────────────────────────────────────
print("\n  workspace:")
for p, note in [
    (f"{WORK}/data", "spider splits + locked sample"),
    (f"{WORK}/spider", "raw spider"),
    (f"{WORK}/models", "gguf"),
    (f"{WORK}/results/b1_sweep.lock", "sweep lock"),
]:
    if os.path.exists(p):
        print(f"    {p}  {sizeof(p)/1e6:.1f} MB  ({note})")
    else:
        print(f"    {p}  MISSING ({note})")
lock = f"{WORK}/results/b1_sweep.lock"
if os.path.isfile(lock):
    import time
    try:
        d = json.load(open(lock))
        age = (time.time() - d.get("heartbeat", 0)) / 60
        print(f"    lock heartbeat age: {age:.1f} min "
              f"({'ALIVE (cell running)' if age < 20 else 'STALE (safe to ignore)'})")
    except Exception:
        print("    lock unreadable — delete it")
print("\nDONE (nothing was modified).")
