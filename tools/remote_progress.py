import glob
import os

log = "/content/runs/b1_batch.log"
if os.path.isfile(log) and os.path.getsize(log):
    with open(log, "rb") as f:
        blob = f.read()[-4000:].decode("utf-8", "replace")
    lines = [l for l in blob.splitlines() if l.strip()]
    print("LAST_LINES:")
    for l in lines[-6:]:
        print(" ", l.encode("ascii", "ignore").decode()[:150])

print("EVAL_HIST:", [os.path.basename(p) for p in glob.glob("/content/runs/*/eval_history.json")])
print("EPOCH_CKPT:", [os.path.basename(p) for p in glob.glob("/content/runs/*/checkpoint_epoch*")])
print("CKPT_N:", sorted(os.path.basename(p) for p in glob.glob("/content/runs/*/checkpoint-[0-9]*")))
