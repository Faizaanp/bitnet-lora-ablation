import importlib.util
import os
import shutil

out = {"state_step": None}
log = "/content/runs/b1_batch.log"
if os.path.isfile(log):
    with open(log, "rb") as f:
        tail = f.read()[-400:].decode("utf-8", "replace")
    for l in tail.splitlines()[::-1]:
        if l.strip():
            out["log_tail"] = l.strip().encode("ascii", "ignore").decode()[:90]
            break

# dependency readiness for B2 (stage D trains Qwen 4-bit via bitsandbytes)
for mod in ("torch", "transformers", "peft", "datasets", "accelerate", "bitsandbytes"):
    out[mod] = importlib.util.find_spec(mod) is not None
out["nvidia_smi"] = shutil.which("nvidia-smi") is not None
out["bitsandbytes_importable"] = False
try:
    import bitsandbytes  # noqa: F401
    out["bitsandbytes_importable"] = True
except Exception as exc:  # noqa: BLE001
    out["bnb_error"] = f"{type(exc).__name__}: {exc}"[:120]

import glob
out["eval_hist_files"] = [os.path.basename(p) for p in glob.glob("/content/runs/*/eval_history.json")]
out["epoch_ckpts"] = [os.path.basename(p) for p in glob.glob("/content/runs/*/checkpoint_epoch*")]
print("RESULT_JSON:", out)
