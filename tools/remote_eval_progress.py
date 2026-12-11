import os
import time

log = "/content/runs/b1_batch.log"
if not os.path.isfile(log):
    print("RESULT_JSON:", {"error": "no log"})
    raise SystemExit(0)
with open(log, "rb") as f:
    blob = f.read().decode("utf-8", "replace")
n_warn = blob.count("max_new_tokens` (=256)")
started = blob.find("EpochEXCallback") == -1  # not yet printed; epoch ended at ckpt-700
age = time.time() - os.path.getmtime(log)
print("RESULT_JSON:", {"examples_generated": n_warn,
                       "expected": 100,
                       "log_size_kb": round(len(blob) / 1024, 1),
                       "log_age_s": round(age, 1)})
