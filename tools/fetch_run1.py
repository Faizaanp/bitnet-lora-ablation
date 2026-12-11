import json
import os

base = "/content/runs/bitnet_r4_all_lr1e4"
out = {}
for name in ("metrics.json", "eval_history.json", "run_config.json"):
    p = os.path.join(base, name)
    if os.path.isfile(p):
        out[name] = json.load(open(p))

m = out.get("metrics.json", {})
slim = {k: m.get(k) for k in (
    "run_id", "model", "model_revision", "seed", "rank", "target_modules",
    "alpha_effective", "learning_rate", "batch_size", "grad_accum",
    "effective_batch_size", "max_seq_len", "num_epochs",
    "trainable_params", "total_params", "trainable_pct",
    "final_train_loss", "final_val_loss", "training_time_sec",
    "peak_gpu_mem_gb", "adapter_size_mb", "val_ex_history")}
print("METRICS:", json.dumps(slim, ensure_ascii=True))
print("EVAL_HIST:", json.dumps(out.get("eval_history.json"), ensure_ascii=True))
rc = out.get("run_config.json", {})
print("RUNCFG:", json.dumps({k: rc.get(k) for k in (
    "alpha_effective", "model_revision", "spider_train.jsonl_sha256",
    "sample_manifest_sha256", "sample_manifest_seed")}, ensure_ascii=True))
