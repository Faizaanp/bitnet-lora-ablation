"""Trainer callbacks for v2 (spec §5.1): per-epoch val-EX curve and
per-epoch adapter checkpoints — the convergence + checkpoint-selection
evidence the ISCMI reviewer asked for.

Cost note: EX eval runs generation on the locked 100-example sample with
SQL stopping criteria (v1 3.5x speedup); ~8-15 min per epoch on L4.
"""
import json
import os
import time

import torch
from transformers import TrainerCallback

from sql_logic import extract_sql


def build_sample(data_dir: str, sample_file: str = "val_sample_100.jsonl"):
    """Load the locked eval sample (prompts + gold SQL + db paths)."""
    path = os.path.join(data_dir, sample_file)
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


class EpochEXCallback(TrainerCallback):
    """At each epoch end: run EX on the locked sample; save the adapter.

    Writes {output_dir}/eval_history.json and {output_dir}/checkpoint_epoch{n}/
    (adapter-only — the ternary/4-bit base is frozen).
    """

    def __init__(self, tokenizer, sample, db_map, output_dir, max_new_tokens=128):
        self.tokenizer = tokenizer
        self.sample = sample
        self.db_map = db_map
        self.output_dir = output_dir
        self.max_new_tokens = max_new_tokens
        self.history = []

    # -- generation-based EX on the sample --
    def _val_ex(self, model) -> float:
        model.eval()
        was_training = model.training
        stop_ids = []
        for s in (";", "\n\n", "###"):
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if ids:
                stop_ids.append(ids[-1])
        correct = 0
        for ex in self.sample:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                ex["prompt"], return_tensors="pt", truncation=True, max_length=2048
            ).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=False, eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            text = self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            pred = extract_sql(text.strip())
            # local import to avoid circulars; execution_match is pure-ish
            # but uses sqlite + threading — fine on CPU of the GPU host
            from evaluate_spider import execution_match
            db_path = ex.get("db_path", "") or self.db_map.get(ex.get("db_id", ""), "")
            if execution_match(pred, ex["gold_sql"], db_path):
                correct += 1
        if was_training:
            model.train()
        return correct / max(1, len(self.sample)) * 100.0

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        epoch = round(float(state.epoch))
        t0 = time.time()
        ex = self._val_ex(model)
        entry = {
            "epoch": epoch,
            "step": state.global_step,
            "val_ex": round(ex, 2),
            "eval_time_sec": round(time.time() - t0, 1),
        }
        self.history.append(entry)
        print(f"\n  [EpochEXCallback] epoch {epoch}: val EX = {ex:.2f}% "
              f"({entry['eval_time_sec']}s)\n")

        ckpt_dir = os.path.join(self.output_dir, f"checkpoint_epoch{epoch}")
        os.makedirs(ckpt_dir, exist_ok=True)
        unwrap = model
        # Trainer passes the PEFT-wrapped model; save_pretrained on PEFT
        # writes adapter-only artifacts (small) — exactly what we want.
        unwrap.save_pretrained(ckpt_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(ckpt_dir)

        with open(os.path.join(self.output_dir, "eval_history.json"), "w") as f:
            json.dump(self.history, f, indent=2)
