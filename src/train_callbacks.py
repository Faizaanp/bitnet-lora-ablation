"""Trainer callbacks for v2 (spec §5.1): per-epoch val-EX curve and
per-epoch adapter checkpoints — the convergence + checkpoint-selection
evidence the ISCMI reviewer asked for.

Audit-hardened (findings-v2 E17): shared generation protocol with
evaluate_spider (stopping criteria, max_new_tokens, timeout), tokenizer
state save/restore, db-path resolution through a live db_map, sample
identity in eval_history, resume-safe history, sample-size assertion.
"""
import json
import os
import threading
import time

import torch
from transformers import TrainerCallback

import config as cfg
from sql_logic import extract_sql


def build_sample(data_dir: str, sample_file: str = "val_sample_100.jsonl"):
    """Load the locked eval sample (prompts + gold SQL + db paths).

    Asserts the locked size (spec §5.1): a truncated/renamed file must not
    silently change n for the selection protocol.
    """
    path = os.path.join(data_dir, sample_file)
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    if len(examples) != cfg.VAL_SAMPLE_SIZE:
        raise RuntimeError(
            f"locked sample must have {cfg.VAL_SAMPLE_SIZE} examples, got "
            f"{len(examples)} at {path} — check prepare_spider output"
        )
    return examples


def build_db_map(spider_db_dir: str):
    """db_id -> sqlite path map built from the live database directory.

    Baked-in db_path values in the sample are machine-specific and can be
    stale; the map built from --spider_db_dir is authoritative (E17).
    """
    from evaluate_spider import build_db_path_map
    return build_db_path_map([spider_db_dir])


class EpochEXCallback(TrainerCallback):
    """At each epoch end: run EX on the locked sample; save the adapter.

    Writes {output_dir}/eval_history.json and {output_dir}/checkpoint_epoch{n}/
    (adapter-only — the ternary/4-bit base is frozen; tokenizer included).
    """

    def __init__(self, tokenizer, sample, db_map, output_dir,
                 max_new_tokens=None, max_seq_length=None, sample_meta=None):
        self.tokenizer = tokenizer
        self.sample = sample
        self.db_map = db_map
        self.output_dir = output_dir
        self.max_new_tokens = max_new_tokens or cfg.DEFAULT_MAX_NEW_TOKENS
        self.max_seq_length = max_seq_length or cfg.DEFAULT_MAX_SEQ_LENGTH
        self.sample_meta = sample_meta or {}
        self.history = self._load_existing_history()

    # -- resume-safe history (E17 M3): keep pre-crash epochs ---------------
    def _load_existing_history(self):
        path = os.path.join(self.output_dir, "eval_history.json")
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _resolve_db_path(self, ex):
        """Prefer a live db_map hit; fall back to the baked-in path only if
        it exists (E17 B5: a stale baked-in path silently scored EX=0)."""
        db_id = ex.get("db_id", "")
        mapped = self.db_map.get(db_id, "")
        if mapped and os.path.exists(mapped):
            return mapped
        baked = ex.get("db_path", "")
        if baked and os.path.exists(baked):
            return baked
        return ""

    # -- generation-based EX on the sample --------------------------------
    def _val_ex(self, model):
        was_training = model.training          # capture BEFORE eval() (E17 M2)
        saved_padding = self.tokenizer.padding_side
        model.eval()
        # shared generation protocol with evaluate_spider (E17 B3):
        # same stopping criteria + max_new_tokens so val_ex is comparable
        # to the official --use_sample_manifest selection evals.
        from evaluate_spider import execution_match, get_sql_stopping_criteria
        stopping = get_sql_stopping_criteria(self.tokenizer)
        correct, timeouts, db_missing = 0, 0, 0
        for ex in self.sample:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                ex["prompt"], return_tensors="pt", truncation=True,
                max_length=self.max_seq_length,
            ).to(model.device)
            holder = [""]

            def _generate():
                try:
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=self.max_new_tokens,
                            do_sample=False, eos_token_id=self.tokenizer.eos_token_id,
                            pad_token_id=self.tokenizer.pad_token_id,
                            stopping_criteria=stopping,
                        )
                    holder[0] = self.tokenizer.decode(
                        out[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True,
                    ).strip()
                except Exception:
                    holder[0] = ""

            thread = threading.Thread(target=_generate, daemon=True)
            thread.start()
            thread.join(timeout=120)            # same guard as evaluate_spider
            if thread.is_alive():
                timeouts += 1
                continue
            generated = holder[0]
            pred = extract_sql(generated)
            db_path = self._resolve_db_path(ex)
            if not db_path:
                db_missing += 1
                continue
            if execution_match(pred, ex["gold_sql"], db_path):
                correct += 1
        # restore shared tokenizer state (E17 B1: left-padding leaked into
        # the training collator otherwise)
        self.tokenizer.padding_side = saved_padding
        if was_training:
            model.train()
        scored = len(self.sample) - timeouts - db_missing
        rate = correct / max(1, scored) * 100.0
        return rate, {"timeouts": timeouts, "db_missing": db_missing,
                      "scored": scored}

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        if model is None:
            return
        epoch = state.epoch
        if epoch is None:
            epoch = 1.0
        epoch_i = max(1, int(epoch))

        # E69: save the epoch adapter BEFORE scoring. An epoch evaluation takes
        # ~19 min of generation; if the runtime dies inside it, saving afterwards
        # loses both the score and the adapter, which is what happened to r32's
        # epoch 2. Saving first means the weights always exist and the score can
        # be recomputed from them later.
        ckpt_dir = os.path.join(self.output_dir, f"checkpoint_epoch{epoch_i}")
        os.makedirs(ckpt_dir, exist_ok=True)
        # PEFT-wrapped model -> save_pretrained writes adapter-only artifacts.
        model.save_pretrained(ckpt_dir)
        # always ship the tokenizer with the checkpoint (E17 B2)
        self.tokenizer.save_pretrained(ckpt_dir)

        t0 = time.time()
        ex, stats = self._val_ex(model)
        entry = {
            "epoch": epoch_i,
            "step": state.global_step,
            "val_ex": round(ex, 2),
            "eval_time_sec": round(time.time() - t0, 1),
            **{k: v for k, v in stats.items()},
            **self.sample_meta,
        }
        # resume-safe: drop any earlier entry for the same epoch, then append
        self.history = [h for h in self.history if h.get("epoch") != epoch_i]
        self.history.append(entry)
        print(f"\n  [EpochEXCallback] epoch {epoch_i}: val EX = {ex:.2f}% "
              f"({stats['scored']} scored, {stats['timeouts']} timeouts, "
              f"{stats['db_missing']} db-missing; "
              f"{entry['eval_time_sec']}s)\n")

        with open(os.path.join(self.output_dir, "eval_history.json"), "w") as f:
            json.dump(self.history, f, indent=2)
