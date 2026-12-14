"""Choose the checkpoint to *evaluate* for a finished run.

E55: every consumer assumed the trainer writes ``checkpoint_epoch{N}/`` and
``final/``. It does not: the runs on disk contain only Trainer's
``checkpoint-N/`` plus metrics at the run root. Phase-2's plan therefore
reported zero runnable paths with a perfectly good r4 adapter sitting in
``checkpoint-2100``, and B2 pointed evaluation at a ``final/`` directory that
does not exist.

Resolution order (first that holds a usable adapter wins):

1. ``checkpoint_epoch{best_epoch}`` -- the callback-style epoch save, when a
   run has one
2. ``checkpoint-{step}`` where ``step`` is that epoch's entry in
   ``eval_history.json`` (Trainer's save happens at the same boundary)
3. ``final/``
4. the highest numeric ``checkpoint-N`` that is complete enough to load
5. the run directory itself (adapters saved in place)

"Complete enough to load" means a non-empty ``adapter_model.safetensors`` and
an ``adapter_config.json``. ``trainer_state.json`` is deliberately NOT required:
it is only needed to resume, and a reclaim mid-save must not disqualify weights
that are perfectly loadable for inference.
"""

from __future__ import annotations

import json
import os

ADAPTER_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"


def has_usable_adapter(path):
    """True when ``path`` holds an adapter that PEFT can load."""
    if not path or not os.path.isdir(path):
        return False
    weights = os.path.join(path, ADAPTER_FILE)
    config = os.path.join(path, CONFIG_FILE)
    try:
        return (os.path.isfile(weights)
                and os.path.getsize(weights) > 0
                and os.path.isfile(config))
    except OSError:
        return False


def best_epoch_from_history(run_dir):
    """(epoch, val_ex, step) of the best val-EX entry, or (None, -1.0, None)."""
    path = os.path.join(run_dir, "eval_history.json")
    if not os.path.isfile(path):
        return None, -1.0, None
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
    except Exception:  # noqa: BLE001 - a truncated history must not crash
        return None, -1.0, None
    best = None
    for row in rows or []:
        if row.get("val_ex", -1) > (best or {}).get("val_ex", -1):
            best = row
    if not best:
        return None, -1.0, None
    return best.get("epoch"), best.get("val_ex", -1.0), best.get("step")


def numeric_checkpoints(run_dir):
    """Numeric ``checkpoint-N`` dirs, highest first."""
    if not os.path.isdir(run_dir):
        return []
    out = []
    for name in os.listdir(run_dir):
        if name.startswith("checkpoint-") and name.split("-")[-1].isdigit():
            out.append(os.path.join(run_dir, name))
    return sorted(out, key=lambda p: int(p.rsplit("-", 1)[1]), reverse=True)


def select_eval_checkpoint(run_dir):
    """Return ``(path, epoch, val_ex)``; ``path`` is None when nothing loads."""
    epoch, val_ex, step = best_epoch_from_history(run_dir)

    candidates = []
    if epoch is not None:
        candidates.append(os.path.join(run_dir, f"checkpoint_epoch{epoch}"))
    if step is not None:
        candidates.append(os.path.join(run_dir, f"checkpoint-{int(step)}"))
    candidates.append(os.path.join(run_dir, "final"))
    candidates.extend(numeric_checkpoints(run_dir))
    candidates.append(run_dir)

    for cand in candidates:
        if has_usable_adapter(cand):
            return cand, epoch, val_ex
    return None, epoch, val_ex


def step_from_path(path):
    """Numeric step encoded in a Trainer dir name, else None.

    ``checkpoint-1400`` -> 1400; ``checkpoint_epoch2`` / ``final`` -> None
    (those are epoch-level saves, not step-level ones).
    """
    if not path:
        return None
    name = os.path.basename(path)
    if name.startswith("checkpoint-") and name.split("-")[-1].isdigit():
        return int(name.split("-")[-1])
    return None


def selection_report(run_dir):
    """What evaluation would load, and whether it matches the best epoch.

    E64: the weight mirror only carried ``checkpoint-N``; the callback's
    ``checkpoint_epoch{N}`` directories were lost when a runtime died. A run
    whose best epoch was 2 can then be evaluated at the final step while still
    being labelled "best epoch 2" - a silent multi-point misattribution. The
    mismatch is reported rather than assumed away.

    E76: the earlier version treated ANY epoch-level save as matching, which
    made ``final/`` (always the last epoch) a false match for a run whose best
    epoch was earlier. A checkpoint now matches only if it is literally the
    best epoch's save or its step. E81: an in-place adapter at the run root is
    also final-state and is judged the same way; an unparseable epoch suffix is
    never a match.
    """
    path, epoch, val_ex = select_eval_checkpoint(run_dir)
    expected_step, epochs = _history_best_and_epochs(run_dir)
    actual_step = step_from_path(path)
    name = os.path.basename(path) if path else ""
    run_name = os.path.basename(os.path.normpath(run_dir)) if run_dir else ""
    if path is None:
        matches = False
    elif name.startswith("checkpoint_epoch"):
        try:
            saved = int(name.replace("checkpoint_epoch", ""))
        except ValueError:
            saved = None
        matches = (saved is not None and epoch is not None
                   and saved == int(epoch))
    elif name == "final" or (run_name and name == run_name):
        matches = (epoch is not None and epochs
                   and int(epoch) == max(epochs))
    else:
        matches = (expected_step is None or actual_step is None
                   or expected_step == actual_step)
    return {
        "path": path,
        "epoch": epoch,
        "val_ex": val_ex,
        "expected_step": expected_step,
        "actual_step": actual_step,
        "matches_best_epoch": matches,
    }


def _history_best_and_epochs(run_dir):
    path = os.path.join(run_dir, "eval_history.json")
    if not os.path.isfile(path):
        return None, []
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
    except Exception:  # noqa: BLE001
        return None, []
    epochs = []
    for r in rows or []:
        try:
            epochs.append(int(r.get("epoch")))
        except (TypeError, ValueError):
            continue
    best = None
    for r in rows or []:
        if r.get("val_ex", -1) > (best or {}).get("val_ex", -1):
            best = r
    return (best or {}).get("step"), epochs
