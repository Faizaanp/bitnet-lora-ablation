"""Checkpoint selection shared by the trainers.

E43: both trainers used to resume from the highest-numbered ``checkpoint-*``
directory by name alone. Checkpoints are written every 100 steps, so a reclaim
during a save leaves the newest directory half-written (adapter weights present,
``trainer_state.json``/``optimizer.pt`` missing). ``Trainer.train`` then raises
on the missing state and the run dies; because ``metrics.json`` is never written,
an unattended supervisor relaunches with ``--resume`` and hits the same
directory again -- a poison loop that repeats until someone looks.

``optimizer.pt`` matters even when it is not fatal: without it the LR schedule
and Adam moments restart, so the "resumed" run is not the run that was
interrupted. Only directories holding both files are candidates.

Pure stdlib: the trainers import this before torch is touched.
"""

from __future__ import annotations

import os


def is_resumable(checkpoint_dir):
    """True when Trainer can resume from ``checkpoint_dir`` without lying."""
    return (os.path.isfile(os.path.join(checkpoint_dir, "trainer_state.json"))
            and os.path.isfile(os.path.join(checkpoint_dir, "optimizer.pt")))


def latest_resumable_checkpoint(output_dir):
    """Newest numeric ``checkpoint-N`` in ``output_dir`` that is resumable.

    Returns ``(path or None, skipped)`` where ``skipped`` lists the numeric
    directories that were ignored because they are incomplete.
    """
    if not os.path.isdir(output_dir):
        return None, []
    names = [d for d in os.listdir(output_dir)
             if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()]
    names.sort(key=lambda d: int(d.split("-")[-1]), reverse=True)
    skipped = []
    for name in names:
        path = os.path.join(output_dir, name)
        if is_resumable(path):
            return path, skipped
        skipped.append(name)
    return None, skipped
