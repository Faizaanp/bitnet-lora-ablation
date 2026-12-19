#!/usr/bin/env python3
"""Ingest a stop-time all_weights.tgz into local `_weights` (E90).

Why: supervisor.restore_weights() only restores runs that exist in
results/v2/colab_runs/_weights. The weight mirror is best-effort and its
ssh+tar step can time out on multi-GB bundles; after the 2026-12-18 stop the
local mirror had no seed456 entry, so the 2026-12-19 resume restarted seed456
from step 0 instead of checkpoint-1400. The verified stop bundle DOES contain
the complete checkpoints. This tool extracts only `bitnet_*` / `qwen_*`
entries (never deletes anything) so the next supervisor restore can find them.
"""
import argparse
import os
import tarfile
from pathlib import Path

RUN_PREFIXES = ("bitnet_", "qwen_")


def _safe_extract(tar, dest, members):
    try:
        tar.extractall(dest, members=members, filter="data")
    except TypeError:            # Python < 3.12
        tar.extractall(dest, members=members)


def _wanted(member, root):
    name = member.name
    if not name or name.startswith("/") or "\\" in name:
        return False
    parts = Path(name).parts
    if not parts or parts[0] in ("", ".", ".."):
        return False
    if not parts[0].startswith(RUN_PREFIXES):
        return False
    if any(p == ".." for p in parts):
        return False
    dest = (root / name).resolve()
    return str(dest).startswith(str(root.resolve()) + os.sep)


def ingest(bundle, weights_root):
    """Extract run entries from `bundle` into `weights_root`.

    Returns (n_runs, n_members). Files are overwritten in place if present;
    nothing outside bitnet_*/qwen_* paths is touched and nothing is deleted.
    """
    root = Path(weights_root)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle, "r:gz") as tar:
        members = [m for m in tar.getmembers() if _wanted(m, root)]
        if not members:
            return 0, 0
        _safe_extract(tar, root, members)
    runs = sorted({Path(m.name).parts[0] for m in members})
    return len(runs), len(members)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle")
    ap.add_argument("--weights-root",
                    default="results/v2/colab_runs/_weights")
    a = ap.parse_args()
    runs, members = ingest(a.bundle, a.weights_root)
    print(f"ingested {members} entries for {runs} run(s) into {a.weights_root}")


if __name__ == "__main__":
    main()
