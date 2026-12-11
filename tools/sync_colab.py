#!/usr/bin/env python3
"""Pull periodic snapshots of the Colab training artifacts to the local repo.

Why: all B1 outputs live on the Colab runtime's ephemeral /content disk.
If the runtime is reclaimed we would lose ~40 GPU-hours. This loop bundles
every small artifact (json/log, no weights) remotely and scp's it back, then
extracts into results/v2/colab_runs/.

Usage (local, from the repo root):
    python tools/sync_colab.py --hours 48 --interval 600
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

COLAB = r"C:\Python313\Scripts\colab.exe"
SESSION = "bitnet"
REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "results" / "v2" / "colab_runs"


def sh(cmd, timeout=600):
    r = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed rc={r.returncode}: "
                           f"{(r.stderr or r.stdout)[:300]}")
    return r.stdout


def ssh(cmd, force=True):
    args = [COLAB, "ssh", "-s", SESSION]
    if force:
        args.append("--force")
    args += ["--", cmd]
    return sh(args)


def scp(src, dst):
    return sh([
        "scp",
        "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=NUL",
        f"root@colab:{src}", str(dst),
    ])


def snapshot_once(tag):
    ssh("bash /content/remote_snapshot.sh")
    snap_dir = DEST / tag
    snap_dir.mkdir(parents=True, exist_ok=True)
    tgz = snap_dir / "snap.tgz"
    scp("/tmp/snap.tgz", tgz)
    scp("/tmp/snap_manifest.txt", snap_dir / "manifest.txt")
    with tarfile.open(tgz) as t:
        t.extractall(snap_dir)
    tgz.unlink(missing_ok=True)
    n_json = sum(1 for _ in snap_dir.rglob("*.json"))
    print(f"[sync] {tag}: {n_json} json files -> {snap_dir}", flush=True)
    return snap_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--interval", type=int, default=600)
    args = ap.parse_args()
    deadline = time.time() + args.hours * 3600
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"[sync] every {args.interval}s for {args.hours}h -> {DEST}", flush=True)
    while time.time() < deadline:
        tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            snapshot_once(tag)
        except Exception as exc:  # noqa: BLE001 - keep looping, transient SSH errors
            print(f"[sync] {tag} failed: {exc}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
