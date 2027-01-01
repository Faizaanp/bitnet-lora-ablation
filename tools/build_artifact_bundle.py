#!/usr/bin/env python3
"""Build a reviewer-facing artifact bundle (JSON/manifests/results; no weights)."""
import argparse
import hashlib
import json
import os
import tarfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE_DIRS = {"_download", "_runs_backup", "colab_runs", "phase3_data_staging",
                "_weights", "_adapters_only", "remote_runs_20261225",
                "phase3_stale_stopcrit_val_20261230", "_stale_stopcrit_val_20261230",
                "_stale_banking77_backup"}
INCLUDE_EXT = {".json", ".md", ".log", ".txt", ".jsonl"}
MAX_BYTES = 10 * 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect():
    files = []
    for base in ("results/v2", "docs/tables"):
        d = os.path.join(ROOT, base)
        for root, dirs, names in os.walk(d):
            rel_root = os.path.relpath(root, ROOT).replace("\\", "/")
            dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
            for name in sorted(names):
                p = os.path.join(root, name)
                rel = os.path.relpath(p, ROOT).replace("\\", "/")
                if name.endswith(".safetensors") or name.endswith(".gguf"):
                    continue
                if name.endswith(".jsonl") and "phase3_data_v2" in rel:
                    continue  # raw task data not redistributed; audit/manifest included
                if os.path.splitext(name)[1].lower() not in INCLUDE_EXT:
                    continue
                if os.path.getsize(p) > MAX_BYTES:
                    continue
                files.append((p, rel))
    for rel in ("docs/paper-v2-draft.md", "docs/artifact-availability.md",
                "README.md", "requirements.txt"):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p) and os.path.getsize(p) <= MAX_BYTES:
            files.append((p, rel))
    # de-duplicate and sort
    uniq = {}
    for p, rel in files:
        uniq[rel] = p
    return [(uniq[k], k) for k in sorted(uniq)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v2/artifact_bundle_v2.tar.gz")
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    files = collect()
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "files": [{"path": rel, "bytes": os.path.getsize(p),
                   "sha256": sha256(p)} for p, rel in files],
        "excluded": ["model/adapter weights (.safetensors/.gguf/.pt/.bin)",
                     "raw Spider/CoNLL/Banking77 JSONLs (data access instructions)",
                     "checkpoint mirrors and download archives"],
    }
    manifest_path = out + ".manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with tarfile.open(out, "w:gz") as tf:
        for p, rel in files:
            tf.add(p, arcname="artifact_v2/" + rel)
        tf.add(manifest_path, arcname="artifact_v2/artifact_bundle_manifest.json")
    print(f"wrote {args.out}: {len(files)} files, {os.path.getsize(out)} bytes, "
          f"sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
