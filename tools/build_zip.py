"""Build conferencepaper.zip: the exact snapshot the supervisor pushes to Colab.

Why this exists (E38): provision() scp's a pre-built zip, so anything not
re-zipped is silently left behind. A fix committed locally but not zipped runs
on the runtime as the old code -- the worst kind of bug, because the local
tests pass.

Excluded: VCS/venv caches, local data, model binaries, checkpoint mirrors and
the zip itself. Everything else is taken from the working tree as-is.
"""

from __future__ import annotations

import hashlib
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "conferencepaper.zip"

EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".ipynb_checkpoints", "data", "results", ".gdrive", "colab-logs",
    "colab_runs", "_download", "_weights", "_adapters_only",
}
EXCLUDE_SUFFIXES = {
    ".zip", ".safetensors", ".gguf", ".pt", ".pth", ".bin", ".pyc",
}


def included(path: pathlib.Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return True


def main() -> int:
    files = [p for p in ROOT.rglob("*") if p.is_file() and included(p)]
    files.sort()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{OUT.name}: {len(files)} files, "
          f"{OUT.stat().st_size / 1e6:.2f} MB, sha256 {digest[:16]}")
    # The two files whose staleness cost hours; make their presence explicit.
    for probe in ("tools/supervisor.py", "notebooks/b1_local_runner.py"):
        print(f"  contains {probe}: {probe in z.namelist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
