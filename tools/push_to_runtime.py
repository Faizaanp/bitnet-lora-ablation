"""Push files to the Colab runtime and verify each one by sha256.

E54: three separate pushes silently landed nothing (the local file was new, the
remote copy was old, and scp exited without an error the shell surfaced). The
consequence is the worst kind: the runtime runs code you believe you already
fixed, and every local test still passes. Never trust scp's exit status here -
compare hashes, and retry.

Usage:
    python tools/push_to_runtime.py src/prepare_tasks.py notebooks/phase3_runner.py
    python tools/push_to_runtime.py --session bitnet --dest /content/bitnet_v2 src/adapter_gap.py

Exit code 0 only when every file matched on the remote side.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import subprocess
import sys
import time

DEFAULT_SESSION = "bitnet"
DEFAULT_DEST = "/content/bitnet_v2"


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_sha(session: str, remote_path: str) -> str | None:
    r = subprocess.run(
        ["colab", "ssh", "-s", session, "--force", "--",
         f"sha256sum {remote_path} 2>/dev/null | cut -d' ' -f1"],
        capture_output=True, text=True, timeout=180,
    )
    out = (r.stdout or "").strip().splitlines()
    for line in reversed(out):
        if len(line) == 64 and all(c in "0123456789abcdef" for c in line):
            return line
    return None


def push_one(session: str, dest: str, local: pathlib.Path, rel: str,
             retries: int = 3) -> bool:
    digest = sha256_of(local)
    remote = f"{dest}/{rel.replace(chr(92), '/')}"
    for attempt in range(1, retries + 1):
        if remote_sha(session, remote) == digest:
            print(f"[ok]    {rel} (already current)")
            return True
        subprocess.run(
            ["scp", "-o", f"ProxyCommand=colab ssh --proxy-mode -s {session}",
             "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
             str(local), f"root@colab:{remote}"],
            capture_output=True, text=True, timeout=1800,
        )
        got = remote_sha(session, remote)
        if got == digest:
            print(f"[ok]    {rel} (sha {digest[:12]})")
            return True
        print(f"[retry] {rel} attempt {attempt}: "
              f"remote={str(got)[:12]} expected={digest[:12]}")
        time.sleep(2 * attempt)
    print(f"[FAIL]  {rel} never matched after {retries} attempts")
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="repo-relative paths to push")
    ap.add_argument("--session", default=DEFAULT_SESSION)
    ap.add_argument("--dest", default=DEFAULT_DEST,
                    help="remote repo root (default /content/bitnet_v2)")
    args = ap.parse_args(argv)

    repo = pathlib.Path(__file__).resolve().parent.parent
    ok = True
    for f in args.files:
        local = (repo / f).resolve()
        if not local.is_file():
            print(f"[FAIL]  {f} not found locally")
            ok = False
            continue
        ok = push_one(args.session, args.dest, local, f) and ok
    print("all files current" if ok else "SOME FILES ARE STALE ON THE RUNTIME")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
