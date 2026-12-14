"""Remote operations executed inside the Colab kernel via `colab exec`.

Why this exists (E27): `colab ssh` intermittently returns
`429 Already-active SSH session` on this runtime (stale server-side sessions),
which would blind the supervisor and, worse, stop it from launching B2 at
9/9. `colab exec -f <file> --env OP=<op>` runs Python in the kernel over a
different transport and keeps working when ssh is refused.

Usage (from the control machine):
    colab exec -s bitnet -f tools/remote_ops.py --env OP=state --timeout 120

Ops
    state        JSON snapshot of progress (done/partial/loss/epochs/b2)
    launch_b1    start the B1 sweep detached (idempotent: refuses if running)
    launch_b2    start the B2 pipeline detached (idempotent)
    b2_status    JSON of B2 artifacts present

All output is ASCII-only: the exec transport cannot carry the progress-bar
glyphs the training log contains.
"""
import glob
import json
import os
import subprocess

REPO = "/content/bitnet_v2"
RUNS = "/content/runs"
RES = "/content/results"


def _tail(path, n=600):
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as f:
        blob = f.read()[-n:].decode("utf-8", "replace")
    for line in blob.splitlines()[::-1]:
        if line.strip():
            return line.strip().encode("ascii", "ignore").decode("ascii")[:160]
    return ""


def state():
    runs = sorted(glob.glob(f"{RUNS}/bitnet_*"))
    done = [r for r in runs if os.path.isfile(os.path.join(r, "metrics.json"))]
    ck = sorted(glob.glob(f"{RUNS}/*/checkpoint-[0-9]*"))
    latest_loss = ""
    for r in runs:
        p = os.path.join(r, "loss_history.json")
        if os.path.isfile(p):
            try:
                h = json.load(open(p))
                if h:
                    latest_loss = h[-1].get("loss")
            except Exception:  # noqa: BLE001
                pass
    if not latest_loss:
        latest_loss = _tail(f"{RUNS}/b1_batch.log")
    epochs = {}
    for r in runs:
        p = os.path.join(r, "eval_history.json")
        if os.path.isfile(p):
            try:
                epochs[os.path.basename(r)] = [h.get("val_ex") for h in json.load(open(p))]
            except Exception:  # noqa: BLE001
                pass
    return {
        "done": len(done),
        "partial": len(runs),
        "checkpoints": len(ck),
        "latest_ckpt": os.path.basename(ck[-1]) if ck else None,
        "log_tail": _tail(f"{RUNS}/b1_batch.log"),
        "val_ex_history": epochs,
        "b2_artifacts": sorted(os.listdir(f"{RES}/b2")) if os.path.isdir(f"{RES}/b2") else [],
        "runner_alive": _pgrep("b1_local_runner"),
        "b2_alive": _pgrep("b2_pipeline"),
    }


def _pgrep(marker):
    """Alive check that cannot match its own `bash -c` wrapper (E28).

    `pgrep -f <pat>` sees the shell that runs it, because that shell's command
    line contains <pat>. Bracketing the first character makes the pattern
    match the target process but not the literal string in the wrapper.
    """
    pat = f"[{marker[0]}]{marker[1:]}"
    return subprocess.run(f'pgrep -f "{pat}"', shell=True,
                          capture_output=True).returncode == 0


def _launch(script, log, marker):
    """Detached launch, refusing to duplicate an existing process."""
    if _pgrep(marker):
        return {"launched": False, "reason": f"{marker} already running"}
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    cmd = (f"cd {REPO} && setsid nohup python -u {script} </dev/null "
           f"> {log} 2>&1 & echo STARTED")
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    return {"launched": "STARTED" in out, "output": out}


def launch_b1():
    return _launch("notebooks/b1_local_runner.py", f"{RUNS}/b1_batch.log",
                   "b1_local_runner")


def launch_b2():
    return _launch("notebooks/b2_pipeline.py --stage all", f"{RES}/b2_pipeline.log",
                   "b2_pipeline")


def b2_plan():
    """Read-only B2 readiness check (E71): exit 0 means launchable."""
    proc = subprocess.run(
        ["python", "-u", "notebooks/b2_pipeline.py", "--stage", "plan"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )
    out = ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines()
    return {"exit": proc.returncode, "ready": proc.returncode == 0,
            "tail": "\n".join(out[-3:])}


def b2_status():
    files = []
    for name in ("seed_aggregate.json", "stats_pair_best_qwen.json",
                 "selection.json"):
        p = os.path.join(RES, "b2", name) if name != "selection.json" else os.path.join(RES, name)
        if os.path.isfile(p):
            files.append(name)
    required = {"seed_aggregate.json", "stats_pair_best_qwen.json"}
    return {"present": files, "complete": required <= set(files),
            "alive": _pgrep("b2_pipeline"),
            "log_tail": _tail(f"{RES}/b2_pipeline.log")}


def artifacts():
    """All small JSON artifacts, as {relative_path: parsed_json}.

    Transferring over the exec channel avoids the ssh/scp flakiness that made
    the tarball mirror fail silently (E30). Size-capped so the kernel response
    stays small; weights are mirrored separately.
    """
    out = {}
    cap = 200_000
    roots = [(RUNS, 2), (RES, 3)]
    for root, depth in roots:
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip("/").count("/")
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count("/") - base_depth >= depth:
                dirnames[:] = []
            for fn in filenames:
                if not fn.endswith(".json"):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(p) > cap:
                        continue
                    with open(p) as f:
                        out[os.path.relpath(p, "/content")] = json.load(f)
                except Exception:  # noqa: BLE001 - a corrupt file must not abort
                    out[os.path.relpath(p, "/content")] = "__unreadable__"
    return {"files": out, "count": len(out)}


def put_artifacts():
    """Materialise a base64 tar.gz of run JSON artifacts into /content (E32).

    Sent over the exec channel because ssh/scp are intermittently 429; without
    the artifacts the runner cannot see that earlier runs are finished and
    would repeat them (hours each).
    """
    import base64
    import io as _io
    import tarfile
    payload = os.environ.get("PAYLOAD_B64", "")
    if not payload:
        return {"ok": False, "reason": "no PAYLOAD_B64"}
    raw = base64.b64decode(payload)
    with tarfile.open(fileobj=_io.BytesIO(raw), mode="r:gz") as t:
        try:
            t.extractall("/content", filter="data")
        except TypeError:
            t.extractall("/content")
    restored = []
    for dirpath, _dn, fns in os.walk("/content/runs"):
        for fn in fns:
            if fn == "metrics.json":
                restored.append(os.path.relpath(dirpath, "/content/runs"))
    return {"ok": True, "bytes": len(raw), "metrics_present": sorted(restored)}


OPS = {"state": state, "launch_b1": launch_b1, "launch_b2": launch_b2,
       "b2_status": b2_status, "b2_plan": b2_plan,
       "artifacts": artifacts, "put_artifacts": put_artifacts}




def main():
    op = os.environ.get("OP", "state")
    fn = OPS.get(op)
    if fn is None:
        print(json.dumps({"error": f"unknown OP {op!r}", "known": list(OPS)}))
        return 1
    print("RESULT_JSON:", json.dumps(fn(), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
