#!/usr/bin/env python3
"""Unattended supervisor: wait for L4 capacity, then run the whole study.

Loop:
  1. Try `colab new -s bitnet --gpu L4` every `--retry` seconds until it
     succeeds (503 / "allocation refused" = capacity, not an error).
  2. Push the repo + helper scripts + Kaggle creds, run `setup_runtime.sh`
     (idempotent: repo, Spider 166 DBs, prepared splits).
  3. Launch `b1_local_runner.py` detached (setsid + nohup), poll the session
     every `--poll` seconds.
  4. If the session vanishes (reclaim), go to step 1: a fresh runtime is
     rebuilt and the runner resumes from the latest checkpoint-N.
  5. When all 9 B1 runs have metrics.json, launch `b2_pipeline.py` (stages
     A-F) the same way.
  6. Mirror json/log artifacts locally every cycle, and publish a compact
     status blob to temp.sh so progress is readable from anywhere.

Usage (local):
    python tools/supervisor.py                # run until B1+B2 done
    python tools/supervisor.py --b1-only      # stop after the 9 runs
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

COLAB = r"C:\Python313\Scripts\colab.exe"
SESSION = "bitnet"
REPO = Path(__file__).resolve().parents[1]
LOCAL_RUNS = REPO / "results" / "v2" / "colab_runs"
STATUS_FILE = REPO / "results" / "v2" / "supervisor_status.md"
KAGGLE = Path(os.path.expanduser("~/.kaggle/kaggle.json"))

CAPACITY_MARKERS = ("503", "capacity", "Allocation refused", "precondition failed")


def run(args, timeout=900, check=False):
    """subprocess.run with a tree-kill timeout (E89).

    Observed 2026-12-18: the `colab ssh` fallback launched B2, the direct
    colab.exe exited on timeout, but its ssh.exe child (plus ProxyCommand
    python) survived and inherited the stdout/stderr pipes. subprocess.run's
    TimeoutExpired path then blocked forever in communicate() waiting for
    those pipes to close - the loop froze silently while B2 ran. Kill the
    whole tree and bound the drain instead.
    """
    popen_kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                "text": True}
    if os.name != "nt":
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen(args, **popen_kw)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=60)
        else:
            import signal
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        try:
            out, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
            out, err = "", ""
        raise subprocess.TimeoutExpired(args, timeout, output=out,
                                       stderr=err)
    r = subprocess.CompletedProcess(args, proc.returncode, out, err)
    if check and r.returncode != 0:
        raise RuntimeError(f"{args[:3]} rc={r.returncode}: {(r.stderr or r.stdout)[:300]}")
    return r


def log(msg):
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    # Tests exercise pack_artifacts()/plan() and would otherwise append their
    # synthetic output to the real supervisor log (observed 2026-12-12).
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    with open(STATUS_FILE.parent / "supervisor.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ssh(cmd, force=True, timeout=900, retries=3):
    """Run a remote command. Retries the transient 429 'already-active SSH
    session' / connection-lost errors so status reporting never goes blank."""
    last = None
    for attempt in range(retries):
        args = [COLAB, "ssh", "-s", SESSION]
        if force:
            args.append("--force")
        args += ["--", cmd]
        try:
            r = run(args, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 — timeout/connection drop
            last = r if False else None
            log(f"ssh attempt {attempt + 1} failed: {type(exc).__name__}")
            time.sleep(10)
            continue
        blob = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0 and not any(
                m in blob for m in ("Already-active SSH session", "HTTP 429")):
            return r
        log(f"ssh attempt {attempt + 1} rc={r.returncode}: {blob.strip()[:90]}")
        last = r
        time.sleep(10)
    return last if last is not None else run([COLAB, "sessions"], timeout=60)


def scp(local, remote):
    return run(["scp",
                "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=NUL",
                str(local), f"root@colab:{remote}"], timeout=1800)


def session_alive():
    r = run([COLAB, "sessions"], timeout=120)
    return SESSION in r.stdout


def try_allocate(accelerator="L4", timeout=240):
    log(f"allocate attempt: {accelerator}")
    r = run([COLAB, "new", "-s", SESSION, "--gpu", accelerator], timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 and "READY" in out:
        return True, out
    return False, out


def provision():
    """Push everything and run the idempotent setup script."""
    zip_path = REPO / "conferencepaper.zip"
    # Helper scripts must be present on the runtime: without remote_weights.sh
    # the weight mirror fails silently (rc=127) and a reclaim loses the
    # in-flight run. Observed 2026-12-12 (E35).
    helpers = [
        (zip_path, "/content/conferencepaper.zip"),
        (REPO / "tools" / "setup_runtime.sh", "/content/setup_runtime.sh"),
        (REPO / "tools" / "remote_weights.sh", "/content/remote_weights.sh"),
        (REPO / "tools" / "remote_snapshot.sh", "/content/remote_snapshot.sh"),
        (KAGGLE, "/content/kaggle.json"),
    ]
    for local, remote in helpers:
        if local.exists():
            scp(local, remote)
        else:
            log(f"[warn] helper missing locally: {local}")
    ssh("chmod +x /content/remote_weights.sh /content/remote_snapshot.sh "
        "2>/dev/null || true", timeout=120)
    r = ssh("bash /content/setup_runtime.sh 2>&1 | tail -6", timeout=1800)
    tail = (r.stdout or r.stderr or "").strip().splitlines()[-4:]
    log("provision: " + " | ".join(tail))


def _safe_extract(tar, dest):
    """Extract with the data filter where available (Python >=3.12); the
    filter becomes mandatory-by-default in 3.14."""
    try:
        tar.extractall(dest, filter="data")
    except TypeError:            # Python 3.11
        tar.extractall(dest)


def mirror_weights():
    """Pull the newest checkpoint-N per run to local disk (resume insurance).

    E82: bounded. With ssh's default 900 s timeout and 3 retries, a wedged
    SSH channel froze the whole supervisor loop for up to 45 minutes (nothing
    mirrored, no progress line, no heartbeat), which looked exactly like the
    silent deaths observed on 2026-12-14. A failed weight mirror now costs one
    short attempt; the next poll retries.
    """
    r = ssh("bash /content/remote_weights.sh", timeout=120, retries=1)
    listing = (r.stdout or "").strip().splitlines()
    if not listing:
        return 0
    dest_root = LOCAL_RUNS / "_weights"
    dest_root.mkdir(parents=True, exist_ok=True)
    got = 0
    for line in listing:
        parts = line.split()
        if len(parts) != 2:
            continue
        label, ckpt = parts
        dest = dest_root / label
        dest.mkdir(parents=True, exist_ok=True)
        tgz = dest / f"{ckpt}.tgz"
        rr = run(["scp",
                  "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
                  "-o", "StrictHostKeyChecking=no",
                  "-o", "UserKnownHostsFile=NUL",
                  f"root@colab:/tmp/w_{label}.tgz", str(tgz)], timeout=240)
        if rr.returncode == 0 and tgz.exists():
            import tarfile
            with tarfile.open(tgz) as t:
                _safe_extract(t, dest)
            tgz.unlink(missing_ok=True)
            # keep only the newest locally
            for old in dest.iterdir():
                if old.is_dir() and old.name.startswith("checkpoint-") and old.name != ckpt:
                    shutil.rmtree(old, ignore_errors=True)
            got += 1
        else:
            # E82: one blocked channel is enough; don't stall the loop for
            # every remaining run.
            log(f"[warn] weight mirror failed for {label} (rc={rr.returncode})")
            break
    if got:
        log(f"weights mirrored for {got} run(s)")
    return got


def latest_snapshots(n=5):
    """Newest timestamped artifact snapshots (newest first)."""
    if not LOCAL_RUNS.is_dir():
        return []
    snaps = [d for d in LOCAL_RUNS.iterdir()
             if d.is_dir() and re.match(r"\d{8}_\d{6}$", d.name)]
    return sorted(snaps, key=lambda p: p.name, reverse=True)[:n]


def pack_artifacts(out_tgz):
    """Bundle the newest copy of every run's JSON artifacts (E32).

    Without this, a reclaimed runtime restores only weights, so
    `b1_local_runner` sees no metrics.json and **re-runs completed configs**
    from scratch (~5 h each). Newest snapshot wins per file.
    """
    import tarfile
    seen = {}
    for snap in latest_snapshots():
        # E74: pack results/** too. B2's selection evals, full-dev summaries
        # and statistics live under /content/results, and the exec mirror
        # already carries them into the snapshot; ignoring them here meant a
        # reclaim mid-B2 lost every finished evaluation and re-ran hours of GPU.
        for sub in ("runs", "results"):
            root = snap / sub
            if not root.is_dir():
                continue
            for f in root.rglob("*.json"):
                key = f.relative_to(snap).as_posix()
                seen.setdefault(key, f)          # newest snapshot wins
    if not seen:
        return None
    out_tgz = Path(out_tgz)
    with tarfile.open(out_tgz, "w:gz") as t:
        for rel, src in seen.items():
            t.add(str(src), arcname=rel)
    log(f"packed {len(seen)} artifact files -> {out_tgz.name}")
    return out_tgz


def restore_artifacts():
    """Push mirrored JSON artifacts back so completed runs are recognised.

    Prefers the exec channel (base64 payload in an env var): ssh/scp are
    intermittently 429 and a failed restore silently makes the runner repeat
    finished configs. Falls back to scp.
    """
    tgz = pack_artifacts(LOCAL_RUNS / "_artifacts.tgz")
    if tgz is None:
        log("restore_artifacts: no local snapshots yet")
        return

    import base64
    raw = tgz.read_bytes()
    if len(raw) < 512_000:                    # env-var payload must stay small
        payload = base64.b64encode(raw).decode("ascii")
        try:
            r = run([COLAB, "exec", "-s", SESSION,
                     "-f", str(REPO / "tools" / "remote_ops.py"),
                     "--env", "OP=put_artifacts",
                     "--env", f"PAYLOAD_B64={payload}",
                     "--timeout", "180"], timeout=420)
            out = (r.stdout or "") + (r.stderr or "")
            m = re.search(r"RESULT_JSON:\s*(\{.*\})", out, re.S)
            if m and json.loads(m.group(1)).get("ok"):
                info = json.loads(m.group(1))
                log(f"artifacts restored via exec ({info.get('bytes')} B); "
                    f"completed runs visible: {info.get('metrics_present')}")
                tgz.unlink(missing_ok=True)
                return
            log("exec artifact restore unavailable; trying scp")
        except Exception as exc:  # noqa: BLE001
            log(f"exec artifact restore failed: {type(exc).__name__}")

    ssh("mkdir -p /content/runs", timeout=300)
    rr = run(["scp",
              "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
              "-o", "StrictHostKeyChecking=no",
              "-o", "UserKnownHostsFile=NUL",
              str(tgz), "root@colab:/tmp/"], timeout=1800)
    if rr.returncode == 0:
        ssh("cd /content && tar xzf /tmp/_artifacts.tgz && rm -f /tmp/_artifacts.tgz",
            timeout=600)
        log("restored JSON artifacts via scp")
    else:
        log(f"[warn] artifact restore failed entirely rc={rr.returncode}")
    tgz.unlink(missing_ok=True)
    try:
        fill_missing_tracked()
    except Exception as exc:  # noqa: BLE001 — never fail a restore over this
        log(f"[warn] tracked-file fill failed: {exc}")


def tracked_history_files(tracked_root):
    """All tracked b1_histories files as (run, name, path)."""
    tracked_root = Path(tracked_root)
    if not tracked_root.is_dir():
        return []
    out = []
    for run_dir in sorted(tracked_root.iterdir()):
        if not run_dir.is_dir():
            continue
        for name in ("metrics.json", "eval_history.json", "run_config.json"):
            local = run_dir / name
            if local.is_file():
                out.append((run_dir.name, name, local))
    return out


def missing_tracked_plan(tracked_root, exists_fn):
    """Tracked files whose runtime copy is absent (pure, testable, E85)."""
    return [(run, name, local)
            for run, name, local in tracked_history_files(tracked_root)
            if not exists_fn(f"/content/runs/{run}/{name}")]


def fill_missing_tracked():
    """Push tracked history files whose runtime copy is missing (E85)."""
    tracked_root = REPO / "results" / "v2" / "b1_histories"
    files = tracked_history_files(tracked_root)
    if not files:
        return 0
    probe = "; ".join(
        f"test -f /content/runs/{run}/{name} || echo MISSING__{run}__{name}"
        for run, name, _ in files)
    r = ssh(probe, timeout=180, retries=2)
    blob = (r.stdout or "") if r is not None else ""
    pushed = 0
    for run, name, local in files:
        if f"MISSING__{run}__{name}" in blob:
            scp(local, f"root@colab:/content/runs/{run}/{name}")
            pushed += 1
            log(f"E85 filled missing {run}/{name} from tracked b1_histories")
    return pushed


def pack_checkpoint(ckpt_dir, out_tgz=None, extra_dirs=None):
    """Tar one checkpoint directory for transfer (pure local I/O, testable).

    ``extra_dirs`` carries sibling ``checkpoint_epoch{N}`` saves so a restore
    also brings back the adapter that evaluation calls "best epoch" (E65).

    Returns the tarball path. The archive root is the checkpoint's own name so
    the remote side can simply `tar xzf` inside the run directory, which is
    what `restore_weights` does.
    """
    import tarfile
    ckpt_dir = Path(ckpt_dir)
    out = Path(out_tgz) if out_tgz else ckpt_dir.parent / f"{ckpt_dir.name}.tgz"
    with tarfile.open(out, "w:gz") as t:
        t.add(str(ckpt_dir), arcname=ckpt_dir.name)
        # E65: carry the epoch-level saves in the same archive. They are what
        # evaluation needs ("best epoch"), and they are small relative to the
        # step checkpoint that is already being transferred.
        for extra in extra_dirs or ():
            extra = Path(extra)
            if extra.is_dir() and extra.name.startswith("checkpoint_epoch"):
                t.add(str(extra), arcname=extra.name)
    return out


def is_resumable_checkpoint(ckpt_dir):
    """True only when Trainer can actually resume from this directory.

    E37: a checkpoint holding adapter_model.safetensors but not
    trainer_state.json/optimizer.pt cannot be resumed -- Trainer raises
    ValueError on the missing trainer_state, so the run dies instead of
    continuing. Restoring such a directory is worse than restoring none.
    """
    ckpt_dir = Path(ckpt_dir)
    return ((ckpt_dir / "trainer_state.json").is_file()
            and (ckpt_dir / "optimizer.pt").is_file())


def newest_local_checkpoint(label_dir):
    """Highest numeric *resumable* checkpoint-* inside a mirrored run dir.

    Returns None when no mirrored checkpoint is complete, so the caller
    restores nothing and the run starts clean instead of resuming into a
    ValueError.
    """
    label_dir = Path(label_dir)
    if not label_dir.is_dir():
        return None
    ckpts = [d for d in label_dir.iterdir()
             if d.is_dir() and d.name.startswith("checkpoint-")
             and d.name.split("-")[-1].isdigit()]
    ckpts = [c for c in ckpts if is_resumable_checkpoint(c)]
    if not ckpts:
        return None
    return sorted(ckpts, key=lambda p: int(p.name.split("-")[-1]))[-1]


def restore_weights():
    """After a reclaim: push mirrored checkpoints back so --resume works."""
    src_root = LOCAL_RUNS / "_weights"
    if not src_root.is_dir():
        return
    for label_dir in sorted(src_root.iterdir()):
        if not label_dir.is_dir():
            continue
        newest = newest_local_checkpoint(label_dir)
        if newest is None:
            continue
        # E65: bring the epoch saves back too, otherwise the restored run can be
        # resumed but its best-epoch adapter (what evaluation loads) is missing.
        extras = [d for d in label_dir.iterdir()
                  if d.is_dir() and d.name.startswith("checkpoint_epoch")]
        local_tgz = pack_checkpoint(newest, extra_dirs=extras)
        ssh(f"mkdir -p /content/runs/{label_dir.name}", timeout=300)
        rr = run(["scp",
                  "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
                  "-o", "StrictHostKeyChecking=no",
                  "-o", "UserKnownHostsFile=NUL",
                  str(local_tgz),
                  f"root@colab:/content/runs/{label_dir.name}/"], timeout=1800)
        local_tgz.unlink(missing_ok=True)
        if rr.returncode == 0:
            ssh(f"cd /content/runs/{label_dir.name} && tar xzf {newest.name}.tgz && "
                f"rm -f {newest.name}.tgz", timeout=600)
            log(f"restored {label_dir.name}/{newest.name}")
        else:
            log(f"[warn] restore scp failed for {label_dir.name}/{newest.name} "
                f"(rc={rr.returncode})")
    # strip stale log so resume output is attributable to this run
    ssh("mv -f /content/runs/b1_batch.log /content/runs/b1_batch.prev.log "
        "2>/dev/null || true", timeout=120)


def remote_op(op, timeout=180):
    """Run a remote operation through `colab exec` (E27).

    Returns the parsed JSON payload, or None when the op fails. This is the
    decision path for progress and launches: it survives the 429s that break
    `colab ssh`, which must therefore be used only where file transfer is
    required (scp).
    """
    f = REPO / "tools" / "remote_ops.py"
    if not f.is_file():
        return None
    try:
        r = run([COLAB, "exec", "-s", SESSION, "-f", str(f),
                 "--env", f"OP={op}", "--timeout", str(max(30, timeout))],
                timeout=timeout + 120)
    except Exception as exc:  # noqa: BLE001
        log(f"exec {op} failed: {type(exc).__name__}")
        return None
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"RESULT_JSON:\s*(\{.*\})", out, re.S)
    if not m:
        log(f"exec {op}: no RESULT_JSON ({out.strip()[:100]})")
        return None
    try:
        return json.loads(m.group(1))
    except Exception:  # noqa: BLE001
        return None


def remote_state():
    """(n_done, n_partial, latest_loss, b2_done) from the runtime.

    Prefers the exec channel; falls back to ssh when exec is unavailable.
    """
    st = remote_op("state")
    if st is not None:
        try:
            done = int(st.get("done", 0))
            part = int(st.get("partial", 0))
        except (TypeError, ValueError):
            done, part = 0, 0
        loss = st.get("log_tail") or ""
        return done, part, loss, len(st.get("b2_artifacts") or [])

    cmd = (
        "echo DONE=$(ls -d /content/runs/bitnet_* 2>/dev/null | "
        "while read d; do [ -f $d/metrics.json ] && echo x; done | wc -l); "
        "echo PART=$(ls -d /content/runs/bitnet_* 2>/dev/null | wc -l); "
        "echo LOSS=$(grep -a loss /content/runs/b1_batch.log 2>/dev/null | tail -1); "
        "echo B2=$(ls /content/results/b2 2>/dev/null | wc -l)"
    )
    r = ssh(cmd, timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    g = lambda k: (re.search(rf"{k}=([^\n]+)", out) or [None, ""])[1].strip()
    try:
        done, part = int(g("DONE") or 0), int(g("PART") or 0)
    except ValueError:
        done, part = 0, 0
    return done, part, g("LOSS"), g("B2")


def runner_alive():
    """True if the detached B1 runner process exists on the runtime."""
    st = remote_op("state")
    if st is not None:
        return bool(st.get("runner_alive", True))
    try:
        r = ssh("pgrep -f \"[b]1_local_runner\" >/dev/null && echo YES || echo NO",
                timeout=180)
        return "YES" in ((r.stdout or "") + (r.stderr or ""))
    except Exception:  # noqa: BLE001
        return True       # unknown -> don't launch a duplicate


def mirror_artifacts(tag):
    """Copy JSON artifacts from the runtime to the local repo.

    Primary path is the exec channel (`OP=artifacts`), which needs no ssh/scp
    and therefore survives the 429s that made the old tarball mirror fail
    silently (E30). Falls back to the tarball over ssh.
    """
    dest = LOCAL_RUNS / tag
    dest.mkdir(parents=True, exist_ok=True)

    payload = remote_op("artifacts", timeout=300)
    if payload and isinstance(payload.get("files"), dict):
        n = 0
        for rel, content in payload["files"].items():
            if content == "__unreadable__":
                continue
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(content, f, indent=2)
            n += 1
        log(f"mirror {tag}: {n} json files (exec)")
        return n

    ssh("bash /content/remote_snapshot.sh >/dev/null 2>&1 || true", timeout=600)
    r = run(["scp",
             "-o", f"ProxyCommand={COLAB} ssh --proxy-mode -s {SESSION}",
             "-o", "StrictHostKeyChecking=no",
             "-o", "UserKnownHostsFile=NUL",
             "root@colab:/tmp/snap.tgz", str(dest / "snap.tgz")], timeout=900)
    if r.returncode != 0 or not (dest / "snap.tgz").exists():
        log(f"mirror {tag}: FAILED (exec unavailable, scp rc={r.returncode})")
        return 0
    import tarfile
    with tarfile.open(dest / "snap.tgz") as t:
        _safe_extract(t, dest)
    (dest / "snap.tgz").unlink(missing_ok=True)
    n = sum(1 for _ in dest.rglob("*.json"))
    log(f"mirror {tag}: {n} json files (tar)")
    return n


def publish_status(text):
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(text, encoding="utf-8")
    # temp.sh is the one upload endpoint verified reachable from this machine
    r = run(["curl.exe", "-s", "-F", f"file=@{STATUS_FILE}", "https://temp.sh/upload"],
            timeout=120)
    url = (r.stdout or "").strip().splitlines()[-1:] or [""]
    return url[0] if url and url[0].startswith("http") else "(upload failed)"


B1_TOTAL = 9
B2_DONE_FILES = ("seed_aggregate.json", "stats_pair_best_qwen.json")


def adopt_if_running(done, launched_b2, b1_only, b2_status):
    """True when B2 is already running and must be adopted, not relaunched (E86).

    launch_b2 timed out after the process had started (2026-12-16), and a
    supervisor restart while B2 runs would otherwise start a second pipeline on
    the same GPU and output files.
    """
    if launched_b2:
        return True
    if done < B1_TOTAL or b1_only:
        return False
    return bool((b2_status or {}).get("alive"))


def should_launch_b2(done: int, launched_b2: bool, b1_only: bool,
                     preflight_ready: bool = True) -> bool:
    """B1 -> B2 handoff decision (spec §13 phase 1 -> phase 2).

    Launch only when all 9 sweep runs have metrics.json, B2 has not already
    been launched, the operator did not request --b1-only, and B2's own
    preflight says the artifacts it needs are present (E71).

    The preflight is what catches a run whose adapter is missing or a data file
    that never got restored - conditions under which launching would spend the
    first hour of a ~40 h phase failing identically nine times.
    """
    return (done >= B1_TOTAL and not launched_b2 and not b1_only
            and preflight_ready)


def b2_is_complete(present, *_legacy) -> bool:
    """True only when BOTH statistics artifacts are present (E73).

    Previously this compared a *count* of evidence files, and `selection.json`
    was counted too. Since stage F writes seed_aggregate.json before running the
    pair test, a failed or skipped test left [selection.json,
    seed_aggregate.json] = 2 and the supervisor declared the phase done without
    stats_pair_best_qwen.json - the paper's significance result never produced.
    """
    if isinstance(present, bool):
        return False
    if isinstance(present, int):
        # legacy callers passed a count; a count cannot prove membership
        return present >= len(B2_DONE_FILES) + 1
    names = set(present or ())
    return set(B2_DONE_FILES) <= names


def relaunch_was_noop(res):
    """True when launch_b2 refused because a pipeline is already running (E87).

    A transient exec timeout makes b2_status return {} (not alive), so the
    supervisor tries to relaunch a perfectly healthy B2. launch_b2 refuses
    ("already running"); that refusal must not consume the bounded relaunch
    budget or a real death later would go unhandled.
    """
    return (isinstance(res, dict) and res.get("launched") is False
            and "already running" in str(res.get("reason", "")))


def b2_needs_relaunch(status, relaunches, max_relaunches=3) -> bool:
    """Restart a dead B2 pipeline while work remains (E57).

    b2_pipeline skips every artifact it already produced, so relaunching is
    safe and resumes rather than repeats. Without this, a crash at hour 20 left
    the supervisor polling a finished-looking runtime until a human noticed:
    ``launched_b2`` was set once and never reconsidered.

    Bounded so a pipeline that dies immediately on a real bug cannot spin.
    """
    if (status or {}).get("complete"):
        return False
    if (status or {}).get("alive"):
        return False
    return int(relaunches) < int(max_relaunches)


def runner_needs_relaunch(done: int, launched_b2: bool, alive: bool) -> bool:
    """Relaunch the B1 runner only if work remains and it is not running.

    Guards against launching a duplicate while the runner is alive, and
    against relaunching after B1 is finished (B2 owns the GPU by then).
    """
    return (not alive) and done < B1_TOTAL and not launched_b2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry", type=int, default=180, help="seconds between attempts")
    ap.add_argument("--poll", type=int, default=600, help="seconds between progress polls")
    ap.add_argument("--b1-only", action="store_true")
    ap.add_argument("--accelerators", default="L4",
                    help="allocation order (default L4 only: cheaper). Both L4 and "
                         "G4 are Ada/BF16-native; the GPU name is recorded in every "
                         "metrics.json environment.gpu_name")
    args = ap.parse_args()
    accels = [a.strip().upper() for a in args.accelerators.split(",") if a.strip()]

    log(f"supervisor start (retry {args.retry}s, poll {args.poll}s, "
        f"accelerators {accels})")
    launched_b2 = False
    b2_relaunches = 0
    accel_i = 0
    while True:
        try:
            if not session_alive():
                accelerator = accels[accel_i % len(accels)]
                ok, out = try_allocate(accelerator)
                if not ok:
                    cap = any(m in out for m in CAPACITY_MARKERS)
                    log(("capacity wait: " if cap else "allocate failed: ")
                        + out.strip().replace("\n", " ")[-160:])
                    accel_i += 1          # rotate: L4 -> G4 -> L4 ...
                    time.sleep(args.retry)
                    continue
                log(f"GPU allocated ({accelerator})")
                time.sleep(20)          # let sshd come up
                provision()
                restore_artifacts()     # E32: keep completed runs recognised
                restore_weights()       # resume from locally mirrored checkpoints
                res = remote_op("launch_b1")
                if res is None:
                    ssh(f"mkdir -p /content/runs; cd /content/bitnet_v2 && setsid nohup "
                        f"python -u notebooks/b1_local_runner.py </dev/null "
                        f"> /content/runs/b1_batch.log 2>&1 & sleep 2; echo LAUNCHED")
                log(f"B1 runner launch: {res or 'via ssh'}")
            else:
                # session survived but the runner may have died (OOM, crash)
                done_now, part_now, _, _ = remote_state()
                if part_now == 0 and latest_snapshots():
                    # fresh/reprovisioned runtime: bring artifacts back BEFORE
                    # relaunching, or finished configs get repeated (E32)
                    log("runtime has no runs but local snapshots exist - restoring")
                    restore_artifacts()
                    done_now, part_now, _, _ = remote_state()
                if runner_needs_relaunch(done_now, launched_b2, runner_alive()):
                    log("session alive but B1 runner is gone - relaunching")
                    res = remote_op("launch_b1")
                    if res is None:
                        ssh(f"cd /content/bitnet_v2 && setsid nohup python -u "
                            f"notebooks/b1_local_runner.py </dev/null "
                            f">> /content/runs/b1_batch.log 2>&1 & sleep 2; echo RELAUNCHED")
                    log(f"relaunch: {res or 'via ssh'}")

            done, part, loss, b2 = remote_state()
            tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                mirror_artifacts(tag)
            except Exception as exc:  # noqa: BLE001
                log(f"mirror failed: {exc}")
            # E82: heartbeat BEFORE the weight mirror. A blocked scp used to
            # keep the process alive with no heartbeat and no log line, which
            # was indistinguishable from a dead supervisor.
            try:
                (REPO / "results" / "v2" / "supervisor_heartbeat.txt").write_text(
                    f"{dt.datetime.now().isoformat(timespec='seconds')} "
                    f"pid={os.getpid()} done={done} stage=weights\n",
                    encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
            try:
                mirror_weights()
            except Exception as exc:  # noqa: BLE001
                log(f"weight mirror failed: {exc}")

            status = (f"# BitNet v2 supervisor status\n\n"
                      f"updated: {dt.datetime.now().isoformat(timespec='seconds')}\n"
                      f"B1 complete: {done}/9 (dirs: {part})\n"
                      f"latest loss: {loss or 'n/a'}\n"
                      f"b2 artifacts: {b2}\n")
            url = publish_status(status)
            log(f"progress {done}/9 | {loss} | status: {url}")
            # E81: heartbeat file so a silent supervisor death (observed
            # 2026-12-14 15:56, no traceback) can be detected by staleness.
            try:
                (REPO / "results" / "v2" / "supervisor_heartbeat.txt").write_text(
                    f"{dt.datetime.now().isoformat(timespec='seconds')} "
                    f"pid={os.getpid()} done={done}\n", encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass

            ready = None
            if done >= B1_TOTAL and not launched_b2 and not args.b1_only:
                if adopt_if_running(done, launched_b2, args.b1_only,
                                    remote_op("b2_status") or {}):
                    launched_b2 = True
                    log("B2 already running - adopting the existing pipeline "
                        "(not launching a second)")
                else:
                    plan = remote_op("b2_plan", timeout=420) or {}
                    ready = bool(plan.get("ready"))
                    if not ready:
                        log("B2 preflight not ready - not launching: "
                            f"exit={plan.get('exit')} {str(plan.get('tail'))[-200:]}")

            if should_launch_b2(done, launched_b2, args.b1_only,
                                preflight_ready=bool(ready)):
                res = remote_op("launch_b2")
                if res is None:
                    ssh("cd /content/bitnet_v2 && setsid nohup python -u "
                        "notebooks/b2_pipeline.py --stage all </dev/null "
                        "> /content/results/b2_pipeline.log 2>&1 & sleep 2; echo B2_LAUNCHED",
                        timeout=180, retries=1)
                launched_b2 = True
                log(f"B2 pipeline launch: {res or 'via ssh'}")
            elif done >= B1_TOTAL and args.b1_only:
                log("B1 complete (--b1-only) - stopping")
                return 0

            if launched_b2:
                st = remote_op("b2_status") or {}
                present = list(st.get("present") or [])
                if b2_is_complete(present):
                    log(f"B2 statistics present {st.get('present')} - supervisor done")
                    mirror_artifacts(dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
                    return 0
                if b2_needs_relaunch(st, b2_relaunches):
                    res = remote_op("launch_b2")
                    if res is None:
                        ssh("cd /content/bitnet_v2 && setsid nohup python -u "
                            "notebooks/b2_pipeline.py --stage all </dev/null "
                            ">> /content/results/b2_pipeline.log 2>&1 & sleep 2; echo B2_RELAUNCHED",
                            timeout=180, retries=1)
                    if relaunch_was_noop(res):
                        log("B2 is alive (relaunch refused as already running) - "
                            "status timeout, not counting against the budget")
                    else:
                        b2_relaunches += 1
                        log(f"B2 pipeline died - relaunch {b2_relaunches}/3: {res or 'via ssh'}")
                elif not st.get("alive"):
                    log("[warn] B2 is dead and relaunch budget is spent; "
                        f"log tail: {str(st.get('log_tail'))[-160:]}")
        except Exception as exc:  # noqa: BLE001 — never die unattended
            log(f"iteration error (continuing): {type(exc).__name__}: {exc}")

        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
