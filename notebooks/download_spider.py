#!/usr/bin/env python3
"""Download Yale Spider 1.0 from Kaggle and stage it on Google Drive.

Dataset: https://www.kaggle.com/datasets/jeromeblanchet/yale-universitys-spider-10-nlp-dataset
(Yale University's Spider 1.0 — 10,181 questions / 5,693 SQL queries / 200 DBs)

Usage on Colab (after: from google.colab import drive; drive.mount('/content/drive')):

    # Option A — kagglehub (recommended; uses Colab secrets for auth)
    !pip -q install kagglehub
    !python notebooks/download_spider.py --work /content/drive/MyDrive/bitnet_v2

    # Option B — kaggle CLI (upload kaggle.json first; see AUTH below)
    !pip -q install kaggle
    !python notebooks/download_spider.py --work /content/drive/MyDrive/bitnet_v2 --method cli

Authentication (pick one):
  1. Colab Secrets: add a secret named KAGGLE_USERNAME and KAGGLE_KEY
     (from https://www.kaggle.com/settings -> API -> "Create New Token"),
     then kagglehub reads them automatically.
  2. Upload kaggle.json: place it at /content/kaggle.json (or ~/.kaggle/kaggle.json)
     before running; the script copies it into place.

After download, the dataset is copied to {work}/spider/ and verified for the
files prepare_spider.py needs: train_spider.json, dev.json, tables.json, database/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

KAGGLE_SLUG = "jeromeblanchet/yale-universitys-spider-10-nlp-dataset"
EXPECTED = ["train_spider.json", "dev.json", "tables.json"]


def run(cmd, cwd=None, timeout=600):
    print(f"\n>>> {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.stdout:
        print(r.stdout.strip()[:2000])
    if r.stderr:
        print("STDERR:", r.stderr.strip()[:500])
    return r.returncode, r.stdout, r.stderr


def find_spider_root(search_dir):
    """Locate the directory containing train_spider.json (handles nested layouts)."""
    for dirpath, _, files in os.walk(search_dir):
        if "train_spider.json" in files or "train.json" in files:
            return dirpath
    return None


def verify_spider(spider_dir):
    """Check that the expected Spider files exist; print structure."""
    print(f"\nVerifying Spider at: {spider_dir}")
    ok = True
    for name in EXPECTED:
        p = os.path.join(spider_dir, name)
        alt = os.path.join(spider_dir, "spider", name)
        if os.path.isfile(p):
            print(f"  [OK]   {name}")
        elif os.path.isfile(alt):
            print(f"  [OK]   spider/{name}")
        else:
            print(f"  [MISSING] {name}")
            ok = False

    # database dir
    db_dirs = [os.path.join(spider_dir, "database"),
               os.path.join(spider_dir, "spider", "database")]
    db_dir = next((d for d in db_dirs if os.path.isdir(d)), None)
    if db_dir:
        n = sum(1 for f in os.listdir(db_dir) if os.path.isdir(os.path.join(db_dir, f)))
        print(f"  [OK]   database/ with {n} database subdirectories")
    else:
        print("  [MISSING] database/")
        ok = False

    # quick counts
    for name in ("train_spider.json", "dev.json"):
        p = os.path.join(spider_dir, name)
        if not os.path.isfile(p):
            p = os.path.join(spider_dir, "spider", name)
        if os.path.isfile(p):
            with open(p) as f:
                data = json.load(f)
            print(f"  {name}: {len(data)} examples")

    # print top-level structure for transparency
    print(f"\n  Top-level contents of {spider_dir}:")
    for item in sorted(os.listdir(spider_dir)):
        full = os.path.join(spider_dir, item)
        kind = "dir" if os.path.isdir(full) else "file"
        print(f"    {item} ({kind})")
    return ok


def setup_kaggle_auth():
    """Make sure kaggle.json is in the standard location if present anywhere."""
    candidates = ["/content/kaggle.json",
                  os.path.expanduser("~/.kaggle/kaggle.json"),
                  "/root/.kaggle/kaggle.json"]
    for src in candidates:
        if os.path.isfile(src):
            dst = os.path.expanduser("~/.kaggle/kaggle.json")
            if src != dst:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                try:
                    os.chmod(dst, 0o600)
                except OSError:
                    pass
            print(f"  Found Kaggle credentials at {src}")
            return True
    # Colab Secrets fallback
    try:
        from google.colab import userdata
        u = userdata.get("KAGGLE_USERNAME")
        k = userdata.get("KAGGLE_KEY")
        if u and k:
            dst = os.path.expanduser("~/.kaggle/kaggle.json")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w") as f:
                json.dump({"username": u, "key": k}, f)
            os.chmod(dst, 0o600)
            print("  Using Kaggle credentials from Colab Secrets (KAGGLE_USERNAME/KAGGLE_KEY)")
            return True
    except Exception:
        pass
    return False


def download_via_kagglehub(work_dir):
    import kagglehub
    print("Downloading via kagglehub...")
    path = kagglehub.dataset_download(KAGGLE_SLUG)
    print(f"  kagglehub cached path: {path}")
    return path


def download_via_cli(work_dir):
    out = os.path.join(work_dir, "_spider_download")
    os.makedirs(out, exist_ok=True)
    rc, _, _ = run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG,
                    "-p", out, "--unzip"], timeout=600)
    if rc != 0:
        raise RuntimeError("kaggle CLI download failed — check credentials")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/content/drive/MyDrive/bitnet_v2",
                    help="persistent Drive workspace")
    ap.add_argument("--method", default="auto", choices=["auto", "kagglehub", "cli"],
                    help="download method (default: auto)")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if {work}/spider already exists")
    args = ap.parse_args()

    WORK = args.work
    spider_dir = os.path.join(WORK, "spider")
    os.makedirs(WORK, exist_ok=True)

    print("=" * 70)
    print("Spider 1.0 downloader (Yale) -> Google Drive")
    print("=" * 70)
    print(f"  WORK        = {WORK}")
    print(f"  SPIDER_DIR  = {spider_dir}")
    print(f"  KAGGLE_SLUG = {KAGGLE_SLUG}")

    # Skip if already present and valid
    if os.path.isdir(spider_dir) and not args.force:
        root = find_spider_root(spider_dir)
        if root and all(os.path.isfile(os.path.join(root, n)) for n in EXPECTED):
            print(f"\nSpider already present at {root} — skipping download.")
            print("  (use --force to re-download)")
            verify_spider(root)
            return

    # Auth
    if not setup_kaggle_auth():
        print("\n[ERROR] No Kaggle credentials found.")
        print("  Upload kaggle.json to /content/kaggle.json, OR add Colab Secrets")
        print("  KAGGLE_USERNAME + KAGGLE_KEY (from kaggle.com/settings -> API).")
        sys.exit(1)

    # Download
    if args.method == "kagglehub" or args.method == "auto":
        try:
            src = download_via_kagglehub(WORK)
            method_used = "kagglehub"
        except Exception as e:
            print(f"  kagglehub failed: {e}")
            if args.method == "auto":
                print("  falling back to kaggle CLI...")
                src = download_via_cli(WORK)
                method_used = "cli (fallback)"
            else:
                raise
    else:
        src = download_via_cli(WORK)
        method_used = "cli"

    print(f"\n  Downloaded via {method_used} -> {src}")

    # Locate the actual spider root (handle nested layouts)
    root = find_spider_root(src)
    if root is None:
        # maybe src itself contains the files
        root = src
    print(f"  Spider root located at: {root}")

    # Copy to Drive workspace (clean target)
    if os.path.exists(spider_dir):
        shutil.rmtree(spider_dir)
    os.makedirs(spider_dir, exist_ok=True)

    # Copy contents of root into spider_dir
    for item in os.listdir(root):
        s = os.path.join(root, item)
        d = os.path.join(spider_dir, item)
        if os.path.isdir(s):
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    print(f"  Copied Spider -> {spider_dir}")

    # Verify
    root2 = find_spider_root(spider_dir)
    ok = verify_spider(root2)
    if not ok:
        print("\n[WARN] Verification found missing files — inspect the structure above.")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("SUCCESS: Spider 1.0 is on Drive. Next step:")
    print(f"  !python notebooks/run_pilot.py --work {WORK} --spider_dir {spider_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
