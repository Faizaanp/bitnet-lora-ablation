#!/usr/bin/env python3
"""Extract an uploaded Spider archive.zip on Google Drive into {work}/spider/.

The user uploaded the Spider dataset as a zip (e.g. 'archive.zip') to
{work}/archive.zip. This script extracts it, locates the Spider root inside
(handles nested layouts like spider/, yale-universitys-spider-10-nlp-dataset/),
copies the contents to {work}/spider/, and verifies the expected files.

Usage on Colab:
    !cd /content/bitnet_v2 && python notebooks/extract_spider.py
    # or with explicit paths:
    !python notebooks/extract_spider.py --work /content/drive/MyDrive/bitnet_v2 --archive /content/drive/MyDrive/bitnet_v2/archive.zip
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile

EXPECTED = ["train_spider.json", "dev.json", "tables.json"]


def find_spider_root(search_dir):
    """Locate the directory containing train_spider.json (handles nested layouts)."""
    for dirpath, _, files in os.walk(search_dir):
        if "train_spider.json" in files or "train.json" in files:
            return dirpath
    return None


def verify_spider(spider_dir):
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

    db_dirs = [os.path.join(spider_dir, "database"),
               os.path.join(spider_dir, "spider", "database")]
    db_dir = next((d for d in db_dirs if os.path.isdir(d)), None)
    if db_dir:
        n = sum(1 for f in os.listdir(db_dir) if os.path.isdir(os.path.join(db_dir, f)))
        print(f"  [OK]   database/ with {n} database subdirectories")
    else:
        print("  [MISSING] database/")
        ok = False

    for name in ("train_spider.json", "dev.json"):
        p = os.path.join(spider_dir, name)
        if not os.path.isfile(p):
            p = os.path.join(spider_dir, "spider", name)
        if os.path.isfile(p):
            with open(p) as f:
                data = json.load(f)
            print(f"  {name}: {len(data)} examples")

    print(f"\n  Top-level contents of {spider_dir}:")
    for item in sorted(os.listdir(spider_dir)):
        full = os.path.join(spider_dir, item)
        kind = "dir" if os.path.isdir(full) else "file"
        print(f"    {item} ({kind})")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/content/drive/MyDrive/bitnet_v2",
                    help="persistent Drive workspace")
    ap.add_argument("--archive", default=None,
                    help="path to the uploaded zip (default: {work}/archive.zip)")
    ap.add_argument("--force", action="store_true",
                    help="re-extract even if {work}/spider already exists")
    args = ap.parse_args()

    WORK = args.work
    archive_path = args.archive or os.path.join(WORK, "archive.zip")
    spider_dir = os.path.join(WORK, "spider")

    print("=" * 70)
    print("Spider archive extractor -> Google Drive")
    print("=" * 70)
    print(f"  WORK         = {WORK}")
    print(f"  ARCHIVE      = {archive_path}")
    print(f"  SPIDER_DIR   = {spider_dir}")

    if not os.path.isfile(archive_path):
        print(f"\n[ERROR] Archive not found: {archive_path}")
        print("  Make sure you uploaded the zip to that path on Drive.")
        sys.exit(1)

    # Skip if already present and valid
    if os.path.isdir(spider_dir) and not args.force:
        root = find_spider_root(spider_dir)
        if root and all(os.path.isfile(os.path.join(root, n)) for n in EXPECTED):
            print(f"\nSpider already extracted at {root} — skipping.")
            print("  (use --force to re-extract)")
            verify_spider(root)
            return

    # Extract to temp dir
    tmp = tempfile.mkdtemp(prefix="spider_extract_")
    print(f"\nExtracting {archive_path} -> {tmp} ...")
    try:
        with zipfile.ZipFile(archive_path, "r") as z:
            members = z.namelist()
            print(f"  Archive contains {len(members)} entries")
            z.extractall(tmp)
    except zipfile.BadZipFile:
        print(f"\n[ERROR] {archive_path} is not a valid zip file.")
        sys.exit(1)

    # Locate spider root (handle nested layouts)
    root = find_spider_root(tmp)
    if root is None:
        print(f"\n[ERROR] Could not find train_spider.json inside {archive_path}")
        print("  Archive contents:")
        for dirpath, _, files in os.walk(tmp):
            for f in files[:5]:
                print(f"    {os.path.join(dirpath, f)}")
        sys.exit(1)

    print(f"  Spider root found at: {root}")

    # Copy to Drive workspace (clean target)
    if os.path.exists(spider_dir):
        shutil.rmtree(spider_dir)
    os.makedirs(spider_dir, exist_ok=True)

    for item in os.listdir(root):
        s = os.path.join(root, item)
        d = os.path.join(spider_dir, item)
        if os.path.isdir(s):
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    print(f"  Copied Spider -> {spider_dir}")

    # Cleanup temp
    shutil.rmtree(tmp, ignore_errors=True)

    # Verify
    root2 = find_spider_root(spider_dir)
    ok = verify_spider(root2)
    if not ok:
        print("\n[WARN] Verification found missing files — inspect the structure above.")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("SUCCESS: Spider 1.0 extracted on Drive. Next step:")
    print(f"  !python notebooks/run_pilot.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
