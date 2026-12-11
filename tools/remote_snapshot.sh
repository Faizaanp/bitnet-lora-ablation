#!/bin/bash
# Remote snapshot: bundle all SMALL artifacts (json/logs, no weights) into one
# tarball for scp. Keeps a full metric trail even if the runtime is reclaimed.
set -u
cd /content/runs || exit 1
OUT=/tmp/snap.tgz
rm -f "$OUT"
# every json/log at depth<=2, plus the batch logs
find . -maxdepth 2 -type f \( -name '*.json' -o -name '*.log' -o -name '*.md' \) \
  -print0 | tar czf "$OUT" --null -T - 2>/dev/null
# also record what exists (dirs + sizes) for a quick structural audit
{
  echo "# snapshot $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "## dirs"
  find . -maxdepth 2 -type d | sort
  echo "## sizes"
  du -sh ./* 2>/dev/null | sort -k2
} > /tmp/snap_manifest.txt
ls -la "$OUT" /tmp/snap_manifest.txt
