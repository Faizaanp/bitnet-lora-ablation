#!/bin/bash
# One-shot runtime setup for the BitNet v2 sweep (idempotent, re-runnable).
# Rebuilds: repo, Kaggle auth, Spider (166 DBs), prepared splits.
# Usage: bash /content/setup_runtime.sh
set -u
LOG=/content/setup.log
exec > >(tee -a "$LOG") 2>&1
echo "=== setup start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

echo "--- gpu ---"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "NO GPU"

echo "--- kaggle creds ---"
if [ -f /content/kaggle.json ]; then
  mkdir -p ~/.kaggle && cp /content/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json
  echo "creds installed"
else
  echo "MISSING /content/kaggle.json"
fi

echo "--- repo ---"
if [ ! -d /content/bitnet_v2/src ]; then
  mkdir -p /content/bitnet_v2
  unzip -q -o /content/conferencepaper.zip -d /content/bitnet_v2
fi
ls /content/bitnet_v2/src | head -5

echo "--- torchao guard (E11) ---"
pip -q uninstall -y torchao || true

echo "--- python deps (E29: setup previously skipped this; B2 stage D needs
bitsandbytes for Qwen 4-bit and would have crashed after B1 finished) ---"
pip -q install -r /content/bitnet_v2/requirements.txt 2>&1 | tail -3
python - <<'PY'
import importlib
need = ["torch", "transformers", "peft", "datasets", "accelerate", "bitsandbytes"]
missing = [m for m in need if importlib.util.find_spec(m) is None]
print("deps missing:", missing or "none")
PY

echo "--- spider ---"
if [ ! -f /content/spider/train_spider.json ]; then
  mkdir -p /content/spider_dl
  if [ ! -f /content/spider_dl/spider.zip ]; then
    cd /content/spider_dl && kaggle datasets download -d jeromeblanchet/yale-universitys-spider-10-nlp-dataset -q 2>&1 | tail -2
    mv -f /content/spider_dl/*.zip /content/spider_dl/spider.zip 2>/dev/null
  fi
  rm -rf /content/spider_x && mkdir -p /content/spider_x
  unzip -q -o /content/spider_dl/spider.zip -d /content/spider_x
  if [ -d /content/spider_x/spider ]; then mv /content/spider_x/spider /content/spider
  elif [ -d /content/spider_x/yale-universitys-spider-10-nlp-dataset/spider ]; then
    mv /content/spider_x/yale-universitys-spider-10-nlp-dataset/spider /content/spider
  else echo "UNEXPECTED spider layout"; find /content/spider_x -maxdepth 2 | head; fi
fi
echo "dbs: $(ls /content/spider/database 2>/dev/null | wc -l)"

echo "--- data prep (skips if present) ---"
if [ ! -f /content/data/data_audit.json ]; then
  cd /content/bitnet_v2 && python src/prepare_spider.py \
    --spider_dir /content/spider --output_dir /content/data 2>&1 | tail -6
fi
cat /content/data/data_audit.json 2>/dev/null

echo "=== setup done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
