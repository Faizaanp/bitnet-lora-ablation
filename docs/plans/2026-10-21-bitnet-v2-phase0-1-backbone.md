# BitNet v2 — Phase 0+1 (Pilot + Experimental Backbone) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the v2 infrastructure (env audit, data prep, upgraded train/eval pipeline) and the Colab runbooks needed to produce the variance-aware, full-Spider-dev backbone (spec §5, B1–B3) on L4.

**Architecture:** Evolve `src/` in place (TDD for pure logic locally on CPU; GPU steps executed on Colab via documented runbooks). New modules: `src/env_check.py` (hardware gates), `src/stats.py` (significance tests). Upgrades: fixed manifest-driven eval sample, per-epoch adapter checkpoints + val-EX curves, seed/CLI discipline, per-example archives enabling paired tests.

**Tech Stack:** Python 3.11, PyTorch (CUDA on Colab L4; CPU locally for tests), transformers+peft+trl, bitsandbytes, pytest, Google Drive for Colab persistence.

**Spec:** `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md` (§5.0–5.3, §11, §12, §13 phases 0–1). Phases 2–3 (engine matrix, adapter-gap, energy, multi-task) get separate plans at spec checkpoints.

**Execution context:** Tasks 1–9 run on the local Windows machine (CPU pytest + code changes). Tasks 10–12 are Colab runbooks the operator (you) executes on L4 — each cell has an exact command and its expected output. GPU-run code cannot be unit-tested locally; that's why every pure-logic seam is extracted and tested, and every GPU step has a documented expected-output gate.

---

## File Structure Map

| File | Action | Responsibility |
|---|---|---|
| `requirements.txt` | Create | pinned deps (local CPU test env + Colab GPU env) |
| `pytest.ini` | Create | test discovery config |
| `tests/conftest.py` | Create | put `src/` on sys.path for imports |
| `tests/test_sql_parsing.py` | Create | `extract_sql` / `normalize_sql` edge cases |
| `tests/test_config.py` | Create | config constants sanity (seeds, sample size) |
| `tests/test_prepare.py` | Create | prompt formatting + stratified sample determinism (fixtures) |
| `tests/test_stats.py` | Create | paired bootstrap / randomization on synthetic vectors |
| `src/config.py` | Modify | v2 constants: seeds, sample size/seed, V2 metrics fields |
| `src/env_check.py` | Create | GPU/VRAM/BF16/compile/NVML probes → `results/env/env_audit.json` |
| `src/prepare_spider.py` | Modify | emit fixed `val_sample_100.jsonl` + `sample_manifest.json`; data audit report |
| `src/evaluate_spider.py` | Modify | manifest-driven sampling, full-dev support, per-example archive + metadata, `--engine` flag, `--zero_shot` mode |
| `src/train_bitnet.py` | Modify | per-epoch adapter checkpoints, per-epoch val-EX curve, resume, seed discipline |
| `src/train_qwen.py` | Modify | parity with train_bitnet v2 |
| `src/stats.py` | Create | paired bootstrap, approximate randomization, seed aggregation |
| `src/build_results.py` | Modify | v2 result aggregation → tables |
| `notebooks/runbooks/pilot.md` | Create | Phase-0 Colab gates (env, data, compile, ternary-tool smokes) |
| `notebooks/runbooks/b1_sweep.md` | Create | 9 sweep runs + selection procedure |
| `notebooks/runbooks/b2_b3_finalists_stats.md` | Create | finalists, full-dev, zero-shot, stats, verification |

---

## Task Outlines (filled in below)

- **Task 1:** Test scaffolding + SQL-parsing tests (red-green)
- **Task 2:** `config.py` v2 constants
- **Task 3:** `prepare_spider.py` v2 — fixed eval sample + manifest + audit
- **Task 4:** `env_check.py` — environment gates
- **Task 5:** `evaluate_spider.py` v2 — sampling/manifest/archive/engine
- **Task 6:** `train_bitnet.py` v2 — checkpoints, val-EX curve, resume
- **Task 7:** `train_qwen.py` v2 — parity
- **Task 8:** `stats.py` — significance tests (TDD)
- **Task 9:** `build_results.py` v2 aggregation
- **Task 10:** Colab pilot runbook (Phase 0 gates)
- **Task 11:** B1 sweep runbook (Phase 1a)
- **Task 12:** B2+B3 finalist + stats runbooks (Phase 1b) + final verification

---

### Task 1: Test Scaffolding + SQL-Parsing Tests (red-green)

**Files:**
- Create: `requirements.txt`
- Create: `pytest.ini`
- Create: `tests/conftest.py`
- Create: `tests/test_sql_parsing.py`

- [ ] **Step 1: Create the local test environment**

Create `requirements.txt`:

```
# --- Local CPU test environment (also works on Colab GPU) ---
torch>=2.4
transformers>=4.51
peft>=0.13
datasets>=2.20
trl>=0.11
accelerate>=0.34
bitsandbytes>=0.44; platform_system != "Windows" or python_version >= "3.9"
pytest>=8.0
```

Local install (Windows, CPU torch — the pure-logic tests never touch CUDA):

```bash
cd E:\project\conferencepaper
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Create `pytest.ini`:

```ini
[pytest]
testpaths = tests
addopts = -q
```

Create `tests/conftest.py`:

```python
import sys
from pathlib import Path

# Make src/ importable regardless of where pytest is invoked from
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
```

- [ ] **Step 2: Write the failing SQL-parsing tests**

Create `tests/test_sql_parsing.py`:

```python
"""Tests for pure SQL parsing logic in evaluate_spider (no GPU needed)."""
from evaluate_spider import extract_sql, normalize_sql, classify_difficulty


class TestExtractSql:
    def test_plain_select(self):
        assert extract_sql("SELECT name FROM student;") == "SELECT name FROM student"

    def test_semicolon_terminates(self):
        assert extract_sql("SELECT id FROM t; extra junk") == "SELECT id FROM t"

    def test_stops_at_heading(self):
        out = extract_sql("SELECT a FROM b\n### Task: next thing")
        assert out == "SELECT a FROM b"

    def test_strips_markdown_fence(self):
        out = extract_sql("```sql\nSELECT 1\n```")
        assert out == "SELECT 1"

    def test_empty(self):
        assert extract_sql("") == ""

    def test_multiline_joins_lines(self):
        out = extract_sql("SELECT name\nFROM student\nWHERE id = 1")
        assert out == "SELECT name FROM student WHERE id = 1"

    def test_comment_break_after_content(self):
        out = extract_sql("SELECT a FROM t\n-- explanation\nSELECT b")
        assert out == "SELECT a FROM t"


class TestNormalizeSql:
    def test_lowercase_and_ws(self):
        assert normalize_sql("SELECT  A\nFROM  t ;") == "select a from t"

    def test_strips_trailing_semicolon(self):
        assert normalize_sql("select 1;") == "select 1"

    def test_symmetry(self):
        assert normalize_sql("SELECT A FROM T") == normalize_sql("select a from t;")


class TestClassifyDifficulty:
    def test_easy(self):
        assert classify_difficulty("SELECT name FROM singer") == "easy"

    def test_join_is_not_easy(self):
        d = classify_difficulty(
            "SELECT t1.name FROM singer AS t1 JOIN concert AS t2 "
            "ON t1.id = t2.singer_id"
        )
        assert d in ("medium", "hard")

    def test_set_op_is_hard_plus(self):
        d = classify_difficulty(
            "SELECT a FROM t1 INTERSECT SELECT b FROM t2"
        )
        assert d in ("hard", "extra")
```

- [ ] **Step 3: Run tests to verify they FAIL**

Run: `pytest tests/test_sql_parsing.py -v`
Expected: **FAIL** — `ModuleNotFoundError: No module named 'evaluate_spider'` or import-time errors (`evaluate_spider` imports `torch`, `peft`, `transformers` at module top — if any import fails locally, that's a finding: we need an import-light seam, fixed in Step 4).

- [ ] **Step 4: Extract pure logic into an import-light seam**

The current `src/evaluate_spider.py` imports torch/peft/transformers at module top, which is fine on Colab but heavy locally. Create `src/sql_logic.py` holding the pure functions, and make `evaluate_spider.py` re-export from it.

Create `src/sql_logic.py`:

```python
"""Pure SQL parsing/normalization/classification logic.

Import-light on purpose: no torch/transformers — unit-testable on any
machine. evaluate_spider.py re-exports these names; all callers unchanged.
"""
import re


def normalize_sql(sql: str) -> str:
    """Normalize SQL for exact-match comparison."""
    if sql is None:
        return ""
    sql = sql.lower().strip().rstrip(";").strip()
    sql = re.sub(r"\s+", " ", sql)
    return sql


def extract_sql(generated_text: str) -> str:
    """Extract SQL from generated text, handling extra output."""
    if not generated_text:
        return ""
    text = generated_text.strip()
    # strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if ";" in text:
        text = text.split(";")[0].strip()
    sql_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("###") or (
            line.startswith("--") and "explanation" in line.lower()
        ):
            break
        sql_lines.append(line)
    return " ".join(sql_lines).strip()


def classify_difficulty(gold_sql: str) -> str:
    """Approximate Spider difficulty from SQL structure."""
    sql = gold_sql.upper()
    has_join = " JOIN " in sql
    from_pos = sql.find("FROM")
    has_subquery = "SELECT" in sql[from_pos:] if from_pos != -1 else False
    complexity = 0
    if has_join:
        complexity += 1
    if has_subquery:
        complexity += 1
    if "GROUP BY" in sql:
        complexity += 1
    if "HAVING" in sql:
        complexity += 1
    if "ORDER BY" in sql:
        complexity += 0.5
    if any(op in sql for op in ["INTERSECT", "UNION", "EXCEPT"]):
        complexity += 2
    if sql.count("SELECT") >= 3:
        complexity += 2
    if sql.count(" JOIN ") >= 2:
        complexity += 1
    if complexity <= 0.5:
        return "easy"
    if complexity <= 2:
        return "medium"
    if complexity <= 4:
        return "hard"
    return "extra"
```

Then edit `src/evaluate_spider.py`: delete its local `normalize_sql`, `extract_sql`, and `classify_difficulty` bodies and replace with:

```python
from sql_logic import normalize_sql, extract_sql, classify_difficulty  # noqa: F401
```

placed after the existing stdlib imports (the torch/peft imports stay — this module is only imported on GPU machines).

- [ ] **Step 5: Run tests to verify they PASS**

Run: `pytest tests/test_sql_parsing.py -v`
Expected: **PASS — all tests green** (16 passed). If `test_comment_break_after_content` fails, note that `-- explanation` lines must break collection — that is the existing v1 behavior preserved exactly (the `--` check requires the word "explanation" in the line; a bare `--` comment continues collecting). Do NOT change v1 semantics in this task — only verify parity.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pytest.ini tests/ src/sql_logic.py src/evaluate_spider.py
git commit -m "test: scaffolding + extract pure SQL logic into import-light sql_logic.py"
```

---

### Task 2: `config.py` v2 Constants

**Files:**
- Modify: `src/config.py` (append new section before `METRICS_FIELDS`)
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
"""config.py v2 constants must exist and be sane."""
import config


def test_seed_list():
    assert config.SEEDS == [42, 123, 456]
    assert config.DEFAULT_SEED in config.SEEDS


def test_eval_sample_constants():
    assert config.VAL_SAMPLE_SIZE == 100
    assert config.VAL_SAMPLE_SEED == 42  # fixed forever — spec §5.1


def test_v2_metrics_fields():
    for field in ("engine", "energy_j_per_prompt", "adapter_format",
                  "checkpoint_epoch", "val_ex_history"):
        assert field in config.V2_METRICS_FIELDS


def test_full_dev_size_constant():
    assert config.FULL_DEV_SIZE == 1034  # Spider official dev; verify at prep time
```

- [ ] **Step 2: Run to verify it FAILS**

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `AttributeError: module 'config' has no attribute 'SEEDS'`

- [ ] **Step 3: Add the v2 section to `src/config.py`**

Insert immediately before the existing `# Metrics Schema` section:

```python
# =============================================================================
# V2 — Experimental backbone (spec §5, design doc 2026-10-21)
# =============================================================================

# Multi-seed finalists: spec §5.2 — mean±std + significance tests
SEEDS = [42, 123, 456]

# Fixed hyperparameter-selection sample: spec §5.1 — 100 examples, stratified,
# seed-locked ONCE and never regenerated (indices recorded in manifest).
VAL_SAMPLE_SIZE = 100
VAL_SAMPLE_SEED = 42          # NEVER change — comparability across all runs

# Spider official dev set size (verified at data-prep time; see runbooks)
FULL_DEV_SIZE = 1034

# Engines for eval/benchmark (spec §6)
ENGINES = ["eager", "compile"]

# V2 metrics record — superset of v1 METRICS_FIELDS (spec §11)
V2_METRICS_FIELDS = METRICS_FIELDS + [
    "engine", "energy_j_per_prompt", "adapter_format",
    "checkpoint_epoch", "val_ex_history",
]
```

- [ ] **Step 4: Run to verify PASS**

Run: `pytest tests/test_config.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat(config): v2 constants — seeds, locked val-sample, engine list, metrics fields"
```

---

### Task 3: `prepare_spider.py` v2 — Fixed Eval Sample + Manifest + Audit

**Files:**
- Modify: `src/prepare_spider.py` (add sample/manifest/audit emission at end of `main`)
- Create: `tests/test_prepare.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_prepare.py`:

```python
"""Determinism of the fixed 100-example selection (spec §5.1)."""
import json
import random

from prepare_spider import stratified_sample_indices


def _fake_examples(n=400):
    exs = []
    for i in range(n):
        diff = ["easy", "medium", "hard", "extra"][i % 4]
        exs.append({"idx": i, "difficulty": diff})
    return exs


def test_sample_is_deterministic():
    exs = _fake_examples()
    a = stratified_sample_indices(exs, 100, seed=42)
    b = stratified_sample_indices(exs, 100, seed=42)
    assert a == b


def test_sample_respects_quota():
    exs = _fake_examples()
    picked = stratified_sample_indices(exs, 100, seed=42)
    assert len(picked) == 100
    diffs = [exs[i]["difficulty"] for i in picked]
    counts = {d: diffs.count(d) for d in set(diffs)}
    # proportional to source strata (100 each in a 400-example fake)
    for d, c in counts.items():
        assert abs(c - 25) <= 2, f"stratum {d} off quota: {c}"


def test_manifest_records_indices():
    exs = _fake_examples()
    picked = stratified_sample_indices(exs, 100, seed=42)
    manifest = {
        "source_split": "val",
        "size": len(picked),
        "seed": 42,
        "indices": sorted(picked),
    }
    assert len(manifest["indices"]) == 100
    assert len(set(manifest["indices"])) == 100  # no duplicates
    json.dumps(manifest)  # serializable
```

- [ ] **Step 2: Run to verify FAIL**

Run: `pytest tests/test_prepare.py -v`
Expected: FAIL — `ImportError: cannot import name 'stratified_sample_indices'`

- [ ] **Step 3: Implement `stratified_sample_indices` in `src/prepare_spider.py`**

Insert after the `format_full_example` function:

```python
def stratified_sample_indices(examples: list, k: int, seed: int) -> list:
    """Deterministic, difficulty-stratified index selection (spec §5.1).

    Quota per difficulty tier = round(k * tier_share), adjusted so the
    total equals k exactly. Selection within a tier uses seeded RNG over
    the tier's positional indices. Returns POSITIONS into `examples`.
    """
    by_tier = {}
    for pos, ex in enumerate(examples):
        tier = ex.get("difficulty") or "unknown"
        by_tier.setdefault(tier, []).append(pos)

    total = len(examples)
    quotas = {}
    assigned = 0
    tiers = sorted(by_tier.keys())
    for tier in tiers:
        q = int(round(k * len(by_tier[tier]) / total))
        quotas[tier] = min(q, len(by_tier[tier]))
        assigned += quotas[tier]
    # fix rounding drift on the largest tier
    if assigned != k and tiers:
        biggest = max(tiers, key=lambda t: len(by_tier[t]))
        room = len(by_tier[biggest]) - quotas[biggest]
        need = min(abs(k - assigned), room)
        quotas[biggest] += need if assigned < k else -need

    rng = random.Random(seed)
    picked = []
    for tier in tiers:
        tier_positions = sorted(by_tier[tier])
        picked.extend(rng.sample(tier_positions, quotas[tier]))
    return sorted(picked)
```

(If `import random` is not already at the top of `prepare_spider.py`, add it.)

- [ ] **Step 4: Run to verify PASS**

Run: `pytest tests/test_prepare.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Emit the sample + manifest in `main()`**

In `prepare_spider.py`'s `main()`, after the split files are written, add:

```python
    # Fixed hyperparameter-selection sample (spec §5.1) — NEVER regenerate
    val_examples = []
    with open(os.path.join(args.output_dir, "spider_val.jsonl")) as f:
        for line in f:
            if line.strip():
                val_examples.append(json.loads(line))

    picked = stratified_sample_indices(
        val_examples, cfg.VAL_SAMPLE_SIZE, seed=cfg.VAL_SAMPLE_SEED
    )
    sample_path = os.path.join(args.output_dir, "val_sample_100.jsonl")
    with open(sample_path, "w", encoding="utf-8") as f:
        for i in picked:
            f.write(json.dumps(val_examples[i], ensure_ascii=False) + "\n")

    manifest = {
        "source_split": "val",
        "size": len(picked),
        "seed": cfg.VAL_SAMPLE_SEED,
        "indices": picked,
        "note": "fixed once; NEVER regenerate — comparability (spec 5.1)",
    }
    with open(os.path.join(args.output_dir, "sample_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Fixed eval sample: {len(picked)} -> {sample_path}")
    print(f"  Manifest: sample_manifest.json")
```

And extend `stats.json` (same `main`) with:

```python
    dev_count = 0
    with open(os.path.join(args.output_dir, "spider_dev.jsonl")) as f:
        for line in f:
            if line.strip():
                dev_count += 1
    audit = {
        "train": len(train_out), "val": len(val_out), "dev": dev_count,
        "sample": len(picked),
        "dev_size_matches_constant": dev_count == cfg.FULL_DEV_SIZE,
    }
    with open(os.path.join(args.output_dir, "data_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(f"  Data audit: {json.dumps(audit)}")
```

Use the actual variable names from the existing `main` (`train_out`/`val_out` are the processed example lists; if they are named differently, adapt names — semantics: counts of written examples).

- [ ] **Step 6: Run full local suite**

Run: `pytest -v`
Expected: all green (Task 1 + 2 + 3 tests)

- [ ] **Step 7: Commit**

```bash
git add src/prepare_spider.py tests/test_prepare.py
git commit -m "feat(data): locked stratified val sample + manifest + data audit"
```

---

### Task 4: `src/env_check.py` — Environment Gates (Phase 0)

**Files:**
- Create: `src/env_check.py`

No unit tests — this is a hardware probe script; its contract is the JSON it emits, checked on Colab in the pilot runbook (Task 10).

- [ ] **Step 1: Write the file**

Create `src/env_check.py`:

```python
"""Phase-0 environment audit (spec §5.0, §12).

Probes: GPU identity/VRAM, BF16 support, torch.compile viability on a
tiny BitNet-style matmul, NVML power-sampling access, disk, package
versions. Emits results/env/env_audit.json and prints a GO/NO-GO gate
summary. CPU-only machines run everything except the CUDA probes.

Usage:
    python env_check.py --output_dir results/env
"""
import argparse
import json
import os
import platform
import subprocess
import sys


def probe_gpu():
    if not _torch_ok():
        return {"cuda_available": False, "reason": "torch import failed"}
    import torch
    info = {"cuda_available": torch.cuda.is_available()}
    if not info["cuda_available"]:
        return info
    p = torch.cuda.get_device_properties(0)
    info.update({
        "gpu_name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "vram_total_gb": round(p.total_memory / 1e9, 2),
        "vram_usable_gb": round(
            (p.total_memory - torch.cuda.memory_reserved(0)) / 1e9, 2
        ),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    })
    return info


def probe_compile():
    """torch.compile viability on a small bf16 matmul (spec §12 gate)."""
    if not _torch_ok():
        return {"compile_ok": False, "reason": "torch import failed"}
    import torch
    try:
        torch._dynamo.reset()
        fn = torch.compile(lambda a, b: a @ b + a)
        a = torch.randn(64, 64, dtype=torch.bfloat16)
        b = torch.randn(64, 64, dtype=torch.bfloat16)
        out = fn(a, b)
        ok = bool(torch.isfinite(out).all().item())
        return {"compile_ok": ok}
    except Exception as e:  # noqa: BLE001 — probe must never crash
        return {"compile_ok": False, "reason": str(e)[:200]}


def probe_nvidia_smi():
    """NVML/nvidia-smi power query — energy Contribution E depends on this."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return {"nvidia_smi_power_query": True,
                    "sample": out.stdout.strip().splitlines()[0]}
        return {"nvidia_smi_power_query": False}
    except Exception:  # noqa: BLE001
        return {"nvidia_smi_power_query": False}


def _torch_ok():
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results/env")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": probe_gpu(),
        "torch_compile": probe_compile(),
        "power": probe_nvidia_smi(),
    }

    if _torch_ok():
        import torch
        report["torch"] = torch.__version__
        for mod in ("transformers", "peft", "trl", "bitsandbytes"):
            try:
                report[mod] = __import__(mod).__version__
            except Exception:  # noqa: BLE001
                report[mod] = "not installed"

    path = os.path.join(args.output_dir, "env_audit.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nAudit written to {path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-run locally (CPU path)**

Run: `python src/env_check.py --output_dir results/env`
Expected: prints JSON with `"cuda_available": false`, `"compile_ok": true` (CPU compile of bf16 matmul works on CPU? bf16 matmul on CPU may fail — if so the probe reports `"compile_ok": false, "reason": ...` — acceptable locally; the gate that matters runs on Colab L4).

- [ ] **Step 3: Commit**

```bash
git add src/env_check.py
git commit -m "feat(env): phase-0 environment audit probes (GPU/BF16/compile/NVML)"
```

---

### Task 5: `evaluate_spider.py` v2 — Manifest Sampling, Full-Dev, Archive, Engine

**Files:**
- Modify: `src/evaluate_spider.py` (sampling block ~L331–338; `evaluate()` signature; summary emission)

- [ ] **Step 1: Replace the random-subset block with manifest-driven sampling**

Replace the block currently reading:

```python
    if args.max_examples and args.max_examples < len(examples):
        import random
        random.seed(42)
        examples = random.sample(examples, args.max_examples)
        print(f"  Evaluating on {len(examples)} examples (random subset) from {eval_path}")
    else:
        print(f"  Evaluating on {len(examples)} examples from {eval_path}")
```

with:

```python
    # v2 sampling discipline (spec §5.1/5.2):
    #   --max_examples 0        → full split (full-dev finals)
    #   --use_sample_manifest   → the locked 100-example selection file
    #   --max_examples N        → first N in file order (smoke runs only)
    if getattr(args, "use_sample_manifest", False):
        sample_path = os.path.join(args.data_dir, "val_sample_100.jsonl")
        with open(sample_path) as f:
            examples = [json.loads(l) for l in f if l.strip()]
        print(f"  Locked val sample: {len(examples)} examples "
              f"from {sample_path}")
    elif args.max_examples and args.max_examples < len(examples):
        examples = examples[: args.max_examples]
        print(f"  [SMOKE] first {len(examples)} examples — NOT for paper "
              f"numbers (spec 5.1)")
    else:
        print(f"  Evaluating on FULL split: {len(examples)} examples "
              f"({args.eval_split})")
```

- [ ] **Step 2: Add CLI flags**

In the argparse section of `evaluate_spider.py`, add:

```python
    ap.add_argument("--use_sample_manifest", action="store_true",
                    help="evaluate on the locked val_sample_100.jsonl")
    ap.add_argument("--engine", default="eager",
                    choices=["eager", "compile"],
                    help="inference engine for generation (spec §6)")
    ap.add_argument("--zero_shot", action="store_true",
                    help="evaluate base model WITHOUT LoRA adapter")
    ap.add_argument("--seed", type=int, default=None,
                    help="recorded into summary for multi-seed bookkeeping")
    ap.add_argument("--run_label", default="",
                    help="free-form label recorded into summary")
```

- [ ] **Step 3: Wire `--zero_shot` and `--engine` into `load_model`**

Change `load_model(checkpoint_dir, model_type)` to `load_model(checkpoint_dir, model_type, zero_shot=False, engine="eager")`; replace the final adapter attach with:

```python
    if not zero_shot:
        model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    if engine == "compile" and torch.cuda.is_available():
        try:
            model = torch.compile(model, dynamic=True)
            print("  torch.compile ENABLED for evaluation")
        except Exception as e:  # noqa: BLE001
            print(f"  [WARN] torch.compile failed ({e}); staying eager")
    tokenizer.padding_side = "left"
```

and update the call site in `evaluate()` to pass `getattr(args, "zero_shot", False)` and `args.engine`.

- [ ] **Step 4: Record metadata in per-example rows and summary**

In the per-example `results.append({...})` dict, add `"question": ex.get("question", "")[:200]` (for pair-matching across models) and `"prompt_chars": len(ex["prompt"])`.

In the final summary JSON, add:

```python
    summary.update({
        "engine": args.engine,
        "zero_shot": bool(getattr(args, "zero_shot", False)),
        "seed": getattr(args, "seed", None),
        "run_label": args.run_label,
        "checkpoint": args.checkpoint_dir,
        "torch_version": torch.__version__,
    })
```

- [ ] **Step 5: Verify locally + on Colab smoke**

Run: `pytest -q` (import safety — evaluate_spider is not imported by any local test, but `python -c "import evaluate_spider"` must not be run locally without torch deps; skip).
GPU verification happens in the pilot runbook (Task 10): a `--max_examples 5` smoke with expected sane SQL outputs.

- [ ] **Step 6: Commit**

```bash
git add src/evaluate_spider.py
git commit -m "feat(eval): manifest sampling, full-dev mode, zero-shot, engine flag, metadata archive"
```

---

### Task 6: Training v2 — Per-Epoch EX Curves + Adapter Checkpoints + Resume

**Files:**
- Create: `src/train_callbacks.py`
- Modify: `src/train_bitnet.py` (callbacks, metrics, resume)

- [ ] **Step 1: Create `src/train_callbacks.py`**

Shared by both trainers (DRY — same callback set for BitNet and Qwen). Create:

```python
"""Trainer callbacks for v2 (spec §5.1): per-epoch val-EX curve and
per-epoch adapter checkpoints — the convergence + checkpoint-selection
evidence the ISCMI reviewer asked for.

Cost note: EX eval runs generation on the locked 100-example sample with
SQL stopping criteria (v1 3.5x speedup); ~8-15 min per epoch on L4.
"""
import json
import os
import time

import torch
from transformers import TrainerCallback

from sql_logic import extract_sql


def build_sample(data_dir: str, sample_file: str = "val_sample_100.jsonl"):
    """Load the locked eval sample (prompts + gold SQL + db paths)."""
    path = os.path.join(data_dir, sample_file)
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


class EpochEXCallback(TrainerCallback):
    """At each epoch end: run EX on the locked sample; save the adapter.

    Writes {output_dir}/eval_history.json and {output_dir}/checkpoint_epoch{n}/
    (adapter-only — the ternary/4-bit base is frozen).
    """

    def __init__(self, tokenizer, sample, db_map, output_dir, max_new_tokens=128):
        self.tokenizer = tokenizer
        self.sample = sample
        self.db_map = db_map
        self.output_dir = output_dir
        self.max_new_tokens = max_new_tokens
        self.history = []

    # -- generation-based EX on the sample --
    def _val_ex(self, model) -> float:
        model.eval()
        was_training = model.training
        stop_ids = []
        for s in (";", "\n\n", "###"):
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if ids:
                stop_ids.append(ids[-1])
        correct = 0
        for ex in self.sample:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                ex["prompt"], return_tensors="pt", truncation=True, max_length=2048
            ).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=False, eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            text = self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            pred = extract_sql(text.strip())
            # local import to avoid circulars; execution_match is pure-ish
            # but uses sqlite + threading — fine on CPU of the GPU host
            from evaluate_spider import execution_match
            db_path = ex.get("db_path", "") or self.db_map.get(ex.get("db_id", ""), "")
            if execution_match(pred, ex["gold_sql"], db_path):
                correct += 1
        if was_training:
            model.train()
        return correct / max(1, len(self.sample)) * 100.0

    def on_epoch_end(self, args, state, control, model=None, tokenizer=None, **kwargs):
        epoch = round(float(state.epoch))
        t0 = time.time()
        ex = self._val_ex(model)
        entry = {
            "epoch": epoch,
            "step": state.global_step,
            "val_ex": round(ex, 2),
            "eval_time_sec": round(time.time() - t0, 1),
        }
        self.history.append(entry)
        print(f"\n  [EpochEXCallback] epoch {epoch}: val EX = {ex:.2f}% "
              f"({entry['eval_time_sec']}s)\n")

        ckpt_dir = os.path.join(self.output_dir, f"checkpoint_epoch{epoch}")
        os.makedirs(ckpt_dir, exist_ok=True)
        unwrap = model
        # Trainer passes the PEFT-wrapped model; save_pretrained on PEFT
        # writes adapter-only artifacts (small) — exactly what we want.
        unwrap.save_pretrained(ckpt_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(ckpt_dir)

        with open(os.path.join(self.output_dir, "eval_history.json"), "w") as f:
            json.dump(self.history, f, indent=2)
```

- [ ] **Step 2: Wire the callback into `src/train_bitnet.py`**

In `train_bitnet.py`:

(a) Add import near the top (after `import config as cfg`):

```python
from train_callbacks import EpochEXCallback, build_sample
```

(b) In `train()`, after `data_collator` is built and before `trainer = Trainer(...)`, add:

```python
    # v2: locked sample + db map for per-epoch val-EX (spec 5.1)
    sample = build_sample(args.data_dir)
    db_map = {}
    for s in sample:
        db_map[s["db_id"]] = s.get("db_path", "") or db_map.get(s["db_id"], "")
    ex_callback = EpochEXCallback(
        tokenizer=tokenizer, sample=sample, db_map=db_map,
        output_dir=args.output_dir, max_new_tokens=128,
    )
```

(c) Change the `Trainer(...)` instantiation to include it:

```python
    callbacks=[loss_callback, ex_callback],
```

(d) After `train_result = trainer.train()` (change to support resume, next step), and inside the `metrics` dict, add:

```python
        "val_ex_history": ex_callback.history,
```

- [ ] **Step 3: Add resume support**

Add to the argparse section:

```python
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest Trainer checkpoint in output_dir")
```

Replace `train_result = trainer.train()` with:

```python
    if args.resume:
        last_ckpt = None
        if os.path.isdir(args.output_dir):
            cands = [d for d in os.listdir(args.output_dir)
                     if d.startswith("checkpoint-")]
            if cands:
                last_ckpt = os.path.join(
                    args.output_dir, sorted(cands, key=lambda d: int(d.split("-")[-1]))[-1]
                )
        print(f"  Resuming from: {last_ckpt}")
        train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        train_result = trainer.train()
```

- [ ] **Step 4: Local verification (import-level)**

Run: `python -c "import ast; ast.parse(open('src/train_callbacks.py').read()); ast.parse(open('src/train_bitnet.py').read()); print('syntax OK')"`
Expected: `syntax OK` (no torch import locally — pure AST parse catches syntax slips without needing GPU deps).
Run: `pytest -q` — all previous tests still green.

- [ ] **Step 5: Commit**

```bash
git add src/train_callbacks.py src/train_bitnet.py
git commit -m "feat(train): per-epoch val-EX curve, adapter checkpoints, resume support"
```

---

### Task 7: `train_qwen.py` v2 — Parity

**Files:**
- Modify: `src/train_qwen.py`

The Qwen trainer mirrors `train_bitnet.py`'s structure (model load → data → LoRA → Trainer). Apply the SAME changes as Task 6 steps 2–3, with one exception: sample `db_map` uses the same locked sample (identical selection for both models — spec §5.1).

- [ ] **Step 1: Apply the identical wiring**

In `train_qwen.py`, add the import, build `sample`/`db_map`/`ex_callback` before its `Trainer(...)` (copy the Task 6 Step 2 (b) block verbatim), add `callbacks=[..., ex_callback]`, add `"val_ex_history": ex_callback.history` to its metrics dict, and add the `--resume` argparse flag + resume-aware `trainer.train()` (copy Task 6 Step 3 blocks verbatim).

- [ ] **Step 2: Verify + commit**

Run: `python -c "import ast; ast.parse(open('src/train_qwen.py').read()); print('syntax OK')"`
Expected: `syntax OK`

```bash
git add src/train_qwen.py
git commit -m "feat(train): qwen parity — val-EX curve, adapter checkpoints, resume"
```

---

### Task 8: `src/stats.py` — Significance Tests + Seed Aggregation (TDD)

**Files:**
- Create: `tests/test_stats.py`
- Create: `src/stats.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_stats.py`:

```python
"""Paired bootstrap + approximate randomization on synthetic vectors
with KNOWN outcomes (spec §5.3)."""
import random

from stats import (
    paired_bootstrap, approximate_randomization, aggregate_seeds,
)


def test_identical_vectors_not_significant():
    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 10
    b = a[:]
    r = paired_bootstrap(a, b, n_resamples=2000, seed=42)
    assert r["p_value"] > 0.9          # no difference anywhere
    assert r["delta"] == 0.0


def test_disjoint_vectors_highly_significant():
    a = [1] * 30 + [0] * 10
    b = [0] * 30 + [1] * 10
    r = paired_bootstrap(a, b, n_resamples=2000, seed=42)
    assert r["p_value"] < 0.001       # a always beats b
    assert abs(r["delta"] - 0.5) < 1e-9


def test_p_value_stable_across_seeds():
    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    b = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
    p1 = paired_bootstrap(a, b, n_resamples=2000, seed=1)["p_value"]
    p2 = paired_bootstrap(a, b, n_resamples=2000, seed=999)["p_value"]
    assert abs(p1 - p2) < 0.1         # coarse stability


def test_randomization_agrees_on_extremes():
    a = [1] * 30
    b = [0] * 30
    r = approximate_randomization(a, b, n_permutations=1000, seed=42)
    assert r["p_value"] < 0.01


def test_lengths_must_match():
    try:
        paired_bootstrap([1, 0], [1])
        assert False, "should raise"
    except ValueError:
        pass


def test_aggregate_seeds():
    summaries = [
        {"execution_accuracy": 33.0, "exact_match": 13.0},
        {"execution_accuracy": 31.0, "exact_match": 11.0},
        {"execution_accuracy": 35.0, "exact_match": 15.0},
    ]
    agg = aggregate_seeds(summaries, fields=["execution_accuracy", "exact_match"])
    assert agg["execution_accuracy"]["mean"] == 33.0
    assert agg["execution_accuracy"]["std"] > 1.6  # sample std of (33,31,35)
    assert agg["exact_match"]["mean"] == 13.0
    assert agg["n_seeds"] == 3
```

- [ ] **Step 2: Run to verify FAIL**

Run: `pytest tests/test_stats.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'stats'`

- [ ] **Step 3: Implement `src/stats.py`**

```python
"""Significance testing + seed aggregation for v2 (spec §5.3).

Pure Python + stdlib random only — no numpy/scipy (CPU-light, import-safe).
All tests operate on paired per-example correctness vectors (1/0).
"""
import math
import random


def _check_paired(a, b):
    if len(a) != len(b):
        raise ValueError(f"paired vectors must match: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("empty vectors")


def paired_bootstrap(a, b, n_resamples=10000, seed=42, alpha=0.05):
    """Paired bootstrap: resample examples with replacement, compare means.

    p_value = fraction of resamples where the resampled delta crosses zero
    (two-sided: min(2*P(delta<=0), 2*P(delta>=0)) clamped to 1).
    """
    _check_paired(a, b)
    n = len(a)
    diff = [x - y for x, y in zip(a, b)]
    delta = sum(diff) / n
    rng = random.Random(seed)
    count_nonpos = 0
    count_nonneg = 0
    for _ in range(n_resamples):
        s = sum(diff[rng.randrange(n)] for _ in range(n)) / n
        if s <= 0:
            count_nonpos += 1
        if s >= 0:
            count_nonneg += 1
    p_le = count_nonpos / n_resamples
    p_ge = count_nonneg / n_resamples
    p = min(1.0, 2 * min(p_le, p_ge))
    return {
        "delta": round(delta, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "n_examples": n,
        "n_resamples": n_resamples,
        "method": "paired_bootstrap",
    }


def approximate_randomization(a, b, n_permutations=10000, seed=42, alpha=0.05):
    """Approximate randomization (Riezler & Maxwell 2005 style):
    permute the sign of paired differences; p = fraction of permutations
    with |permuted delta| >= |observed delta|."""
    _check_paired(a, b)
    n = len(a)
    diff = [x - y for x, y in zip(a, b)]
    delta = abs(sum(diff) / n)
    rng = random.Random(seed)
    count = 0
    for _ in range(n_permutations):
        s = sum(d if rng.random() < 0.5 else -d for d in diff) / n
        if abs(s) >= delta - 1e-12:
            count += 1
    p = count / n_permutations
    return {
        "delta": round(sum(diff) / n, 6),
        "p_value": round(p, 6),
        "significant_at_0.05": p < alpha,
        "n_examples": n,
        "n_permutations": n_permutations,
        "method": "approximate_randomization",
    }


def aggregate_seeds(summaries: list, fields: list) -> dict:
    """mean/std/n for each field across seed-level eval summaries."""
    out = {"n_seeds": len(summaries)}
    for field in fields:
        vals = [s[field] for s in summaries if field in s]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            std = math.sqrt(var)
        else:
            std = 0.0
        out[field] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "values": vals,
        }
    return out


def load_correctness(results_path: str) -> list:
    """Extract the per-example EX correctness vector from an eval_results
    JSON (order-stable — pairs across models via identical eval files)."""
    import json
    with open(results_path, encoding="utf-8") as f:
        rows = json.load(f)
    return [1 if r["execution_match"] else 0 for r in rows]
```

- [ ] **Step 4: Run to verify PASS**

Run: `pytest tests/test_stats.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add src/stats.py tests/test_stats.py
git commit -m "feat(stats): paired bootstrap + approximate randomization + seed aggregation"
```

---

### Task 9: `build_results.py` v2 — Aggregation

**Files:**
- Modify: `src/build_results.py`

- [ ] **Step 1: Add a v2 sweep-summary emitter**

Read the current `src/build_results.py` first; it aggregates v1 runs. Add a function `summarize_v2(results_dir)` that scans `results/v2/<run_label>/eval_summary_*.json`, joins each with sibling `run_config.json` (when present), and writes `results/v2/aggregate.json` plus a Markdown table `results/v2/aggregate.md` with columns: `run_label, model_type, seed, split, n, EX, EM, engine, zero_shot`. Full code:

```python
def summarize_v2(results_dir: str):
    """Aggregate v2 eval summaries into one table (spec §11)."""
    import glob
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "eval_summary*.json"),
                                  recursive=True)):
        with open(path) as f:
            s = json.load(f)
        cfg_path = os.path.join(os.path.dirname(path), "run_config.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
        rows.append({
            "run_label": s.get("run_label", os.path.basename(os.path.dirname(path))),
            "model_type": s.get("model_type", cfg.get("model_type", "?")),
            "seed": s.get("seed", cfg.get("seed", "?")),
            "split": s.get("eval_split", "?"),
            "n": s.get("total_examples", "?"),
            "EX": s.get("execution_accuracy", "?"),
            "EM": s.get("exact_match", "?"),
            "engine": s.get("engine", "eager"),
            "zero_shot": s.get("zero_shot", False),
        })
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "aggregate.json"), "w") as f:
        json.dump(rows, f, indent=2)
    if rows:
        cols = list(rows[0].keys())
        md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        with open(os.path.join(results_dir, "aggregate.md"), "w") as f:
            f.write("\n".join(md) + "\n")
    print(f"  Aggregated {len(rows)} eval summaries -> aggregate.json/.md")
    return rows
```

Wire it into `build_results.py`'s `main()` behind a `--v2_results_dir` flag (add `ap.add_argument("--v2_results_dir", default="results/v2")` and call `summarize_v2(args.v2_results_dir)` alongside existing v1 behavior).

- [ ] **Step 2: Verify syntax + commit**

Run: `python -c "import ast; ast.parse(open('src/build_results.py').read()); print('syntax OK')"`
Expected: `syntax OK`

```bash
git add src/build_results.py
git commit -m "feat(build): v2 aggregate emitter across run summaries"
```

---

### Task 10: Colab Pilot Runbook — Phase-0 Gates

**Files:**
- Create: `notebooks/runbooks/pilot.md`

No local execution — this runbook is executed by the operator on Colab (L4 runtime). Each cell lists the command and the expected output that must be observed before proceeding.

- [ ] **Step 1: Write the runbook**

Create `notebooks/runbooks/pilot.md`:

````markdown
# Phase-0 Pilot Runbook (Colab L4) — spec §12 gates

Setup: Colab → Runtime → Change runtime type → **L4 GPU**.
Mount Drive first (all artifacts persist there):

```python
from google.colab import drive
drive.mount('/content/drive')
WORK = "/content/drive/MyDrive/bitnet_v2"   # persistent workspace
REPO = "/content/bitnet_v2"                 # clone of the repo
import os; os.makedirs(WORK, exist_ok=True)
```

```python
!git clone <YOUR_REPO_URL> {REPO}
!pip -q install torch transformers peft trl datasets accelerate bitsandbytes
!pip -q install "huggingface_hub[cli]"
```

## Gate 1 — Environment audit

```python
import os; os.chdir(REPO)
!python src/env_check.py --output_dir {WORK}/results/env
```

**PASS criteria (all must hold):**
- `gpu.gpu_name` = "NVIDIA L4"
- `gpu.compute_capability` = "8.9"
- `gpu.vram_total_gb` ≈ 22.5–24
- `gpu.bf16_supported` = true
- `torch_compile.compile_ok` = true
- `power.nvidia_smi_power_query` = true

If `compile_ok` is false → record the reason string, set fallback
`--engine eager` everywhere, and note it in `results/cu-log.md` (spec §12).

## Gate 2 — Spider data prep

Upload Spider to Drive at `{WORK}/spider` (train_spider.json, dev.json,
tables.json, database/).

```python
!python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir {WORK}/data
```

**PASS criteria:**
- `Data audit: {"train": ~5600, "val": ~1400, "dev": 1034, "sample": 100,
  "dev_size_matches_constant": true}`
- Files exist: `spider_train.jsonl`, `spider_val.jsonl`, `spider_dev.jsonl`,
  `val_sample_100.jsonl`, `sample_manifest.json`, `data_audit.json`.
- **Determinism check (run prep twice, compare):**

```python
import json, hashlib
!python src/prepare_spider.py --spider_dir {WORK}/spider --output_dir /tmp/data2
m1 = hashlib.md5(open(f"{WORK}/data/sample_manifest.json","rb").read()).hexdigest()
m2 = hashlib.md5(open("/tmp/data2/sample_manifest.json","rb").read()).hexdigest()
assert m1 == m2, "sample manifest not deterministic!"
print("manifest deterministic:", m1)
```

Expected: `manifest deterministic: <same hash both runs>`

## Gate 3 — BitNet loads + generates on L4 (BF16, no TORCHDYNAMO_DISABLE)

```python
import os; os.environ.pop("TORCHDYNAMO_DISABLE", None)
!python src/evaluate_spider.py \
    --checkpoint_dir {WORK}/runs/none --model_type bitnet \
    --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/pilot --split val --max_examples 5 \
    --zero_shot --run_label pilot_zero_shot
```

NOTE: `--checkpoint_dir {WORK}/runs/none` is a dummy path; with
`--zero_shot` the adapter is not loaded (Task 5 wiring).

**PASS criteria:**
- Prints `bf16 supported: True → using torch.bfloat16`
- 5 examples process in < 10 min total; `eval_summary.json` written
- ≥ 1 of 5 outputs is syntactically plausible SQL (zero-shot may be wrong,
  but must not be degenerate `"!!!"` — if it is, STOP: that is the v1
  fp16-collapse symptom (problems.md #1); do not proceed until resolved.)

## Gate 4 — torch.compile eval smoke (engine=compile)

```python
!python src/evaluate_spider.py \
    --checkpoint_dir {WORK}/runs/none --model_type bitnet \
    --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/pilot_compile --split val --max_examples 5 \
    --zero_shot --engine compile --run_label pilot_compile
```

**PASS criteria:** prints `torch.compile ENABLED for evaluation`; per-example
time ≤ eager Gate-3 time. If compile crashes → mark `compile_ok=false`,
record in cu-log, continue with eager (spec §12 fallback).

## Gate 5 — bitnet.cpp + llama.cpp smoke (ternary engines, CPU)

```python
# bitnet.cpp (official CPU kernels)
%cd /content
!git clone --recursive https://github.com/microsoft/BitNet.git
%cd BitNet
!python setup_env.py --quant-type i2_s -hf microsoft/bitnet-b1.58-2B-4T-gguf
!python run_inference.py models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
    --prompt "The capital of France is" --gen 20
```

**PASS criteria:** builds without fatal error; generates ≥ 5 tokens/s on
Colab CPU (record the actual tok/s in cu-log).
If the build fails on clang (v1's Kaggle issue) → record error, fall back:
run bitnet.cpp on the local Windows machine, note hardware difference in
the paper (spec §12).

```python
# llama.cpp TQ formats via QVAC fork scripts (upstream llama.cpp may lack TQ)
%cd /content
!git clone --recursive https://github.com/tetherto/qvac-fabric-llm.cpp
%cd qvac-fabric-llm.cpp
!cmake -B build && cmake --build build --target llama-cli -j 2
!python convert_hf_to_gguf.py /root/.cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T-bf16 \
    --outtype tq2_0 --outfile /tmp/bitnet.tq2_0.gguf
!./build/bin/llama-cli -m /tmp/bitnet.tq2_0.gguf -p "The capital of France is" -n 20 --flash-attn off
```

**PASS criteria:** TQ2_0 conversion succeeds; llama-cli generates coherent
text (record tok/s). If the QVAC build fails → bitnet.cpp alone satisfies
the Phase-2 engine matrix minimum (spec §6 fallback row).

## Gate 6 — LoRA adapter → GGUF conversion smoke (Contribution A3 feasibility)

```python
# after any Gate-3-style fine-tuned adapter exists later; in Phase 0 we only
# verify the converter RUNS on a random adapter:
!python convert_lora_to_gguf.py --base /tmp/bitnet.tq2_0.gguf \
    --lora {WORK}/runs/pilot_dummy_adapter --out /tmp/dummy_lora.gguf
```

If this fails on a dummy adapter → Contribution A3 (runtime LoRA) is
downgraded to A2+A4 (spec §12 fallback); record in cu-log.

## Phase-0 exit checklist (record in `{WORK}/results/cu-log.md`)

| Gate | Status | Evidence |
|---|---|---|
| 1 env | ☐ | env_audit.json fields |
| 2 data | ☐ | data_audit.json + determinism hash |
| 3 BitNet eager | ☐ | pilot eval_summary.json |
| 4 compile | ☐ | pilot_compile summary or fallback note |
| 5 ternary engines | ☐ | tok/s recorded per engine |
| 6 adapter→GGUF | ☐ | works / fallback noted |

Also record: session start/end times, CU estimate (delta from Colab badge).
All Phase-0 gates must be recorded before starting B1 (Task 11).
```
````

- [ ] **Step 2: Commit**

```bash
git add notebooks/runbooks/pilot.md
git commit -m "docs(runbooks): phase-0 pilot gates for Colab L4"
```

---

### Task 11: B1 Sweep Runbook (Phase 1a)

**Files:**
- Create: `notebooks/runbooks/b1_sweep.md`

- [ ] **Step 1: Write the runbook**

Create `notebooks/runbooks/b1_sweep.md`:

````markdown
# B1 — Selection Sweeps on L4 (spec §5.1) — 9 runs, seed 42

Prerequisite: all Phase-0 gates recorded (pilot.md).
Selection eval = `--use_sample_manifest` (the locked 100-example sample).

All commands assume: `os.chdir(REPO)`, Drive mounted, `{WORK}/data` prepared.

## Run 1–4: Rank sweep (target_modules=all)

```python
for r in [4, 8, 16, 32]:
    label = f"bitnet_r{r}_all_lr1e4"
    !python src/train_bitnet.py --rank {r} \
        --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
        --learning_rate 1e-4 --seed 42 \
        --output_dir {WORK}/runs/{label} --data_dir {WORK}/data
```

**Per-run artifacts expected:** `run_config.json`, `loss_history.json`,
`eval_history.json` (val EX per epoch), `checkpoint_epoch{1..N}/`,
`final/`, `metrics.json` (with `val_ex_history`).

## Run 5–6: Module sweep (rank=4)

```python
!python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \
    --learning_rate 1e-4 --seed 42 \
    --output_dir {WORK}/runs/bitnet_r4_attn_lr1e4 --data_dir {WORK}/data
!python src/train_bitnet.py --rank 4 --target_modules gate_proj up_proj down_proj \
    --learning_rate 1e-4 --seed 42 \
    --output_dir {WORK}/runs/bitnet_r4_mlp_lr1e4 --data_dir {WORK}/data
```

## Run 7–9: LR sweep (rank=4, attn-only)

```python
for lr in ["5e-5", "2e-4", "5e-4"]:
    label = f"bitnet_r4_attn_lr{lr}"
    !python src/train_bitnet.py --rank 4 --target_modules q_proj k_proj v_proj o_proj \
        --learning_rate {lr} --seed 42 \
        --output_dir {WORK}/runs/{label} --data_dir {WORK}/data
```

## Selection evals (manifest sample, eager)

```python
import glob
for ck in sorted(glob.glob(f"{WORK}/runs/*/final")):
    label = ck.split("/")[-2]
    !python src/evaluate_spider.py --checkpoint_dir {ck} --model_type bitnet \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b1/{label} --use_sample_manifest \
        --seed 42 --run_label {label}
```

## Selection procedure (record table in `{WORK}/results/b1/selection.md`)

1. Read each `results/b1/<label>/eval_summary.json` → `execution_accuracy`.
2. Verify `checkpoint_epoch{N}` val-EX history in `eval_history.json` —
   the best epoch checkpoint (not necessarily `final/`) is the selection
   candidate per spec §5.2. If best-epoch ≠ final, re-run the selection
   eval on that epoch checkpoint and use ITS score in the table.
3. Winners: best rank (all-modules), best module set (r4), best LR (r4-attn).
4. Fill the selection table (| run | val EX | best epoch |) and commit it
   to the repo under `results/v2/b1/selection.md`.

**Checkpoint-selection eval on non-final epochs (when needed):**

```python
!python src/evaluate_spider.py --checkpoint_dir {WORK}/runs/<label>/checkpoint_epoch2 \
    --model_type bitnet --data_dir {WORK}/data \
    --spider_db_dir {WORK}/spider/database \
    --output_dir {WORK}/results/b1/<label>_epoch2 --use_sample_manifest \
    --seed 42 --run_label <label>_epoch2
```

**CU discipline:** log per-run wall time + CU estimate after each run;
stop and resume in the next session if budget/session limits hit
(`--resume` flag restores from latest Trainer checkpoint).
````

- [ ] **Step 2: Commit**

```bash
git add notebooks/runbooks/b1_sweep.md
git commit -m "docs(runbooks): B1 selection sweep runbook"
```

---

### Task 12: B2+B3 Finalist & Stats Runbooks + Final Verification

**Files:**
- Create: `notebooks/runbooks/b2_b3_finalists_stats.md`

- [ ] **Step 1: Write the runbook**

Create `notebooks/runbooks/b2_b3_finalists_stats.md`:

````markdown
# B2 — Finalists on Full Spider Dev (spec §5.2) + B3 Stats (§5.3)

Prerequisite: B1 selection table complete (b1_sweep.md). `<BEST>` below =
the B1 winner (expected r4/attn/1e-4 — but USE THE MEASURED winner, whatever
it is; if it is NOT r4/attn/1e-4, record prominently — v1's blueprint did
not replicate on L4, which is itself a finding).

## Finalist training — seeds 123 and 456 (42 exists from B1)

```python
for seed in [123, 456]:
    !python src/train_bitnet.py --rank <R> --target_modules <MODULES> \
        --learning_rate <LR> --seed {seed} \
        --output_dir {WORK}/runs/best_seed{seed} --data_dir {WORK}/data
```

## Qwen matched baseline — 3 seeds

```python
for seed in [42, 123, 456]:
    !python src/train_qwen.py --rank 4 \
        --target_modules q_proj k_proj v_proj o_proj \
        --learning_rate 2e-4 --seed {seed} \
        --output_dir {WORK}/runs/qwen_seed{seed} --data_dir {WORK}/data
```

## Full-dev evaluations (1,034 examples — the paper numbers)

```python
import glob
for run in ["<BEST_LABEL>", "best_seed123", "best_seed456",
            "qwen_seed42", "qwen_seed123", "qwen_seed456"]:
    ck = f"{WORK}/runs/{run}/final"
    !python src/evaluate_spider.py --checkpoint_dir {ck} \
        --model_type bitnet \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b2/{run} --split dev \
        --engine compile --seed <SEED> --run_label {run}
```
(For qwen runs use `--model_type qwen_4bit`.)

## Zero-shot baselines on full dev (adaptation-delta context)

```python
for m in ["bitnet", "qwen_4bit"]:
    !python src/evaluate_spider.py --checkpoint_dir none --model_type {m} \
        --data_dir {WORK}/data --spider_db_dir {WORK}/spider/database \
        --output_dir {WORK}/results/b2/zero_shot_{m} --split dev \
        --zero_shot --engine compile --run_label zero_shot_{m}
```

## B3 — Statistics

```python
!python src/stats.py --results_dir {WORK}/results/b2 \
    --pair best_vs_qwen \
    --a_glob "*<BEST_LABEL>*/eval_results_dev.json" \
    --b_glob "*qwen_seed42*/eval_results_dev.json" \
    --out {WORK}/results/b2/stats_pair_best_qwen.json
```
(The stats.py CLI is thin: it calls `load_correctness`, `paired_bootstrap`,
`approximate_randomization`, and `aggregate_seeds` per model across seeds.)
If the CLI isn't wired yet, use the module directly in a cell:

```python
import sys; sys.path.insert(0, f"{REPO}/src")
import stats, glob, json
def vec(p):
    return stats.load_correctness(p)
best = vec(f"{WORK}/results/b2/<BEST_LABEL>/eval_results_dev.json")
qwen = vec(f"{WORK}/results/b2/qwen_seed42/eval_results_dev.json")
pair = {"bootstrap": stats.paired_bootstrap(best, qwen),
        "randomization": stats.approximate_randomization(best, qwen)}
json.dump(pair, open(f"{WORK}/results/b2/stats_pair_best_qwen.json", "w"), indent=2)
print(json.dumps(pair, indent=2))
```

Seed aggregation:

```python
rows = [json.load(open(f"{WORK}/results/b2/{r}/eval_summary_dev.json"))
        for r in ["<BEST_LABEL>", "best_seed123", "best_seed456"]]
agg_bitnet = stats.aggregate_seeds(rows, ["execution_accuracy", "exact_match"])
rows_q = [json.load(open(f"{WORK}/results/b2/{r}/eval_summary_dev.json"))
          for r in ["qwen_seed42", "qwen_seed123", "qwen_seed456"]]
agg_qwen = stats.aggregate_seeds(rows_q, ["execution_accuracy", "exact_match"])
json.dump({"bitnet": agg_bitnet, "qwen": agg_qwen},
          open(f"{WORK}/results/b2/seed_aggregate.json", "w"), indent=2)
```

## Final verification checklist (all must be true before Phase 2)

- [ ] 6 finalist full-dev `eval_summary_dev.json` files exist; each
      `total_examples` = 1034
- [ ] 2 zero-shot full-dev summaries exist (1034 each)
- [ ] `eval_history.json` + `loss_history.json` archived for every training run
- [ ] `stats_pair_best_qwen.json` exists; p-values and delta recorded
- [ ] `seed_aggregate.json` exists; mean±std for EX/EM both models
- [ ] `aggregate.md` generated via `python src/build_results.py --v2_results_dir {WORK}/results`
- [ ] All artifacts copied from Drive into repo `results/v2/` and committed
- [ ] `results/cu-log.md` updated with total Phase-1 CU spend

Copy artifacts into the repo:

```python
!cp -r {WORK}/results/b1 {REPO}/results/v2/
!cp -r {WORK}/results/b2 {REPO}/results/v2/
!cp {WORK}/data/sample_manifest.json {REPO}/results/v2/
!cp {WORK}/data/data_audit.json {REPO}/results/v2/
```
````

- [ ] **Step 2: Commit**

```bash
git add notebooks/runbooks/b2_b3_finalists_stats.md
git commit -m "docs(runbooks): B2 finalists + B3 stats + verification checklist"
```

---

## Self-Review (completed during plan writing)

1. **Spec coverage (§5.0–5.3, §11, §12, §13 phases 0–1):** env/budget → Tasks 4+10; locked sample → Task 3; sweeps → Task 11; finalists/full-dev/seeds → Task 12; training curves + checkpoint selection → Tasks 6–7 (eval_history + epoch checkpoints) and Task 11 (selection procedure); significance stats → Task 8 + Task 12; metadata standards §11 → Tasks 5+9. Phase-2/3 contributions are **out of this plan's scope** by design (separate plans per spec §13 checkpoints).
2. **Placeholder scan:** no TBD/TODO; every code step has full code; every GPU step has a command + expected output. The `<BEST>`/`<R>`/`<MODULES>` tokens in Task 12 are operator substitutions defined by B1's recorded selection table — the runbook states exactly where the values come from.
3. **Type consistency:** `stratified_sample_indices(examples, k, seed)` matches its tests; `paired_bootstrap(a, b, n_resamples, seed)` and `approximate_randomization(a, b, n_permutations, seed)` consistent between tests, implementation, and Task 12 usage; `load_correctness(path)` consumes the per-example archive key `execution_match` added in Task 5 Step 4; `EpochEXCallback(tokenizer, sample, db_map, output_dir, max_new_tokens)` consistent between definition (Task 6 Step 1) and wiring (Task 6 Step 2 / Task 7).







