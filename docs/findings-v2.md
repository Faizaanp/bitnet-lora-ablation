# Findings Log — BitNet v2 (running log)

> **Purpose:** single source of truth for decisions, results, and engineering
> issues so nothing has to be re-derived later. Append-only style — newest
> at the bottom of each section. Started: 2026-11-06.
> **Design spec:** `docs/specs/2026-10-21-bitnet-lora-v2-deployment-study-design.md`
> **Plan:** `docs/plans/2026-10-21-bitnet-v2-phase0-1-backbone.md`

---

## 1. Environment (settled)

| Item | Value | Notes |
|---|---|---|
| Training hardware | **Colab L4** (1× GPU, 24 GB VRAM, CC 8.9, BF16 native) | `torch.compile` works — v1's T4 blocker gone |
| System RAM | 53 GB | constrains CPU ternary engines (§4) |
| CU budget | 250–300 CU ≈ **160–195 GPU-hours** @1.54 CU/hr | per Colab session on Pro/Pro+ |
| Workspace | `/content/drive/MyDrive/bitnet_v2` (persistent) | repo extracted to `/content/bitnet_v2` (ephemeral) |
| Upload flow | **zip upload** (`conferencepaper.zip`), not git clone | always `rm -rf /content/bitnet_v2` before unzip — stale files otherwise |
| Software | torch 2.11.0+cu130, transformers 5.21.0, peft 0.21.2, trl 1.17.1, bitsandbytes 0.50.2 | Python 3.13 |
| Session safety | `--resume` flag on both trainers; Drive checkpointing | Colab disconnects are survivable |

---

## 2. Phase-0 Pilot Results (2026-11-06, Colab L4)

| Gate | Status | Evidence |
|---|---|---|
| 1 env audit | ✅ PASS | L4 CC8.9, BF16 ✓, compile_ok ✓, NVML power query ✓ (22 W idle), VRAM 23.66 GB |
| 2 Spider prep | ✅ PASS | train 7000 → **5600 train / 1400 val** (seed 42); **dev 1034**; sample 100; `dev_size_matches_constant: true` |
| 2b manifest determinism | ✅ PASS | hash `c5ff1fb3801e74573a457d2d0169656f` identical across two prep runs |
| 3 BitNet eager smoke | ✅ PASS | zero-shot EX=20.0% (1/5) on first-5 val examples, non-degenerate |
| 4 compile eval | ✅ PASS | `torch.compile ENABLED`; 0.8 vs 0.9 min vs eager (marginal at n=5) |
| 5a bitnet.cpp | ⚠️ FALLBACK | build stalled >15 min on Colab CPU; per spec §12 → **retry on local machine**, no impact on B1 |
| 5b llama.cpp TQ2_0 | ✅ **PASS (2026-11-06)** | conversion **succeeded** (1.20 GB GGUF → persisted at `{WORK}/models/bitnet.tq2_0.gguf`); CPU inference **passed with `-c 1024 --flash-attn on -t 2`** → **prefill 27.4 tok/s, generation 12.4 tok/s** on Colab CPU (~5 GB RAM) |
| 6 adapter→GGUF | ⛔ EXPECTED FAIL | no trained adapter exists yet; A3 downgraded to **A2+A4** per spec §12 — revisit after B1 produces adapters |

### Dataset token stats (from prep, BitNet tokenizer)

| Split | mean | P90 | P95 | **P99** | max | >2048 |
|---|---|---|---|---|---|---|
| train | 482.8 | 1054 | 1292 | **2158** | 2281 | 71 (1.27%) |
| val | 480.4 | 1018 | 1257 | 1502 | 2285 | 11 (0.79%) |
| dev | 373.4 | 697 | 829 | **890** | 918 | 0 |

**Key implication:** 1024 context is *dev-eval-lossless* (P99 dev = 890) → used as
the CPU-engine benchmark context (§4). Train P99 = 2158 → constraint is
dev-eval-lossless, NOT data-lossless.

---

## 3. Key Decisions (with rationale)

1. **Full retraining on L4** (not reusing T4-era checkpoints) — consistent
   hardware, unified logging (per-epoch EX curves, adapter checkpoints),
   no mixing of eras. Approved by project owner.
2. **Journal-grade rigor, venue deferred** — one backbone serving both journal
   extension (§14 spec) and possible workshop distillation; venue chosen after
   Phase-2 data lands.
3. **New-paper justification** = A (adapter-kernel gap, headline) + B
   (multi-task transfer) + C (engine matrix) + E (energy), plus all 5 ISCMI
   fixes. D (Falcon-E) and F (BIRD) are month-2 stretch goals.
4. **1024-token context for CPU ternary engines** (see §4) — measured
   constraint, not an aesthetic choice.
5. **Packaged delivery via zip upload** — Colab workflow uses
   `notebooks/run_all.py` (one-cell pipeline) + `extract_spider.py`;
   HF downloads via `snapshot_download` (CLI token flag was broken).

---

## 4. Engineering Issues → Fixes (do not re-debug these)

| # | Symptom | Root cause | Fix / workaround |
|---|---|---|---|
| E1 | `unrecognized arguments: --split val` | pilot passed `--split`, argparse wants **`--eval_split`** | fixed in `run_pilot.py` |
| E2 | `--zero_shot` unrecognized (twice) | Colab kept a **stale repo extraction**; `unzip -q` does not overwrite | `rm -rf /content/bitnet_v2` before every unzip |
| E3 | `huggingface-cli download` rc=1 with token | CLI token-flag incompatibility | use `snapshot_download(..., token=...)` Python API |
| E4 | llama-cli OOM at 53 GB RAM | default 2048 ctx + flash-attn **off** → 45+ GB | **`-c 1024 --flash-attn on -t 2`** → ~4–5 GB; now spec'd for Phase-2 benchmarks |
| E5 | bitnet.cpp `setup_env.py` "Compiling..." hang | full llama.cpp submodule compile on Colab CPU stalls (memory pressure) | spec §12 fallback: run locally on Windows; non-blocking |
| E6 | `convert_lora_to_gguf.py --out` ambiguous option | correct flag is **`--outfile`** (or `--outtype`) | noted for Phase-2 adapter-GGUF work |
| E7 | env_check "hang" locally (120s timeout) | CPU `torch.compile` first compile is slow (~min) — **not a hang** | completes fine; on Colab Gate 1 it passed in seconds |
| E8 | TQ conversion path error `models--microsoft--...bf16 is not a directory` | HF cache path empty (never downloaded there) | download explicitly to `/content/bitnet_bf16` via `snapshot_download` first |
| E10 | `sh: 0: getcwd() failed` after repo re-extract | `shutil.rmtree(REPO)` deleted the kernel's own cwd when a prior cell had `os.chdir(REPO)` | **always `os.chdir('/content')` BEFORE `rmtree`** — fixed in `notebooks/run_all.py` v2 (master cell); otherwise harmless-but-fragile |
| E11 | `ImportError: torchao 0.10.0 ... only versions above 0.16 supported` (crashed `get_peft_model` on B1 run 1, again after restart) | Colab ships torchao 0.10 preinstalled; peft 0.21.2's LoRA dispatcher probes torchao and **raises** (not graceful) on old version. Shell-level `pip uninstall` is fragile — **a one-char typo (`torcha`) in the preflight cell left it installed** | **in-code guard: `src/peft_torchao_guard.py`** — patches peft's probe to False at import of train_bitnet/train_qwen/evaluate_spider, so training is correct regardless of the shipped env (4 unit tests). requirements.txt still documents no-torchao-pin; preflight uninstall remains as belt-and-braces |
| E12 | `[WARN] Completion-only loss unavailable — training on full sequence` (silent semantics corruption) | trl 1.17.1 moved/renamed `DataCollatorForCompletionOnlyLM`; both import paths failed → v1's full-sequence fallback would have trained on prompt tokens too | new **`src/completion_collator.py`** — trl-independent completion-only collator, pure masking function unit-tested (7 tests); wired into both trainers. **Verified live on Colab: `Using local CompletionOnlyCollator`** |
| E13 | tokenizer warning "incorrect regex pattern... set `fix_mistral_regex=True`" | BitNet tokenizer.json ships an old Mistral pre-tokenizer regex; transformers ≥4.57 warns and tokenizes INCORRECTLY without the flag | `fix_mistral_regex=True` added at all 5 BitNet tokenizer load sites. **Verified live on Colab: warning gone.** The stats.json from the pilot was computed pre-fix — re-run `prepare_spider` once after the next session start (splits unchanged; only token stats refresh) |
| E14 | `SafetensorError: header too large` on model load from Drive + `%env` value polluted with an inline comment | two compounding mistakes on our side: (a) **HF_HOME on Google Drive corrupts multi-GB safetensors** — Drive's FUSE semantics break huggingface_hub's atomic-write assumptions (worked once, corrupted on re-read); (b) IPython `%env HF_HOME=...  # comment` **includes the comment IN the value**, so the cache path itself was garbage | **abandon Drive HF cache entirely** — model lives in default `/root/.cache` (ephemeral, re-downloads per session in ~20 s at ~1 GB/s; the "persist to Drive" optimization cost 2 crashes). All preflight snippets must put `%env` values on a line with NO trailing comment. GGUF on Drive stays (read-only use, verified safe) |
| E17 | **Two-agent deep audit (2026-11-09)** — training-stack + data/eval/stats audits. Confirmed-and-fixed: `remove_unused_columns=True` silently deleted `completion_start` before the collator (E16 companion — the live loss-0 cause was THIS, not the earlier fix); LoRA init ran BEFORE seeding (3-seed protocol partly RNG luck); `adapter_size_mb` counted tokenizer+training args (~10x); no HF revision pinned/recorded; 1 epoch made the convergence/selection protocol degenerate (now 3, matching the v1 paper); `dataloader_num_workers=2` forked collator bookkeeping into workers; eval callback used a different generation protocol than evaluate_spider (128 vs 256 tokens, no stopping criteria, no timeout) so val_ex wasn't comparable to selection evals; callback mutated the SHARED tokenizer's padding_side; baked-in `db_path` could go stale and silently score EX=0 (both eval + callback paths); `--use_sample_manifest` artifacts were named/labeled **dev** while containing val examples; runbooks still used the removed `--split` flag and the 300-example default (finalists would have evaluated 300/1034, arbitrary prefix); execution timeouts scored as plain-incorrect + leaked threads; component "accuracy" counted clauses absent from BOTH queries (the fake 99% having); normalized EM lowercased string literals (case-insensitive literal compare on ~12% of dev rows); aggregate_seeds silently dropped missing fields; load_correctness had no pairing-alignment check; build_results died without matplotlib; stats.py had no CLI (runbook's B3 invocation was a silent no-op); quota rounding could return k+1; difficulty tiers are the heuristic — this Spider copy ships NO gold labels (sample is a seeded draw, not stratified — now recorded in data_audit.json/manifest). Also repaired 29 lines of double-encoded UTF-8 (mojibake) introduced by an earlier PowerShell edit | all fixed + 17 new unit tests (68 total, exit 0); runbooks corrected; **epochs=1→3** (v1-paper parity, ~2 GPU-h/run) |
| E16 | `loss: 0, grad_norm: 0` **persisted even after the E15 offset fix** (match rate 100% yet zero loss) | HF `Trainer(remove_unused_columns=True)` (both trainers, inherited from v1) drops every dataset column that is not in the *model's* forward signature — `completion_start` is not a model argument → **the column is deleted before the collator ever sees it** → all rows masked → loss 0. The E15 runtime warning needs seen≥100, so it didn't stop the run at once | `remove_unused_columns=False` in both TrainingArguments + collator now **hard-raises on batch 1** if features lack `completion_start` (naming this exact footgun). Lesson: any collator that consumes a dataset column must disable used-column pruning or compute its inputs from columns the model forward accepts |
| E15 | **`loss: 0, grad_norm: 0`** at every step from the first live B1 attempt (a silent 74-min no-op per run) | the E13 tokenizer fix (`fix_mistral_regex=True`) changes in-context tokenization so the standalone encoding of `response_template` (`"\n### SQL:\n"`) **no longer appears** in tokenized training text (SentencePiece fuses at/inside the template boundary) → completion-only mask found no template → masked 100% of every row. transformers' guard returns `logits.sum()*0.0` for all-ignored labels — the exact zero-loss signature. v1's trl path had the identical latent flaw | **three fixes, all verified locally (47 tests)**: (1) `verify_template_matches()` fast-fail in both trainers — 4 live B1 runs died in <5 s each instead of burning 74 min (the guard earned its keep immediately); (2) **masking redesigned: token-subsequence matching REPLACED by string location + offset mapping** — the template is a guaranteed substring of the training text, char position → token index via `offset_mapping`, so no tokenization scheme can hide it; (3) the E16 column-drop guard below. trl dependency dropped entirely |
| E9 | v1-era: fp16 collapse (`!!!` output), torch.compile Triton loop, SQLite hangs, `=4.51` pip junk, 0% EX @ctx512 | see `docs/problems.md` (v1) | BF16-only; TORCHDYNAMO handled by L4; 5s SQL timeout; ctx 2048 |
| E32 | **~13 h outage (server restart, 2026-12-12 01:09→13:57) killed both the local supervisor and the Colab runtime.** On reprovisioning, the fresh runtime had **zero runs** (`partial: 0`) because the artifact mirror's tarball path had been failing over 429'd SSH — so `b1_local_runner` would have **re-run completed configs from scratch** (~5 h each) | two-part fix: (1) `restore_artifacts()` packs the newest copy of every run's JSON (newest snapshot wins per file) and pushes it **through the exec channel as a base64 env payload** (3.9 KB, no ssh); (2) the supervisor's "session alive but empty" branch now restores artifacts *before* relaunching. Verified live: `artifacts restored via exec (3940 B); completed runs visible: ['bitnet_r4_all_lr1e4']` then `[SKIP] bitnet_r4_all_lr1e4` and `[RUN] bitnet_r8_all_lr1e4`. Adapter weights still require scp, so an in-flight run restarts from 0 when ssh is down — run 2 lost its epoch-2 progress (checkpoint-1300 was mirrored locally but not pushable) |
| E34 | **Second restart (2026-12-12 20:36) wiped the local `~/.ssh` directory entirely** — both the key and the directory. Every `colab ssh`/`scp` failed with `[colab] no SSH public key found in ~/.ssh/. Run 'ssh-keygen -t ed25519'`. Separately, the live runtime had become **unnamed** (`colab sessions` → `[?] gpu-l4-…`) because it had been attached through the browser, and the CLI could address it by **neither** name (`-s bitnet`) **nor** id (`-s gpu-l4-…`) — both returned "Session not found" | (a) recreate the directory and key: `New-Item ~/.ssh` then `ssh-keygen -t ed25519 -N '""' -f ~/.ssh/id_ed25519`; (b) for an unnamed runtime, `colab stop -s <id>` still works, then let the supervisor allocate a fresh **named** session; (c) recovery then follows E32: provision, restore artifacts via exec, `[SKIP]` completed runs, restart the one in flight. Cost of this incident: run 3 (`r16`) had reached step 597/2100 with no mirrored weights, so it restarted from 0 (~1.7 h lost). Lesson: do **not** open the managed runtime through the browser — attaching the web UI strips the CLI name and makes the runtime undrivable |
| E19 | `colab ssh` returned `403 ... runtime-proxy token may lack permission` (CLI 0.8.0) | outdated CLI; `pip install --upgrade google-colab-cli` → 0.8.1 fixed it | environment now fully drivable over SSH; see §1b |
| E20 | Google Drive cannot be mounted over SSH (`drive.mount()` needs interactive OAuth) | Drive was the plan's only durable store | **runtime local disk (236 GB) + `tools/sync_colab.py`** — json/log tarball every 10 min → `results/v2/colab_runs/<ts>/`. Faster than Drive FUSE and immune to E14 corruption. Adapters pulled at phase end |
| E21 | `xlangai/spider` on HF looked like the obvious data source | its mirror is **parquet-only** — no `database/`, no `train_spider.json` → EX evaluation impossible | Kaggle mirror `jeromeblanchet/yale-universitys-spider-10-nlp-dataset` (96 MB): 166 sqlite DBs + all JSONs, verified identical to the Drive copy. Creds already cached locally (`~/.kaggle/kaggle.json`, user `faizaanpochi`) → pushed to runtime, no user action |
| E22 | E18 assumed transformers must be pinned to 5.21 for BitNet | tested live: `BitNetForCausalLM` loads natively under **transformers 5.24.1 / torch 2.14.1+cu130** with `dtype=bfloat16, device_map="auto"`; tokenizer + `fix_mistral_regex` fine | no downgrade needed; `<5.22` in requirements is a conservative guard, not currently binding |
| E23 | timing estimate 1 h/run (from the old 1-epoch config) | **3 epochs = 2100 steps** at ~6.3 s/step (micro-batch 1 + grad-checkpointing on L4) → **~3.7 h train + ~3×15 min val-EX ≈ 4.5 h/run**; 9 runs ≈ **40 GPU-h ≈ 62 CU** | 429 CU available → ample. Note: the session cell's 4 h `sh()` cap would truncate run 1; the local-disk runner has no cap |

## 1b. Execution workflow (established 2026-12-11, autonomous over SSH)

1. `colab new -s bitnet --gpu L4` → persistent named runtime (429 CU balance)
2. `scp` repo zip + helper scripts via `-o "ProxyCommand=colab ssh --proxy-mode -s bitnet"`
3. Kaggle creds → runtime → Spider (166 DBs) → `prepare_spider` → `/content/data`
4. `nohup python -u src/train_bitnet.py ...` in background. **Caveat:** `nohup ... &` still holds the SSH channel open (child inherits the pipe) → launch a *script file* instead, and reclaim with `colab ssh --force`
5. Chain the rest: `wait_then_sweep.sh` polls for run 1's `metrics.json`, then runs `notebooks/b1_local_runner.py` (idempotent: skips done, `--resume` otherwise)
6. Durability: `tools/sync_colab.py` every 10 min → local repo

**Verified live (run 1, 2026-12-11 11:35Z):** `loss 1.464 → 1.547 → 1.511`, `grad_norm 0.007–0.018`, GPU 53% / 16.6 GB. Real learning signal, collator working, no zero-loss pathology — the E15/E16 class is closed on real hardware.

---

## 5. Results So Far (append as they land)

### B1 progress — 2026-12-12 19:55

Two of nine sweep runs complete; run 3 (`r16_all_lr1e4`) at 352/2100.

| config | ep 1 | ep 2 | ep 3 | best (epoch) |
|---|---|---|---|---|
| r4 / all | 32.0% | 40.0% | 37.0% | 40.0 (2) |
| r8 / all | 36.0% | **48.0%** | 44.0% | **48.0 (2)** |

**Rank ordering reverses v1 at every epoch** (+4, +8, +7). Preliminary: one
seed, n=100, all-modules only. The 3-seed finalist stage decides it. Note both
runs peak at epoch 2, so v1's likely use of the final checkpoint is itself a
confound.

Compute: **351.58 CU remaining** (at 2026-12-14 16:10, while r4_attn trains), burn 2.73 CU/h, ~5.0 h/run observed.

### B1 run 1 COMPLETE — 2026-12-11 23:04

`bitnet_r4_all_lr1e4` (rank 4, all modules, lr 1e-4, seed 42) finished all three
epochs. Full record: `results/v2/run_bitnet_r4_all_lr1e4.json`.

| epoch | step | val EX (n=100) | eval time |
|---|---|---|---|
| 1 | 700 | 32.0% | 986 s |
| **2** | 1400 | **40.0%** ← best | 940 s |
| 3 | 2100 | 37.0% | 1105 s |

- **Best epoch ≠ final epoch**: epoch 2 beats epoch 3 by 3.0 points. Selecting
  `final/` (v1's implicit behaviour) would have discarded the better adapter.
  This is direct, measured justification for the spec §5.2 best-epoch protocol,
  and `b2_pipeline.model_ckpt_dir` already implements it.
- Training: final train loss 0.419, final val loss 0.313; **wall time 4.99 h**
  including the three EX evaluations and the 1400-example val-loss pass.
- Adapter: 5.41 M trainable / 2.42 B (0.2236%), **20.68 MB** (adapter-only —
  the E17 H2 fix; the old metric would have reported ~35 MB by counting the
  tokenizer).
- Peak GPU memory 14.25 GB of 24 GB.
- **0 timeouts, 0 unresolved db paths in all three evals** (E17 B5 live).
- Provenance captured in the artifact: model revision, sample seed/size,
  train-JSONL SHA-256, manifest SHA-256 (E17 H3/M4/M6 live).
- Run 2 (`bitnet_r8_all_lr1e4`, rank 8) started automatically — the B1→run-2
  advance worked on the first real occasion.

Cost calibration (measured): **~5.0 h per run** ⇒ B1 ≈ 45 h ≈ 123 CU of 424.

### First v2 training result — 2026-12-11 19:38

`bitnet_r4_all_lr1e4`, seed 42, epoch 1 (step 700 of 2100), **locked 100-example
val sample: EX = 32.0%** (EM pending; 0 timeouts, 0 db-missing, 100/100 scored,
eval wall time 986 s ≈ 9.9 s/example). Record committed verbatim at
`results/v2/b1_r4all_seed42_eval_history.json`.

- **This is selection evidence, not a paper number** (n=100, single seed).
- It already exceeds v1's *final* 29.0% for the same configuration, but the two
  are not comparable (v1: T4, its own val subset, different decode protocol).
- Three previously untested audit fixes are now proven in production:
  live db-map resolution (`db_missing: 0`, E17 B5), HF revision recorded
  (`model_revision: 276681394656…`, E17 H3), sample provenance embedded in the
  metric (E17 M4).
- Measured cost: **16.4 min per epoch-eval**, so a run ≈ 3.5 h train +
  3 × 16.4 min ≈ **4.3 h** — the earlier 4.5 h estimate holds.

- **Base BitNet b1.58 zero-shot** (first-5 val smoke): EX 20%, EM 0% — smoke
  only, not a paper number.
- **B1 run 1 (`bitnet_r4_all_lr1e4`, seed 42, 2026-12-11)** — in flight:
  loss 1.464 → 1.547 → 1.511 over the first 30 steps, grad_norm 0.007–0.018,
  GPU 53%/16.6 GB. 2100 steps total (3 epochs). Healthy.
- **Dataset reality:** this Spider copy has **no gold difficulty labels**
  (`data_audit.json` → `val_tiers: {"unknown": 1400}`, `stratified: false`).
  The "difficulty-stratified" sample is a seeded random draw and every
  difficulty table is the heuristic `classify_difficulty`. Must be stated in
  the paper.
- **All other numbers pending:** B1 sweep (9 configs) → selection → B2
  (3 seeds + Qwen + full-dev 1034) → stats.

---

## 6. Next Steps / Open Items

**BLOCKED (2026-12-11): no L4 capacity available on Colab.** Everything below
is code-complete and test-verified; execution resumes the moment a runtime is
obtainable. Nothing is lost — the pipeline is idempotent and resumable.

1. **Obtain an L4 runtime** (`colab new -s bitnet --gpu L4`, or Colab UI)
2. `bash /content/setup_runtime.sh` (repo + Kaggle Spider + splits, ~4 min; idempotent)
3. `python -u notebooks/b1_local_runner.py` — 9 configs, checkpoints every 100
   steps (~11 min), resumes from `checkpoint-N` after any reclaim
4. `python -u notebooks/b2_pipeline.py` — stages A–F (selection → finalists →
   full-dev → stats), also idempotent
5. Pull artifacts back (`tools/sync_colab.py` runs a 10-min snapshot loop;
   adapters via scp at phase end)
6. Phase-2 plan (engine matrix C, adapter-gap A, energy E) at spec checkpoint
7. Phase-3 multi-task B (CoNLL03-as-JSON + Banking77)
8. Stretch: D Falcon-E, F BIRD (month-2 CU)
9. **Paper v2** — global **harder** parameter count (0261), ISCMI's five concerns + A/B/C/E

**Closed items:**
- [x] Runtime setup scripted and verified twice (166 DBs, prepared splits)
- [x] Checkpoint cadence fixed (E24) — a reclaim now costs ≤11 min, not a whole epoch
- [x] B2/B3 pipeline written + tested (6 tests)

- [ ] Record Gate 5b tok/s: **done — 27.4 prefill / 12.4 generation tok/s** @1024 ctx
- [ ] **B1 sweep — 9 runs** (~25–35 GPU-h): `notebooks/runbooks/b1_sweep.md` (3 groups: rank / modules / LR)
  - **Per-session preflight (every new Colab session):** mount Drive → unzip repo → `pip install -r requirements.txt` → `pip uninstall -y torchao` → verify `DATA_OK`. **NO `HF_HOME` on Drive** (E14 — corrupts the 4.8 GB weights; local cache re-downloads in ~20 s)
  - r∈{4,8,16,32} @ all-modules, lr 1e-4
  - r4 @ attn-only; r4 @ mlp-only
  - r4-attn @ lr {5e-5, 2e-4, 5e-4}
  - artifact per run: `loss_history.json`, `eval_history.json` (val-EX per
    epoch), `checkpoint_epoch{N}/`, `metrics.json` (with `val_ex_history`)
- [ ] B1 selection evals on locked 100-sample (manifest) → `results/v2/b1/selection.md`
- [ ] B2: best config × seeds {123,456} + Qwen × 3 seeds + full-dev evals + zero-shot baselines
- [ ] B3: paired bootstrap + approx randomization → `stats_pair_best_qwen.json`
- [ ] Phase-2 plan (engine matrix C, adapter-gap A, energy E) at checkpoint
- [ ] Phase-3: multi-task B (CoNLL03-as-JSON + Banking77)
- [ ] Stretch: D Falcon-E, F BIRD (month-2 CU)
- [ ] Verify Gate 6 (adapter→GGUF with `--outfile`) once a real adapter exists

---

## 7. CU Spend Tracker (update per session)

| Date | Session | Runs | Est. CU |
|---|---|---|---|
| 2026-11-06 | Phase-0 pilot (prep + smokes + TQ convert + model download) | - | ~15-20 |
| 2026-12-11 | SSH bring-up: 3 runtime creations, 1 partial run (11 min, reclaimed), Spider DL | ~3 | ~3 (428.27 → 428.27; rate spikes only while sessions live) |
| 2026-12-12 | B1 r4 + r8 complete, r16 partial; server-restart losses | 2.4 runs | 428.27 → 385.30 |
| 2026-12-13 | user-requested stop (weights downloaded); resume 13:39, r16 complete, r32 to step 1400 | ~2.2 runs | 385.30 → 362.84 |
| 2026-12-14 | resumed 13:39; r32 complete (52.0), r4_attn in flight | 1 run in flight | 362.84 → 351.58 (at 16:10, run active) |
| | | **remaining at last reading** | **341.34** (2026-12-14 21:45) |

### Budget forecast (measured rates, 2026-12-14)

Basis, from what the runs actually cost so far: BitNet sweep run ≈ 4.5-5.2 h;
100-example eval ≈ 19 min; CU burn 2.73/h.

| Remaining block | Estimate |
|---|---|
| B1: r4_mlp remainder + 3 LR configs | ~17 h ≈ 46 CU |
| B2 stage A: 9 selection evals (100 ex) | ~3 h ≈ 8 CU |
| B2 stage C: 2 zero-shot evals (1034 ex) | ~6.5 h ≈ 18 CU |
| B2 stage D: 2 BitNet seeds + 3 Qwen seeds | ~17 h ≈ 46 CU |
| B2 stage E: 6 full-dev evals (1034 ex) | ~20 h ≈ 55 CU |
| Phase-2 engine matrix + energy + gap | ~3-5 h ≈ 11 CU |
| Phase-3: 16 task runs (2 epochs, tasks smaller) | ~10-15 h ≈ 34 CU |
| **total** | **~77-85 h ≈ 210-232 CU** |

Balance 341 CU leaves ~110 CU headroom, so the remaining study is affordable
at the current burn rate, but B2 is the expensive half and the estimate assumes
no wasted runs. Any re-run of a BitNet finalist costs ~13 CU. Phase-2 must run
when training is idle (its runner refuses otherwise), so it cannot overlap B2.

---

## 8. Stop / resume record (2026-12-12, user request)

Training was stopped on request. Nothing was lost that existed at the time:

| Run | State on stop | Preserved where |
|---|---|---|
| `bitnet_r4_all_lr1e4` | COMPLETE (val_ex 32/40/37) | `checkpoint-2100` (21.7 MB) + json, local mirror |
| `bitnet_r8_all_lr1e4` | COMPLETE (val_ex 36/48/44) | `checkpoint-1300` (43.3 MB) + json, local mirror |
| `bitnet_r16_all_lr1e4` | INTERRUPTED at step ~660/2100 | `checkpoint-300/400/500/600` (86.6 MB each), local mirror |

- Runtime adapters for r4/r8 had already been pruned on the box; the local
  weight mirror held them, which is why the download worked. r16 checkpoints
  were pulled in the same pass.
- Integrity: bundle sha256 `a6a11dd9...0158` matched on both ends; every
  `.safetensors` header parses. Per-file hashes: `results/v2/checkpoint_manifest.json`.
- Session stopped (`colab stop -s bitnet`): 0 sessions, 0.00 CU/h, balance 385.30 CU.
- Binaries stay out of git (`results/v2/colab_runs/` is ignored); the manifest
  is the checked-in record.

**Resume procedure**

1. `python tools/supervisor.py --retry 180 --poll 600 --accelerators L4`
   (allocates a named L4 session, provisions, then restores JSON artifacts).
2. Restore weights before letting B1 start, so `--resume` sees them:
   `scp -o "ProxyCommand=colab ssh --proxy-mode -s bitnet" results/v2/colab_runs/_weights/bitnet_r16_all_lr1e4/checkpoint-600 root@colab:/content/runs/bitnet_r16_all_lr1e4/`
   (same for r4/r8 if a full-dev eval of them is ever needed).
3. `notebooks/b1_local_runner.py` skips any config whose `metrics.json` exists;
   r4/r8 are restored as JSON, so only r16 onward re-runs.
4. r16 resumes at checkpoint-600 (mid-epoch-1). Steps/epoch = 700; the runner
   logs to `/content/runs/b1_batch.log`.

Cost note: the stop discarded ~1.1 h of r16 progress (6.14 s/it at step 660);
everything else waits on GPU wall-clock, not on missing artifacts.

### 8.1 E37 — the stop-time bundle was not resumable

The download bundler filtered to `adapter_model.safetensors` + config, so the
r16 checkpoints it produced (400/500/600) cannot be used with
`trainer.train(resume_from_checkpoint=...)`: transformers raises
`ValueError: Can't find a valid checkpoint` when `trainer_state.json` is
absent, and without `optimizer.pt`/`scheduler.pt` the LR schedule and Adam
moments would silently restart even if it loaded.

Only `checkpoint-300` (pulled earlier by the supervisor's whole-directory
mirror) is a complete Trainer checkpoint, so **r16 resumes from step 300, not
600**: ~30 min of steps is replayed rather than lost. The adapter-only
directories are preserved under `results/v2/colab_runs/_adapters_only/`
(weights are valid; they are simply not resumable).

Fixes landed:

- `tools/bundle_checkpoints.sh` packs complete checkpoint directories and
  prints `[NOT RESUMABLE]` with the missing filenames for any incomplete one.
- `tools/supervisor.py:newest_local_checkpoint` now only returns checkpoints
  where `is_resumable_checkpoint()` holds, and returns `None` when none
  qualify, so a restore can never put `--resume` on a broken directory.
- Tests: skip adapter-only, prefer the older complete one, return `None` when
  every checkpoint is adapter-only.

### 8.2 Audit of the never-executed stages (E39-E47)

Session resumed 2026-12-13: r16 restored from `checkpoint-300` and continued
(322/2100 -> 572/2100 at 5.6-6.6 s/it). While it trained, a read-only audit
covered the four modules that had never run on hardware (`b2_pipeline.py`,
`phase2_runner.py`, `phase3_runner.py`, `benchmark_engines.py`) plus every
module they import. Defects found and fixed, all reproduced locally or on the
runtime before changing code:

| ID | Defect | Consequence if unfixed |
|---|---|---|
| E39 | `benchmark_engines` wrote `benchmark_<path>.json`; phase2 expected `benchmark_<path>_<model>.json` | Qwen-eager overwrites BitNet-eager; skip-checks never match, so a reclaim re-benchmarks everything |
| E41 | `phase2.stage_engines` read `p["llamacpp_bitnet"]`, which `plan()` never set | `KeyError` *after* every HF benchmark finished; adapter-gap never reached via `--stage all` |
| E43 | both trainers resumed from the highest `checkpoint-N` by name | a reclaim during a save -> resume raises on missing `trainer_state.json`; `metrics.json` never written; supervisor retries the same directory forever |
| E44 | `b2 --stage all` fell back to a stale `selection.json` when stage B failed | finalists trained for the wrong config, then "DONE" |
| E42 | stage rc ignored; `main` returned 0 unconditionally | a 1-of-6 finalist roster is reported as a complete B2 |
| E45 | llamacpp payload kept no record that it timed the base GGUF | reader may attribute un-merged timing to the fine-tuned adapter |
| E46 | `conll2003` loads via script; `datasets 5.0.1` removed script support | Phase-3 extraction data never built, and the phase returned success with zero jobs |
| E47 | `phase3.stage_eval` was a stub (`"trained (eval requires...)"`) | 16 jobs -> adapters -> no task metrics; contribution B unanswerable |

Runtime evidence for E46: `datasets 5.0.1`, `conll2003` ->
`RuntimeError: Dataset scripts are no longer supported`; `tomaarsen/conll2003`
loads 14041/3250/3453 (the real splits), `PolyAI/banking77` loads 10003/3080.
`prepare_tasks.CONLL_CANDIDATES` now tries parquet mirrors first.

Verification: 238 tests (22 new) pass locally; all six changed modules were
hash-matched onto the live runtime and `py_compile`d there without disturbing
the training process; `conferencepaper.zip` was rebuilt so a reallocation
cannot resurrect the old code.

Deliberately not changed mid-sweep: the trained configuration (`--gamma` wiring
for the adapter-gap headline, energy sampler wiring, llama.cpp greedy flag).
They affect Phase-2 only and are queued as E48-E50; changing them now would
either alter the running comparison or add untested flags to a path that has
already been smoke-tested.

### 8.3 Phase-2 gaps closed, and the first adapter-gap measurement (E48-E51)

E48 energy: `energy.py` existed and was never called, so the Pareto table would
have shipped without energy numbers. `benchmark_engines` now samples NVML around
the HF generation loop and writes `energy_j`, `mean_watts`, `j_per_prompt`,
`tokens_per_joule` with an explicit scope string ("generation loop incl. warmup
prompts"). The llamacpp path records null with reason "not sampled (CPU path)" —
nvidia-smi would read an idle GPU there and the number would be fabricated.

E49 gamma: the adapter-gap headline needs the ternary scale, which never reached
`adapter_gap.py`. It now derives gamma as the element-weighted mean |W| over
exactly the base tensors the adapter's `target_modules` touch.

E50 base-model lookup: the weights may live in `/content/bitnet_bf16` (after
provisioning) or only in the HF cache on a runtime that merely trained. The
lookup checks both; a stop/reclaim that wiped `/content` was the trigger.

E51 the metric itself was wrong. `rounding_fraction` alone is 100.00% for any
realistic adapter (LoRA deltas are small by construction), which reads as a null
result. The measurement is the margin `max|ΔW| / (γ/2)`, per layer, against
per-tensor gamma. Measured on the real r4 adapter (`checkpoint-2100`) against
the cached BF16 base weights, **all 210 adapted layers**, gamma 2.1729:

| quantity | value |
|---|---|
| adapter layers | 210 |
| rounding_fraction | 1.0 |
| layers collapsing | **210 / 210** |
| margin min / max | **0.0065 / 0.0630** |

So the largest delta entry in any layer is 0.7-6% of the rounding boundary: a
naive merge into the native ternary checkpoint annihilates the fine-tuning
signal everywhere, not just on a sample. That is contribution A's claim with a
number rather than an adjective, and `docs/tables/table7_adapter_gap.md` now
renders it from the artifact (`results/v2/adapter_gap.json`).

E60: the first version of that analysis held every base tensor in memory
(~1.8 GB for a full adapter) while a training job was running. It now
accumulates abs-sums and element counts and drops each tensor immediately, so
the full 210-layer run costs seconds and no resident set growth.

Correction to an earlier commit message: "276 pass" was a miscount. The suite
had 273 test functions at that commit and the count is 275 now (two sweep-pin
tests added). pytest reports one case per function here; there is no
parametrisation to explain the difference.

### 8.5 E64 — the best-epoch adapter was lost for two runs

The epoch callback does write `checkpoint_epoch{N}`, but the weight mirror only
ever carried `checkpoint-N`. When the runtime died, the epoch-level saves died
with it; on restore the runs had only Trainer's step checkpoints, and
`save_total_limit=3` had already pruned everything except the last three.

Consequence, measured by the new B2 preflight on the live runtime:

| run | best epoch | step of best | available | matches? |
|---|---|---|---|---|
| r4 | 2 | 1400 | `checkpoint-2100` | **no** (epoch 3, 37.0) |
| r8 | 2 | 1400 | `checkpoint-1300` | **no** (late epoch 1) |
| r16 | 3 | 2100 | `checkpoint_epoch3` | yes |

r16 is exact because it finished on the current runtime, which still has its
epoch save. r4 and r8 cannot be evaluated at their best epoch: those adapters
are gone, not merely misplaced.

Mitigations landed:

- `checkpoint_select.selection_report()` returns the step the selected
  checkpoint actually encodes and whether it matches the best epoch.
- `b2 --stage plan` prints a warning per mismatched run and includes
  `checkpoint_warnings` in the report, so the launch is never silent about it.
- `stage_b` records `checkpoint`, `actual_step` and `matches_best_epoch` per
  row, and `selection.md` carries a note naming the affected runs.

What this means for the paper: the r4/r8 full-dev rows (if those configs are
reported) must state which checkpoint produced them, and must not be compared
as if they were best-epoch numbers. The likely winners (r16 now, r32 when it
finishes on this runtime) have intact epoch saves, and B2's finalists are fresh
runs, so the headline 3-seed numbers are unaffected.

E65 closes the cause: `remote_weights.sh` now packs `checkpoint_epoch*` into the
same tarball as the newest step checkpoint, and `pack_checkpoint`/`restore_weights`
carry them through a reclaim. Verified on the runtime: r16's archive contains
`checkpoint_epoch1/2/3` and grew 227 MB -> 461 MB. Runs from here on (r32, the
five remaining configs, and every B2 finalist) keep their best-epoch adapter
even if the runtime dies.

---

## 9. Protocol decisions (do not silently change)

These were decided deliberately; changing them mid-study would invalidate the
comparisons they support. Any change needs a note here first.

1. **The module ablation is anchored at rank 4, not at the winning rank.**
   `r4/all` vs `r4/attn` vs `r4/mlp` differ in exactly one factor. Anchoring at
   the winner would vary rank and modules together, so the contrast would no
   longer be interpretable. It also matters practically: `r4/attn @ lr 1e-4`
   doubles as the 1e-4 baseline of the LR sweep. If a rank x module interaction
   ever becomes a claim in the paper, the honest move is an *additional* run
   (e.g. `r16/attn`, ~5 h) labelled as an interaction probe - never a
   substitution for the r4 sweep.
2. **Two table filters encode decision 1.** `table_module_sweep` and
   `table_lr_sweep` filter on `MODULE_SWEEP_ANCHOR_RANK = 4`, not on the
   selected rank. The previous version filtered on the winner's rank, which
   would have silently produced an empty Table 2 the moment r8/r16/r32 won the
   rank sweep. Captions now state the anchor.
3. **Training settings are held fixed across the nine sweep runs** despite
   measured 20-45% throughput levers (see `docs/optimization-research.md`).
   Runs 1-2 were already trained; a mid-ablation change would make the ranking
   depend on a disclosure argument rather than identical settings.
4. **Selection uses the locked 100-example sample; reported numbers come from
   full dev (n=1034) with three seeds.** Selection evidence is never mixed into
   reported results.

### 8.4 B1 progress (updated as runs complete; table below kept as of 2026-12-13)

| run | epoch 1 | epoch 2 | epoch 3 | best | hours | adapter |
|---|---|---|---|---|---|---|
| `bitnet_r4_all_lr1e4` | 32.0 | 40.0 | 37.0 | **40.0** (ep 2) | 4.99 | 20.7 MB |
| `bitnet_r8_all_lr1e4` | 36.0 | 48.0 | 44.0 | **48.0** (ep 2) | 5.22 | 41.3 MB |
| `bitnet_r16_all_lr1e4` | 38.0 | 48.0 | 50.0 | **50.0** (ep 3) | 4.62 | 82.6 MB |
| `bitnet_r32_all_lr1e4` | 41.0 | — lost | **52.0** | **52.0** (ep 3) | ~3.0 | 165.1 MB |
| `bitnet_r4_attn_lr1e4` | 23.0 | 26.0 | 24.0 | **26.0** (ep 2) | 4.46 | 7.65 MB |
| `bitnet_r4_mlp_lr1e4` | 27.0 | 31.0 | 34.0 | **34.0** (ep 3) | ~3.8 | 13.0 MB |
| `bitnet_r4_attn_lr5e5` | 17.0 | — | — | 17.0 (ep 1, running) | — | — |

r32's epoch 2 is a real gap, not an omission: the runtime was stopped while its
epoch-2 evaluation was running, and at that time the callback saved the epoch
adapter only after scoring, so both the adapter and the score were lost. Epoch 1
was recovered from the stop-time bundle; E69 now saves the adapter before the
evaluation so this cannot recur. Its wall-clock is estimated (1.78 h measured
after the resume plus ~1.24 h before the stop) and is marked as such in the
artifact rather than presented as measured.

The nine evaluations present at that time scored 100 examples each with 0 timeouts and 0 db-missing (see b1_running_curves.json for the current totals).
r16 was resumed from `checkpoint-300` after the stop, so its 4.62 h excludes the
discarded 0.5 h.

Reading: best-epoch EX rises with rank (40 < 48 < 50), but the r8→r16 gap is
2 points at n=100 and one seed, and r16 only separates at epoch 3 while r4/r8
peak at epoch 2. The defensible claim so far is "rank 8 or 16 clearly beats
rank 4, and 16 may add a little"; B2's 3-seed full-dev runs decide it. The v1
conclusion that rank 4 is optimal is contradicted at every epoch by both larger
ranks.

E58: `metrics.json` carries `final_val_loss: NaN` for r8 and r16 (r4 is 0.313).
Validation loss is not used for selection (val-EX is) and does not affect the
reported numbers, but NaN is invalid JSON per RFC 8259, so strict parsers will
reject those files. Queued as a post-B1 fix: the eval-loss aggregation almost
certainly averages over batches whose completion-only labels are all -100.
Deliberately not touched mid-sweep, because editing the trainer during a
5-hour run risks the run for a field nothing reads.


### 8.6 Independent review and fixes (E73-E81)

A read-only critic agent reviewed the repo on 2026-12-14 and returned FAIL with
these findings, all now addressed except where noted:

- **E73 (critical)** `b2_is_complete` counted files and counted `selection.json`,
  so [selection.json, seed_aggregate.json] = 2 declared B2 done without
  `stats_pair_best_qwen.json` (stage F writes the aggregate before the pair
  test). Now requires membership of both required names; `remote_ops.b2_status`
  likewise; the old count-based test was replaced.
- **E74 (high)** `pack_artifacts` packed only `runs/**`, so a reclaim mid-B2
  lost every evaluation under `results/`. It now packs `results/**` too (the
  exec mirror already carried them).
- **E75 (high)** the E72 dagger existed only in Table 1; the selection versions
  of Tables 2/3 now dagger and footnote mismatched checkpoints as well.
- **E76 (high)** `selection_report` treated any epoch-level save as matching,
  so `final/` (always the last epoch) falsely matched a run whose best epoch was
  earlier. It now matches only the best epoch's save or its step.
- **E77 (medium)** `--stage A` and `--stage C` exited 1 after doing their work;
  stage A/E ignored subprocess rc; existence-only skips accepted truncated
  summaries. Fixed (single stages return; rc recorded; summaries parsed).
- **E78 (medium)** stage B ranked by the re-evaluation, which for r4/r8 uses a
  surviving checkpoint rather than the best epoch. It now ranks by the B1 curve
  best val-EX (`selection_score`), recording both that and the basis.
- **E79 (medium)** Phase-2 hardcoded r4_attn/r4_all and skipped the gap if any
  `adapter_gap.json` existed. It now prefers the B2 selection.json winner and
  writes a per-adapter gap file when an existing one is for a different adapter.
- **E80 (medium)** the generated Table 1 showed r32's estimated 3.02 h as if
  measured; estimated hours now carry `*` and a footnote.
- Paper/doc corrections: header counts (5 of 9 completes), module/LR status rows,
  "3 of 4 ranks" heading, "every scored epoch" (r32 epoch 2 was lost), Methods
  §3.3 now describes the r4-anchored design actually run, test count 304, Qwen
  recipe described accurately, checkpoint_manifest and cost block refreshed.

E84 (2026-12-15) addressed the Phase-3 items: extraction F1 is now micro
(entity_micro_prf) instead of a per-sentence macro average that scored a perfect
model ~0.5; model unloading between Phase-3 evals (del + gc + empty_cache);
missing task data fails the stage; the spec's winner-seed expansion exists
(stage_winners trains the best seed-42 config per task/model at seeds 123/456,
then re-evaluates). Still open (Phase-2/post-B2): llama.cpp greedy flag, and
zero-shot stage-C outputs not yet wired into a table. The supervisor appeared to die silently at 15:56 on 2026-12-14 (no traceback; training kept running). E82 found the cause: the loop was blocked inside mirror_weights' scp (timeout 1800 s per run) and wrote no heartbeat until after the weight mirror, so a wedged SSH channel was indistinguishable from a dead process. ssh/scp timeouts are now 120/240 s, one failed copy ends the cycle, and the heartbeat is written before the weight mirror.


### 8.7 E85 - the artifact mirror can lag a completion by one poll

On 2026-12-16 the stop was requested moments after r4_attn_lr2e4 finished. Its
metrics.json was written after the last 10-minute artifact mirror snapshot, so
the supervisor restored 7 of 8 completed runs: lr2e4 had eval_history.json but
no metrics.json, and the relaunched runner would have treated it as pending and
re-run it from checkpoint-2100. Caught immediately after the resume: the tracked
copy results/v2/b1_histories/bitnet_r4_attn_lr2e4/metrics.json was pushed to
/content/runs/bitnet_r4_attn_lr2e4/metrics.json, and done went 7 -> 8 with the
runner proceeding to r4_attn_lr5e4.

Rule: after any resume, compare done/9 with the completed curves and the
tracked histories before trusting the runner's pending list. A tracked
b1_histories file is the authoritative copy when the mirror is older.


### 8.8 B1 complete and B2 launched (2026-12-16 night)

B1 finished 9/9: r4 40, r8 48, r16 50, r32 52, r4_attn 26, r4_mlp 34, lr5e5 18,
lr2e4 37, lr5e4 49. Winner on the locked sample: r32/all lr 1e-4 (52.0); the
LR sweep at r4-attn is monotone in LR (5e-5 18 < 1e-4 26 < 2e-4 37 < 5e-4 49).

B2 preflight initially refused (exit 2): bitnet_r8_all_lr1e4 had metrics but no
loadable checkpoint on the restored runtime. Cause: the local mirror had only a
truncated checkpoint-1300.tgz (download interrupted mid-write). Recovered the
complete r8 checkpoint from the verified all_weights.tgz bundle (3ef8ff18...),
pushed it, and the preflight then passed all nine runs.

B2 launched via the supervisor's ssh fallback after exec launch_b2 timed out
(21:28). The supervisor then logged "exec launch_b2 failed: TimeoutExpired" and
relaunched via ssh; that launch actually started B2 once (pid 98297, STAGE A).

E86: the supervisor restarted at 21:37 would have launched a second B2 because
should_launch_b2 did not know one was running (and main had no adoption path).
Added adopt_if_running(): at done>=9, if b2_status reports alive, the supervisor
adopts the running pipeline instead of launching. Fallback ssh now bounded to
180 s / 1 retry. Verified live: 21:42:56 "B2 already running - adopting the
existing pipeline". Single b2_pipeline.py instance confirmed by pgrep.


### 8.9 B2 Stage A complete, Stage B selection written (2026-12-17 00:20)

Nine of nine Stage-A re-evaluations written (locked 100-sample, evaluate_spider; all scored
100, 0 timeouts), and Stage B wrote selection.json + selection.md. Stage C (zero-shot full
dev) started right after.

| run | stage-A EX | EM | curve best (selection_score) | checkpoint |
|---|---|---|---|---|
| r32_all | 49.0 | 33.0 | 52.0 | epoch3 (exact) |
| r16_all | 55.0 | 34.0 | 50.0 | epoch3 (exact) |
| r4_attn lr5e4 | 47.0 | 30.0 | 49.0 | epoch3 (exact) |
| r8_all | 44.0 | 30.0 | 48.0 | checkpoint-1300 (substitute) |
| r4_all | 41.0 | 28.0 | 40.0 | checkpoint-2100 (substitute) |
| r4_attn lr2e4 | 32.0 | 18.0 | 37.0 | epoch2 (exact) |
| r4_mlp | 33.0 | 23.0 | 34.0 | epoch3 (exact) |
| r4_attn lr1e4 | 21.0 | 12.0 | 26.0 | epoch2 (exact) |
| r4_attn lr5e5 | 14.0 | 6.0 | 18.0 | epoch2 (exact) |

Winner by selection_score (the B1 per-epoch curve, per E78): r32_all lr1e-4 at 52.0. The
standalone Stage-A harness re-ranks the top two (r16 55.0 > r32 49.0) - both from their
exact epoch-3 adapter, so this is harness variance, not substitution; the selection rule
uses the curve, and Table 1 now states both numbers. r4/r8 are E64 substitutes and the
table daggers them. results/v2/selection.json is now tracked and Tables 1-3 render from it.


### 8.10 Runbook after B2 (phase transition, 2026-12-17)

B2 runs unattended; the supervisor adopts/relaunches it and exits 0 when
stats_pair_best_qwen.json and seed_aggregate.json are present. After it finishes:

1. Phase-2 engine artifacts were wiped by the 2026-12-14 stop. Re-provision before Phase-2:
   push tools/provision_llamacpp.sh to /content/ and run it (nice -n 19, ~25 min CPU;
   builds llama-cli, downloads BF16 weights to /content/bitnet_bf16, converts TQ2_0 GGUF
   to /content/models/). The adapter-gap gamma uses the HF-cache BF16 snapshot if
   /content/bitnet_bf16 is absent (find_base_model).
2. Phase-2 (must run with training idle - its runner refuses otherwise):
   colab exec -s bitnet -f notebooks/phase2_runner.py --env ARGS="--stage plan"   # expect paths + adapter_gap true
   colab exec -s bitnet -f notebooks/phase2_runner.py --env ARGS="--stage all"
   Outputs: results/benchmark_hf_eager_bitnet.json, benchmark_hf_compile_bitnet.json,
   benchmark_hf_eager_qwen_4bit.json, benchmark_llamacpp_bitnet.json, adapter_gap*.json.
   Engine artifacts get mirrored by the supervisor; copy them into results/v2/ for tables.
3. Phase-3: data is already built (/content/data/extraction_*.jsonl, classification_*.jsonl,
   task_splits/); run notebooks/phase3_runner.py --stage all (train grid seed 42 -> eval ->
   winners seeds 123/456 -> eval). Extraction F1 is micro (E84); winner-seed expansion implemented.
4. Copy mirrored artifacts (results/b2/* summaries, stats_pair, seed_aggregate, zero_shot_*,
   benchmark_*.json, phase3 metrics) into results/v2/ and run:
   python tools/make_paper_tables.py --results_dir results/v2 --out_dir docs/tables
   Then fill docs/paper-v2-draft.md section 4.4 (Tables 4-6) and the Abstract from artifacts.

Wiring note still open for the write-up: Stage C zero-shot summaries live under
results/b2/zero_shot_<model>/ and are not yet consumed by any table or aggregate.


### 8.11 Phase-2 artifacts re-provisioned during Stage C (2026-12-17 00:53)

While B2 Stage C ran on the GPU, tools/provision_llamacpp.sh was re-run at nice 19
on the runtime (the stop had wiped llama.cpp/GGUF). It finished in ~10 min:
binary /content/qvac-fabric-llm.cpp/build/bin/llama-cli, BF16 weights
/content/bitnet_bf16, and the TQ2_0 export /content/models/bitnet.tq2_0.gguf
(1,203,563,616 bytes), smoke test exited cleanly.

`phase2_runner --stage plan` then reported:
  bitnet_checkpoint = /content/runs/bitnet_r32_all_lr1e4/checkpoint_epoch3  (B2 winner, E79)
  llamacpp_binary + gguf present, llamacpp_bitnet path included
  adapter_gap = true
  blocked_by_training = true   (correct: Stage C is running; Phase-2 must wait for idle GPU)

Note: a session reallocation before Phase-2 runs would wipe these again; re-run
provision_llamacpp.sh then if the artifacts are missing.


### 8.12 Stop during B2 Stage C (2026-12-17 01:40)

Stopped at the user's request. Order: killed local waiter and supervisor, killed
b2_pipeline on the runtime, bundled weights (1.71 GB, sha 97ec876e...) and all
results/logs (114 KB, sha 55c5813c...), downloaded and hash-verified both,
terminated the session. Balance 278.12 CU, 0.00 CU/h.

State at stop: B1 9/9; B2 Stage A 9/9 and Stage B selection.json written
(winner r32_all, selection_score 52.0; tracked copy refreshed, selection.md now
also tracked). Stage C (zero-shot full-dev) had run its first BitNet eval for
~1.4 h but evaluate_spider creates its output directory only at save time, so
no results/b2/ exists and that eval restarts from zero on resume (~3.3 h). All
Stage-A val summaries and results are inside the downloaded artifacts_b2.tgz
and the colab_runs mirror.

To resume: run tools/supervisor.py; it adopts a running B2 if one exists or
relaunches b2_pipeline --stage all, which skips Stage A (summaries present in
the mirror) and restarts Stage C.


### 8.13 Resumed 2026-12-17 16:51; B2 resumed in Stage C

L4 capacity was temporarily unavailable for ~20 min (retries every 180 s; no G4
used). GPU allocated ~17:11, provisioned 17:13:49, artifacts restored via scp
17:14:30 (mirror lagged snapshot had 186 JSONs), weights restored 17:23-17:36
(9 runs incl. r8 checkpoint-1300), B1 runner launched 17:36:33 and skipped all
nine completed runs, B2 preflight passed and B2 relaunched 17:39:32 via launcher
('launched': True). Stage A skips from restored summaries; Stage C zero-shot
restarts from zero (the killed partial eval was never written). Single b2
python process confirmed; supervisor heartbeat fresh 17:49:51.

Stage C ETA: BitNet zero-shot ~21:00, Qwen ~00:30; then Stage D (BitNet r32/all
seeds 123/456 + Qwen seeds 42/123/456), E, F.


### 8.14 First full-dev result: BitNet base zero-shot (2026-12-17 ~20:30)

Stage C's BitNet zero-shot run finished on the full 1034-example dev split:

  execution_accuracy 20.6%  exact_match 3.87%  n=1034  ex_timeouts=0

(no adapters, --zero_shot, base microsoft/bitnet-b1.58-2B-4T-bf16). Summary
copied to results/v2/b2/zero_shot_bitnet/eval_summary_dev.json; table8_zero_shot.md
now shows it and lists Qwen as PENDING. Qwen zero-shot is the running Stage C job.


### 8.15 Stage C complete, Stage D launched (2026-12-17 21:34)

Zero-shot full-dev (n=1034, 0 timeouts):
  bitnet base   EX 20.6%  EM 3.87%
  qwen_4bit base EX 51.74% EM 10.15%
Both summaries copied to results/v2/b2/zero_shot_*/; Table 8 complete; paper 4.4
finalised. The un-adapted ternary base is 31 points behind 4-bit Qwen.

B2 stage log: STAGE A skipped (9 summaries), STAGE B rewritten, STAGE C done,
STAGE D started: finalist training run dir bitnet_best_all_r32_1e-4_seed123
created (roster: BitNet r32/all seeds 123,456 then qwen_4bit seeds 42,123,456).


### 8.16 Stage D first finalist epoch-1 (2026-12-17 22:46)

bitnet_best_all_r32_1e-4_seed123 (finalist config r32/all lr1e-4, new seed 123):
epoch 1 val_ex = 47.0 (100 scored, 0 timeouts) at step 700 - above the B1 seed-42
value for the same config (41.0). Epochs 2-3 and metrics.json pending (~01:30-02:00);
then seed456 and qwen_4bit_seed42/123/456.


### 8.17 Stage D seed123 epoch 2 (2026-12-18 00:25)

bitnet_best_all_r32_1e-4_seed123: epoch1 47.0, epoch2 51.0 (each 100 scored, 0 timeouts).
Compare seed-42 B1 curve for the same config: [32,40,37] at these epochs? No - B1 r32 seed42
was [41.0, 52.0, 49.0] (see b1_running_curves); seed123 is [47.0, 51.0, ?]. Epoch 3 evals and
metrics.json due ~02:00, then seed456 and qwen_4bit seeds 42/123/456.


### 8.18 Stop during Stage D seed123 epoch 3 (2026-12-18 01:00)

Stopped at the user's request. Order: cancelled the 03:17 scheduled check, killed
the local waiter and supervisor, killed b2_pipeline plus its train_bitnet child
on the runtime, bundled weights (3.26 GB, sha e07695d5...) and results
(290 KB, sha badfbc0f...), downloaded and hash-verified both, terminated the
session (balance 256.80 CU, 0.00 CU/h).

State at stop: B1 9/9; B2 Stage A/B/C complete (zero-shot baselines BitNet 20.6% /
Qwen 51.74% EX n=1034); Stage D first finalist
bitnet_best_all_r32_1e-4_seed123 was interrupted mid epoch 3 at ~step 1640:
epochs 1-2 scored 47.0 and 51.0 (checkpoints 1400-1600 and checkpoint_epoch1/2
preserved). metrics.json absent for it; seed456 and the three Qwen seeds never
started; Stage E/F not run.

Resume: tools/supervisor.py -> allocate/provision/restore artifacts+weights
(incl. r8 checkpoint and seed123 checkpoint-1600) -> B2 --stage all skips
A (summaries), rewrites B, skips completed C summaries (both zero_shot
summaries exist on runtime/mirror!), and Stage D resumes seed123 from
checkpoint-1600 (--resume in b2_pipeline picks checkpoints), then seed456/Qwen,
then Stage E/F.

NOTE: Stage C outputs (zero_shot_bitnet and zero_shot_qwen_4bit summaries) exist
on the runtime and mirror; Stage C is idempotent (skips existing summaries), so
resume will not re-run them. Phase-2 artifacts were provisioned in the 17:39
session but were wiped by this stop; re-run tools/provision_llamacpp.sh later.


### 8.19 Resume after the 01:00 stop (2026-12-18 evening) - E89

Resumed 19:03 (L4 allocated 19:13 after two capacity waits; provisioned 19:15).
Artifacts restored 19:16 (215 JSONs; the exec restore hit FileNotFoundError ->
scp fallback) and weights restored 19:20-19:36 including seed123
checkpoint-1600 and the eight B1 adapters. B1 runner relaunched 19:41, done=9;
B2 preflight passed and B2 was relaunched 19:55 via the supervisor's ssh
fallback (exec launch_b2 timed out at 19:55:37). b2_pipeline skipped Stage A
and C, rewrote B, and resumed seed123 from checkpoint-1600 (confirmed
1707/2100 at 20:08; epoch-3 eval due ~20:55). A second L4 was attempted at
19:38 and refused ("Allocation refused (precondition failed)"): the account
allows one active session; the study stays single-L4.

E89 (high, fixed): the supervisor wedged 19:55-20:09 in the ssh fallback.
The direct colab.exe exited on timeout, but its ssh.exe child + ProxyCommand
python survived holding the stdout/stderr pipes; subprocess.run's timeout
path then blocked in communicate() forever (no heartbeat, no log, while B2
ran fine). Fixed tools/supervisor.py run(): Popen + on timeout kill the whole
tree (taskkill /F /T /PID on Windows, killpg on POSIX) and drain the pipes
with a 15 s bound. Regression test in tests/test_supervisor_logic.py. The
hung supervisor tree + orphan ssh (pid 6700) were killed and the supervisor
restarted 20:15; it adopted the running B2 at 20:18:02 (E86 path).
Test count 328.


### 8.20 Stage D seed123 complete (2026-12-18 21:25)

bitnet_best_all_r32_1e-4_seed123 finished: epochs 47.0 / 51.0 / 48.0
(3 x 100 scored, 0 timeouts), metrics.json written (train loss 0.1493,
final_val_loss NaN as in 7 of 9 B1 BitNet runs), adapter 165 MB,
peak 14.85 GB, resumed at checkpoint-1600. Curve compared with seed42
[41.0, 52.0, 49.0]: both peak at epoch 2, seed123's peak 51.0 vs 52.0.
training_time_sec (5233.6 s) covers the resumed process only, not the
01:00-stopped prefix. Histories copied to
results/v2/b1_histories/bitnet_best_all_r32_1e-4_seed123/.
Stage D moved on to bitnet_best_all_r32_1e-4_seed456 (run_config.json at
21:25); then qwen_4bit_seed42/123/456, Stage E (6 full-dev evals), Stage F.


### 8.21 Phase-2 artifacts provisioning restarted during Stage D seed456 (2026-12-18 21:44)

The 19:13 session reallocation had wiped llama.cpp/GGUF/BF16 from the runtime.
Pushed tools/provision_llamacpp.sh to /content and started it detached at
nice 19 while bitnet_best_all_r32_1e-4_seed456 trains on the GPU (same
pattern as 8.11 during Stage C): pid 39169, log
/content/provision_llamacpp.log, cloning qvac-fabric-llm.cpp then building
llama-cli, downloading BF16, exporting TQ2_0 GGUF. CPU-only, niced; B2
untouched (pid 12041). Note: `colab ssh -- "<cmd> ... &"` launches the
remote command but the CLI itself can hang on exit; the detached process is
unaffected, so kill the local ssh/colab tree after checking via exec.


Provisioning finished cleanly: llama-cli 6.75 MB at
/content/qvac-fabric-llm.cpp/build/bin/llama-cli, TQ2_0 export
/content/models/bitnet.tq2_0.gguf 1,203,563,616 bytes, smoke test exited.
`phase2_runner --stage plan` then reported bitnet_checkpoint
r32_all/checkpoint_epoch3, qwen_checkpoint null (not trained yet),
paths [hf_eager_bitnet, hf_compile_bitnet, llamacpp_bitnet],
adapter_gap true, blocked_by_training true (seed456 at 387/2100, 6.2 s/it).
Local server restart at ~22:05 cancelled the shell watchers only; the
detached supervisor (pid 10596) and remote B2/provisioning were unaffected.


### 8.22 Stop during Stage D seed456 epoch 3 (2026-12-19 01:00)

Stopped at the user's request ("lets stop for today"). Order: killed the local
supervisor (pids 5812/10596) and the seed456 watcher first (so nothing could
relaunch B2), then remote stop script killed b2_pipeline.py (0 train_bitnet /
train_qwen / b2 left), captured state, bundled weights and results, downloaded
both, verified sha256 on both ends, terminated the session, confirmed 0 active
sessions / 0.00 CU/h, balance 441.44 CU.

State at stop: B1 9/9; B2 Stage A/B/C complete; Stage D seed123 COMPLETE
(epochs 47.0/51.0/48.0); seed456 epoch1 48.0 (step 700), epoch2 51.0
(step 1400; both 100 scored, 0 timeouts), interrupted during epoch 3 after
checkpoint-1400: checkpoint-1200/1300/1400 and checkpoint_epoch1/2 preserved,
metrics.json absent. qwen_4bit_seed42/123/456 never started; Stage E/F not run.
Phase-2 llama.cpp + TQ2_0 GGUF had been provisioned during seed456 (8.21) but
session termination wipes them; re-run tools/provision_llamacpp.sh after the
next resume.

Bundles (results/v2/_download/20261219/, both verified locally):
  all_weights.tgz  5,561,753,753 bytes  sha256 ca2c2961f53f835e49bac0b6569386278940244a7e7ac805f7356c3af3048869
  artifacts_d.tgz        176,488 bytes  sha256 bb690a6da4c288b8a731bb10d42cdaa268294267ccf95513f67c18ccdf144add

Tracked seed456 partial histories copied to
results/v2/b1_histories/bitnet_best_all_r32_1e-4_seed456/ (eval_history.json,
run_config.json; no metrics.json). Stop state also recorded in
results/v2/b1_running_curves.json -> stop_state.

Resume: tools/supervisor.py -> L4 wait -> provision -> restore artifacts +
weights (incl. seed456 checkpoint-1400 and checkpoint_epoch1/2, seed123 all) ->
B2 --stage all skips A/C, rewrites B, resumes seed456 from checkpoint-1400
(epoch 3 then eval; epochs 1-2 remain in eval_history), then qwen_4bit_seed42/
123/456, Stage E, Stage F. Re-provision llama.cpp before Phase-2.


### 8.23 Resume 2026-12-19 afternoon: seed456 checkpoint restored from stop bundle (E90)

Resumed 13:37; L4 allocated 13:44:30 after one capacity wait; provisioned
13:46; JSON artifacts restored 13:47 (233 files via scp after exec restore
failed as before); weight restore 13:53-14:07 restored all 10 mirrored runs;
B1 runner relaunched 14:07:40 (done 10/9); B2 launched 14:10:23.

E90 (caught 14:12, recovered by 14:25): B2's seed456 run started training from
step 0 instead of checkpoint-1400: "[resume] ignored incomplete checkpoint(s):
checkpoint-1400, checkpoint-1300, ...; no resumable checkpoint-* dir; starting
fresh". Two causes compounding: (1) local colab_runs/_weights had no
seed456 entry (evening weight mirror produced no "weights mirrored" lines
after 01:34, silently returning 0; ssh calls were timing out; remote_weights
tars ~3.5GB and can exceed its 120 s timeout); (2) artifact restore recreates
runs/**/*.json including checkpoint-N/{trainer_state,adapter_config,
tokenizer_config}.json, so JSON-only checkpoint-* directories exist on the
fresh runtime. latest_resumable_checkpoint correctly refused them (no
optimizer.pt), which made Stage D restart from zero (~3 h waste).

Fix: paused local supervisor and killed remote B2/trainer; extracted complete
checkpoint-1400 + checkpoint_epoch1/2 from the verified stop bundle
results/v2/_download/20261219/all_weights.tgz (794 MB tar) into local
_weights/bitnet_best_all_r32_1e-4_seed456 (so future restores include it);
pushed tar + tracked eval_history.json (epochs 1-2 preserved 48.0/51.0);
extracted in place (no deletions); relaunched B2 via remote_ops launch_b2;
verified "Resuming from: .../checkpoint-1400" and 1403/2100. Restarted
supervisor at 14:22:20; it adopted the running B2 at 14:25:11. Only ~20
steps (~2.5 min) of fresh epoch-1 training were discarded. Phase-2 llama.cpp
provisioning restarted at ~14:27 niced during seed456 training (pids
11940/11941, log /content/provision_llamacpp.log).


Guard for E90: tools/ingest_stop_weights.py extracts only bitnet_*/qwen_*
entries from a verified all_weights.tgz into results/v2/colab_runs/_weights
(in place, never deletes; tests in tests/test_ingest_stop_weights.py).
Run it after every stop-bundle download before the next resume, since the
background weight mirror can silently return 0 when ssh/tar exceeds its
bounded timeout on multi-GB checkpoints. Two tests added.


### 8.24 Stage D seed456 complete, qwen_4bit_seed42 started (2026-12-19 16:24)

bitnet_best_all_r32_1e-4_seed456 finished (tracked histories copied from
mirror 20261219_162053): epochs 48.0 / 51.0 / 57.0 (each 100 scored, 0
timeouts; eval_time 1062.8 / 1052.2 / 1202.1 s), final_train_loss 0.148854,
adapter 165.05 MB, peak 14.85 GB. Resume from checkpoint-1400 (restored from
stop bundle, E90) preserved epochs 1-2; metrics training_time_sec 6447.4 s
covers the resumed process only (epochs 1-2 were before the 01:00 stop).
Finalist BitNet curves now: seed42 [41,52,49], seed123 [47,51,48],
seed456 [48,51,57]; seed456 improves through epoch 3 (unlike seed42/123).

B2 moved to qwen_4bit_seed42 at ~16:24: run_config.json written (first
`train_qwen.py` hardware run): rank 4, attn-only, lr 2e-4, 3 epochs, effective
batch 8. Supervisor done=11/9 (counts metrics.json runs), healthy.


qwen_4bit_seed42 training verified live: pid 39203 running
`src/train_qwen.py --rank 4 --target_modules q_proj k_proj v_proj o_proj
--learning_rate 2e-4 --seed 42`; first checkpoint-100 saved; GPU 16.8 GB
VRAM at 100% util; ~5.5 s/it over 2100 steps (700/epoch, effective batch 8)
=> ~3.2 h training + ~15 min of 100-example epoch evals per Qwen seed.
That puts qwen_4bit_seed42 metrics around 19:40-20:00 and all three Qwen
seeds around 09:30-10:00 on Dec 20 if the rate holds (earlier 6-10 h total
Qwen estimate was optimistic; ~9-10 h measured-rate projection).


### 8.25 Stage D qwen_4bit_seed42 complete; qwen_4bit_seed123 training (2026-12-19 20:14)

qwen_4bit_seed42 finished (histories copied to
results/v2/b1_histories/qwen_4bit_seed42/): epochs 69.0 / 81.0 / 79.0 (100
scored each, 0 timeouts; eval_time 346.3 / 398.1 / 417.6 s — much faster
than BitNet's ~1100 s), final_train_loss 0.135872, final_val_loss NaN,
training_time_sec 13769.0 (3.82 h whole run), adapter 7.07 MB, peak 12.11 GB,
rank 4 attn-only lr 2e-4 seed 42. Epoch-3 eval writes ~57 min after the
20:14 watcher tick; B2 moved straight to qwen_4bit_seed123: run_config.json
present, live pid ~13050 MiB/23 GB, 100% GPU, ~4.1 s/it at 175/2100 (about
16 min in). Projection: seed123 ~4.1 s/it => ~2.4 h train + ~18 min evals
=> metrics ~23:00; then seed456 ~02:00, Stage E afterwards.


### 8.26 Stage D qwen_4bit_seed123 complete; qwen_4bit_seed456 next (2026-12-19 23:49)

qwen_4bit_seed123 finished (tracked histories copied to
results/v2/b1_histories/qwen_4bit_seed123/): epochs 76.0 / 81.0 / 82.0
(100 scored each, 0 timeouts; eval_time 393.8 / 424.4 / 392.2 s),
final_train_loss 0.135399, final_val_loss NaN, training_time_sec 13816.1
(3.84 h), adapter 7.07 MB, peak 12.11 GB. Qwen curves so far: seed42
[69,81,79], seed123 [76,81,82]. B2 proceeds to qwen_4bit_seed456 (last
finalist in Stage D), projected ~3.8 h + eval -> ~03:40 Dec 20, then Stage E.


qwen_4bit_seed456 confirmed running: train_qwen pid live, 15/2100 at ~6 s/it
(GPU 21.05 GB / 23 GB, 100% util) -> projected metrics ~03:15-03:40 Dec 20;
Stage E full-dev evals start immediately after. Watcher re-armed for
qwen_4bit_seed456/metrics.json.


### 8.27 Stop during Stage D qwen_4bit_seed456 epoch 2 (2026-12-20 01:46)

Stopped at the user's request ("lets stop for today"). Order: killed local
supervisor (pids 5160/6348) and watcher first; remote stop script killed
b2_pipeline.py / train_qwen.py (left 0 each), captured state, bundled weights
and results; downloaded both to results/v2/_download/20261220/, verified
sha256 on both ends, ran tools/ingest_stop_weights.py into local _weights
(E90 lesson: 14 runs / 545 entries incl. qwen456 checkpoint-800, complete
qwen42/123 and BitNet finalists), terminated the session (0 sessions, 0.00
CU/h, balance 408.78 CU), recorded stop_state in b1_running_curves.json.

State at stop: B1 9/9; Stage A/B/C complete. Stage D finalists:
bitnet seed123 COMPLETE 47/51/48; bitnet seed456 COMPLETE 48/51/57;
qwen_4bit_seed42 COMPLETE 69/81/79; qwen_4bit_seed123 COMPLETE 76/81/82;
qwen_4bit_seed456 INTERRUPTED in epoch 2: epoch1 = 75.0 (100 scored, 0
timeouts), resumed FROM checkpoint-1400-fixed run; checkpoints 600/700/800 +
checkpoint_epoch1 preserved, no metrics.json. Stage E/F never started;
Phase-2 llama.cpp/GGUF provisioned during training but wiped by termination.

Bundles (verified local hashes):
  all_weights.tgz  4,902,604,555 bytes  sha256 f4cf2b6b1b875026ecd61af18d35f8cd1d72f51a0bea338b4f00346fe1186020
  artifacts_d.tgz        290,644 bytes  sha256 b5e5d9b3d2b22b06750916f26059f73c8ed148b98816d8081bec7791438f8e84

Tracked partial histories copied to results/v2/b1_histories/qwen_4bit_seed456/
(eval_history.json epoch1 75.0, run_config.json; no metrics.json).

Resume: tools/supervisor.py -> L4 alloc -> provision -> restore artifacts
(JSON) -> restore_weights now finds all 14 runs in local _weights (E90
ingest done) -> B2 skips A/C, skips seed123/456/qwen42/qwen123, resumes
qwen_4bit_seed456 from checkpoint-800 (epoch 2/3 + evals; epoch1 in
eval_history), then Stage E (6 full-dev evals), Stage F, Phase-2 (re-run
tools/provision_llamacpp.sh), Phase-3, Tables 4-6/§4.5/Abstract.


### 8.28 Phase-2 escape-path tooling implemented (E91, 2026-12-20 afternoon)

While the L4 was reallocating, implemented the A1-A4 tooling discussed
after the stop:
- src/escape_paths.py: deterministic seed-42 300-example dev subset builder
  + manifest/SHA-256; A1 exact-collapse proof (per-layer gamma=mean|W|,
  base_s vs merge_and_requantize; changed_entries==0 => exact); subset EX
  scorer from full-dev zero-shot per-example results; symmetric per-tensor
  fake quantization (int8/int4) + adapter-pair recon stats with byte sizes;
  A2 BF16 merge (PEFT merge_and_unload save); CLI subcommands subset/a1/
  a2-merge/a4-recon.
- src/evaluate_spider.py: new optional --eval_jsonl/--eval_split_label,
  --base_model_dir (load merged BF16 dir for A2), --adapter_quant_bits
  (fake-quantize LoRA A/B after load for A4); summary records all three.
  Default paths unchanged (full-dev/selection behaviour untouched).
- notebooks/phase2_runner.py: new `escape` stage (also part of --stage all):
  builds subset, runs A1 proof + zero-shot subset score, A2 merge+300-eval,
  A4 int8/int4 recon+300-eval, records A3 unavailable unless a verified
  escape_a3_runtime_lora.json exists, writes results/escape_paths.json;
  idempotent and adds failures to FAILED.
- tools/make_paper_tables.py: Table 9 (deployment escape paths A1-A4 with
  subset EX, delta vs finalist, bytes, e2e ms/ex, peak mem, TQ2_0 eligible,
  notes) + PROVENANCE updated (n=300 subset seed 42; llama.cpp CPU no NVML).
- Tests: tests/test_escape_paths.py (5), TestEscapeStage (3),
  TestEscapePathsTable (2); full suite passes (see count above).
Still to do when GPU is idle: A3 feasibility probe (convert_lora_to_gguf.py
--outfile + llama-cli --lora), push updated files to runtime, run
phase2_runner --stage escape, then fill §4.3/§4.5/Abstract and regenerate
tables. New files are not yet on the runtime until pushed.


### 8.29 Resume 2026-12-20 afternoon (13:47-14:36)

L4 allocated 13:47:12 after one capacity wait; provisioned 13:49; JSON
artifacts restored 13:50 (300 files); restore_weights restored ALL 14 runs
13:54-14:18 (E90 fix: local _weights complete, incl.
qwen_4bit_seed456/checkpoint-800 and epoch1); B1 relaunched 14:19:04; B2
launched 14:31:54; verified "Resuming from:
/content/runs/qwen_4bit_seed456/checkpoint-800" (818/2100 at 14:35, epoch1
75.0 preserved). Stage D finalist 5/5 resumes epochs 2-3; ETA metrics
~16:30, then Stage E (6 full-dev evals) and Stage F automatically.

Pushed updated Phase-2 code to /content/bitnet_v2 and verified sha256 on
both ends: src/escape_paths.py, src/evaluate_spider.py,
notebooks/phase2_runner.py, tools/make_paper_tables.py (E91 tooling now on
runtime). Started tools/provision_llamacpp.sh niced detached (pid 13815)
during training to rebuild llama.cpp + TQ2_0 GGUF (wiped by stop) for
Phase-2/A3 feasibility; test count 340.


### 8.30 A3 runtime-LoRA feasibility verified; escape-path evaluator (E92)

Provisioning finished 14:45 (llama-cli 6.75 MB; TQ2_0 GGUF 1,203,563,616
bytes; smoke exit). A3 conversion probe with the B2 winner adapter
(bitnet_r32_all_lr1e4/checkpoint_epoch3):
- `convert_lora_to_gguf.py --base <HF cache bf16 snapshot> --outfile
  /tmp/r32_lora.gguf --outtype bf16` first FAILED: AttributeError
  'LoraTorchTensor' object has no attribute 'float' in
  conversion/bitnet.py::weight_quant (BitNet.modify_tensors tries to
  ternary-quantize LoRA tensors).
- One-line compatibility patch (skip weight_quant when
  type(data_torch).__name__ == 'LoraTorchTensor') makes conversion succeed:
  /tmp/r32_lora.gguf = 86,536,992 bytes (420 tensors, 86.5 MB). Patch is
  captured idempotently in tools/patch_qvac_lora_bitnet.py and inlined in
  tools/provision_llamacpp.sh for future provisions.
- `llama-cli --help` supports `--lora FNAME`. Smoke with
  `-m bitnet.tq2_0.gguf --lora /tmp/r32_lora.gguf` generated "Paris"
  coherently (Prompt 22.7 t/s, Generation 10.2 t/s, CPU 2 threads). So A3
  is feasible on this build with the patch (must disclose patch in paper).
- Greedy decoding requires `--temp 0 --seed 42` (llama-cli default sampling
  is non-deterministic); generation parsing handles llama-cli's middle
  truncated prompt echo ("... (truncated)\n") and trailing stats.
- Implemented A3 evaluator: src/escape_paths.py `a3-eval` subcommand +
  parse_llamacpp_generation (tests), benchmark_engines `--lora` option
  (tests), phase2_runner `_try_a3` automatic conversion/eval/benchmark ->
  results/escape_a3_runtime_lora.json (stage escape uses it when present).
  Full 300-example A3 EX + 200-prompt benchmark run at Phase-2 when GPU
  idle (CPU path ~1.5-2.5 h). Table 9 renders A3 row; Table 6 will include
  benchmark_llamacpp_bitnet_lora.json separately from base.
- NOTE: A3 greedy output on sample 0 looked repetitive; accuracy is an
  empirical question for the full subset run, not assumed.


### 8.31 Stage D complete: qwen_4bit_seed456 finished; Stage E starts (2026-12-20 17:16)

qwen_4bit_seed456 finished (tracked histories copied from mirror
20261220_171422): epochs 75.0 / 82.0 / 79.0 (100 scored each, 0 timeouts;
eval_time 396.6 / 412.9 / 406.5 s), final_train_loss 0.087016,
training_time_sec 8818.4 (resumed segment from checkpoint-800; excludes the
pre-stop epoch-1 prefix), adapter 7.07 MB, peak 12.11 GB. Qwen finalist curves:
seed42 [69,81,79], seed123 [76,81,82], seed456 [75,82,79]; BitNet seed42
[41,52,49], seed123 [47,51,48], seed456 [48,51,57]. All five Stage D
finalists are complete; B2 proceeds to Stage E full-dev evaluations
(3 BitNet ~2.6 h each + 3 Qwen ~0.8 h each = ~10-11 GPU-h), then Stage F
(seed_aggregate.json + stats_pair_best_qwen.json).


### 8.32 Stage E first finalist: BitNet r32/all seed42 full-dev (2026-12-20 20:55)

First full-dev result: bitnet_r32_all_lr1e4 (checkpoint_epoch3, seed 42) on
Spider dev n=1034 -> EX 35.49% (367/1034), EM 22.82% (236/1034),
ex_timeouts=0, db_missing=0, peak 5.17 GB, eval_time_sec 13495.9 (3.75 h;
slower than the 2.58 h zero-shot full-dev eval). Gain over zero-shot BitNet
base (20.6% EX) = +14.9 pp. ETA revised: 2 remaining BitNet full-dev evals
(~3.75 h each) then 3 Qwen (~0.8-1 h each) -> Stage E completes ~07:00 Dec 21,
Stage F immediately after (~07:10-07:30). Summary copied to
results/v2/b2/bitnet_r32_all_lr1e4/.


### 8.33 Stop during Stage E after 2/6 full-dev evals (2026-12-21 01:05)

Stopped at the user's request. Local supervisor + watchers killed first; remote
b2_pipeline/evaluate_spider/train_* stopped (0 left). Stage E state at stop:
2/6 complete - bitnet_r32_all_lr1e4 (seed42, checkpoint_epoch3): EX 35.49
(367/1034), EM 22.82 (236/1034), timeouts 0, db_missing 0, eval_time 13495.9s;
bitnet_best_all_r32_1e-4_seed123 (seed123, checkpoint_epoch2): EX 35.11
(363/1034), EM 22.73 (235/1034), timeouts 0, db_missing 0, eval_time 12524.5s.
Remaining: BitNet seed456 + Qwen seeds 42/123/456 full-dev evals, then Stage F;
Phase-2/3 not run. Summaries + per-example results copied to results/v2/b2/.

First stop-script attempt died mid-tar (weights tar stalled at 3.7GB; a stale
gzip kept writing after the relaunch truncated the file). Recovered by killing
the stuck gzip PIDs and re-bundling cleanly to /tmp/all_weights_clean.tgz and
/tmp/artifacts_clean.tgz; downloaded to results/v2/_download/20261221/ and
verified sha256 on both ends:
  all_weights.tgz  3,714,814,955 bytes  sha256 d3fd3e8ca5a050fcc6fdfc58a5bed888220f1e250e01008c1c6c48834b30fe3b
  artifacts_d.tgz        274,303 bytes  sha256 e393c4bae1c8562fb412699a5b4e6a90218a29fc0a3e2daf60fff1dd4c478e4c
Ingested into local _weights (14 runs, 491 entries). Session terminated:
0 sessions, 0.00 CU/h, balance 377.86 CU. Repo: results/ now gitignored and
untracked; history rewritten to drop old large results blobs (new main
b8a504d, pushed to origin) with results summary in README; local results
files (42,959) remain on disk.


### 8.34 P0 fixes from improvement review (E93, 2026-12-21 afternoon)

- P0-3: Tables 1-3 now show dual columns: B1 curve best EX (selection basis)
  and standalone Stage-A re-eval EX; r16-vs-r32 harness sensitivity stated in
  text (r32 wins curve 52 vs 50; r16 wins re-eval 55 vs 49; both exact epoch-3
  adapters). Paper arithmetic/wording fixed (2 pp = 2 examples; lower-bound
  claim removed; r4/r8 dagger note clarified).
- P0-8: paper §3.1 clarifies "matched" Qwen baseline = same data/decoding/
  stats while BitNet got the sweep-selected recipe (tuning asymmetry favours
  BitNet); timeout wording aligned with code; test count 348; §4.1 status row
  updated (Stage E 2/6 complete, escape paths E91/E92 pending); added draft
  Conclusion and References sections; §4.5 range convention fixed (all-epoch
  41-57 vs 69-82, best-epoch 51-57 vs 79-82).
- P0-4: paper no longer claims A1 "exact by construction"; A1 exactness is
  pending the finalist flip-count artifact (a1_exact_collapse).
- P0-9: Phase-3 design fixed before running: seed-42 grid configs are selected
  on the task VALIDATION split (task_splits/<task>/spider_val.jsonl, seed-42
  100-example subset, phase3_val_metrics.json); winner_configs reads val
  metrics only; test split (seed-42 200-example subset) is scored only for
  val-selected winner configs across seeds 42/123/456; new CLI stages
  eval-val / eval-test, --stage all orders data->train->eval-val->winners->
  eval-test. Tests updated (TestSplitDiscipline).
- P0-2: src/stats.py paired_bootstrap now emits 95% CI; hierarchical all-seed
  bootstrap + all_seed_stats + tools/all_seed_stats.py added.
- P0-5/6/7: llama.cpp benchmark greedy (--temp 0 --seed 42) + fixed-length
  caveat; A3 per-example timeout/rc handling; Table 6 CPU memory n/a; Table 9
  A3/A4 measurement caveats. Tests: 351+ passing (see final count).


### 8.35 Dependency-free figures added (E94, 2026-12-21)

tools/make_figures.py emits pure-SVG figures from local artifacts (no
matplotlib in the venv): docs/figures/fig1_b1_rank_curves.svg (+ _modules,
_lr panels), fig2_finalist_curves.svg (6 finalist seed curves, r32 epoch-2
gap visible), fig3_adapter_gap.svg (210 per-layer margins vs collapse
threshold). Test in tests/test_make_figures.py. Figures are tracked; source
artifacts stay local under results/v2/.


### 8.36 Consistency checker (E95, 2026-12-21)

tools/check_paper_consistency.py validates: Stage E summaries (n=1034, 0
timeouts/missing DBs, checkpoint basename equals eval_history best epoch),
seed_aggregate mean/std vs recomputed summary values, stats_pairs_all has 3
seeds + CIs, and (--strict) no PENDING in docs/tables. Test added; current
local artifacts pass (rc=0).


### 8.37 Per-example analysis pack (E96, 2026-12-21)

tools/analyze_results.py computes from full-dev per-example results (as they
become available): paired gain over zero-shot (both/finalist-only/base-only),
seed stability and oracle any-seed EX, structural SQL strata (JOIN, GROUP BY,
ORDER BY, HAVING, set ops, subquery) and heuristic difficulty breakdown; writes
results/v2/b2/analysis_summary.json + docs/tables/analysis_summary.md. Partial
run on BitNet seeds 42/123: gain +14.89/+14.51 pp over zero-shot; seed42
strata: JOIN 17.0% (n=412), GROUP BY 37.5% (n=277), ORDER BY 43.1% (n=241),
HAVING 29.1% (n=79), set-op 9.8% (n=82), subquery 14.5% (n=83). Test added.


### 8.38 A1 flip count for the r32 finalist: NOT bit-exact (E97, 2026-12-21)

Ran escape_paths.py a1 on bitnet_r32_all_lr1e4/checkpoint_epoch3 against the
cached BF16 base (nice 19) before Phase-2: 210 layers, 2,084,044,800 entries,
60,858,422 changed entries (2.92%), 0 layers equal to base (every layer has
some changed entry), max|dW| 0.168, exact_collapse=false. The r4 analytic
result (all margins <1, 210/210 layers collapse) does NOT extend to the
stronger r32 adapter. A1 therefore requires empirical evaluation of the
merged model, implemented as escape_paths.py `a1-merge` (materialize merged
ternary-grid weights in a BF16 dir) + evaluate_spider subset300 in
phase2_runner stage_escape (auto-runs when exact_collapse is false). Paper
4.3/4.5/Limitations and README updated to state the measured flip count and
pending A1 empirical result. Updated escape_paths.py/phase2_runner.py/
make_paper_tables.py pushed to runtime.


### 8.39 Stage E BitNet finalists complete: seed456 full-dev (2026-12-21 18:54)

bitnet_best_all_r32_1e-4_seed456 full-dev (checkpoint_epoch3): EX 34.82%
(360/1034), EM 22.15% (229/1034), 0 timeouts, 0 db_missing, eval_time
12818.2s, peak 5.17 GB. All three BitNet finalists: seed42 35.49/22.82,
seed123 35.11/22.73, seed456 34.82/22.15 -> mean EX 35.14, sd 0.34 (very
stable across seeds); improvement over 20.6% zero-shot base ~+14.5 pp.
Qwen_4bit_seed42 full-dev started on checkpoint_epoch2 (best epoch of
69/81/79). Summary + per-example results copied locally; consistency checker
passes for the three BitNet rows. Watcher for Qwen seed42 / B2 completion
armed.


### 8.40 Stage E Qwen seed42 full-dev (2026-12-21 20:14)

qwen_4bit_seed42 full-dev (checkpoint_epoch2): EX 63.44% (656/1034), EM 41.10%
(425/1034), 0 timeouts, 0 db_missing, eval_time 4168.7s (1.16h), peak 2.27 GB.
Stage E 4/6 complete. Qwen leads BitNet by ~28 pp full-dev (63.44 vs BitNet
mean 35.14), matching the zero-shot base gap (51.74 vs 20.6) and selection
curves. Watcher armed for qwen_4bit_seed123 summary / B2 completion.


### 8.41 Stage E Qwen seed123 full-dev (2026-12-21 21:14)

qwen_4bit_seed123 full-dev (checkpoint_epoch3): EX 65.96% (682/1034), EM 41.97%
(434/1034), 0 timeouts, 0 db_missing, eval_time 4301.0s (1.19h), peak 2.27 GB.
Stage E 5/6. Qwen seed456 full-dev started on checkpoint_epoch2 (ETA ~22:35),
then Stage F. Consistency checker passes for all 5 available rows.


### 8.42 B2 COMPLETE: Stage E/F final results (2026-12-21 22:33)

Stage E 6/6 full-dev evals complete (n=1034, 0 timeouts, 0 db_missing):
BitNet r32/all seeds 42/123/456 = 35.49/35.11/34.82% EX (367/363/360),
EM 22.82/22.73/22.15; Qwen2.5-3B NF4 seeds 42/123/456 = 63.44/65.96/63.93% EX
(656/682/661), EM 41.10/41.97/42.75. Checkpoints: BitNet ep3/ep2/ep3, Qwen
ep2/ep3/ep2. Aggregate: BitNet EX 35.14 +/- 0.34 (EM 22.57 +/- 0.36); Qwen EX
64.44 +/- 1.34 (EM 41.94 +/- 0.83). Gains over zero-shot: BitNet +14.5 pp
(20.60), Qwen +12.7 pp (51.74).

Stage F wrote seed_aggregate.json and stats_pair_best_qwen.json. BUG found in
the Stage-F pair artifact: it compared bitnet seed123 (a) vs qwen seed42 (b)
because bitnet_r32_all_lr1e4/eval_results_dev.json was absent on the fresh
runtime (only its summary had been restored; seed123 per-example had been
pushed), so first_result() skipped seed42. Preserved original as
stats_pair_stagef_seed123.json and regenerated stats_pair_best_qwen.json with
the intended seed42 pair via tools/all_seed_stats.py --pair_out:
- seed42 pair: delta -27.95 pp (95% CI [-31.24, -24.66]), bootstrap p<1e-4,
  randomization p<1e-4.
- all-seed hierarchical bootstrap (3 pairs): delta -29.30 pp (95% CI
  [-32.11, -26.43], p<1e-4); per-seed -27.95/-30.85/-29.11; BitNet-only rows
  45/38/43 vs Qwen-only 334/357/344; per-seed randomization p all <1e-4.
- oracle any-of-3-seeds EX: BitNet 42.84%, Qwen 73.98%.
All 6 eval_results_dev.json now local. Table 4/5 generated; analysis_summary
updated; consistency checker passes; paper abstract/4.1/4.5/4.6/conclusion and
README updated. Phase-2 provisioning started 22:34 (llama.cpp building).


### 8.43 Phase-2 launched; ARGS env leak and orphan eval cleanup (E98, 2026-12-21)

After B2 DONE stage=all, the b2_pipeline process lingered (python shutdown)
and an orphan evaluate_spider (PID 126901) kept using 2.6 GB GPU; killed after
verifying qwen456 summary/results complete. Phase-2 provisioning finished
17:13 UTC; orphan killed, GPU 0 MiB/0%. First detached phase2_runner launch
printed only PLAN and exited: the Colab kernel still exported
ARGS="--stage plan" from the earlier preflight `colab exec --env`, and
phase2_runner honours ARGS over argv. Relaunched with ARGS removed from env
(Popen env copy minus ARGS); verified phase2_runner + benchmark_engines load
BitNet HF (5.00 GB) and start the 200-prompt hf_eager_bitnet benchmark.
Stage-F note: stats_pair_best_qwen.json originally compared bitnet seed123
vs qwen seed42 (seed42 per-example missing on fresh runtime); corrected via
tools/all_seed_stats.py --pair_out; all 6 per-example files now on both ends.


### 8.44 Phase-2 progress + hf_compile double-compile fix (E99, 2026-12-21 18:17 UTC)

Phase-2 live progress: hf_eager_bitnet 31.3 min -> benchmark_hf_eager_bitnet.json;
hf_compile_bitnet FAILED in 0.2 min: load_model(engine="compile") already
returned an OptimizedModule and run_hf_path compiled it a second time ->
AttributeError: 'function' object has no attribute 'generate'. Fixed
benchmark_engines main to load eager and let run_hf_path compile once
(E99); rerun only missing compile artifact via phase2_runner --stage engines
after the current run finishes. hf_eager_qwen 13.8 min -> artifact;
llamacpp_bitnet base benchmark running (~203 prompts, CPU, started 18:02 UTC).


### 8.45 Stop during Phase-2 (2026-12-22 00:56 local)

Stopped at user request. Local supervisor already off (kept off during Phase-2
to avoid relaunching B2); local watchers killed. Remote Phase-2 stopped:
phase2_runner, benchmark_engines, llama-cli and any eval/escape processes
killed (stop log left counts 0). GPU idle; session terminated: 0 sessions,
0.00 CU/h, balance 349.26 CU.

State: B2 COMPLETE (Stage E 6/6; Stage F stats; BitNet 35.14+/-0.34% EX vs
Qwen 64.44+/-1.34% EX; all-seed delta -29.30 pp CI [-32.11,-26.43] p<1e-4;
Tables 4-5/README/paper updated and pushed to 8313bf2..b88596d).
Phase-2 partial: benchmark_hf_eager_bitnet.json (31.3 min) and
benchmark_hf_eager_qwen_4bit.json (13.8 min) completed and saved;
hf_compile_bitnet failed at 18:02 UTC due double torch.compile (fixed E99:
benchmark_engines loads eager, run_hf_path compiles once; pushed b88596d);
llamacpp_bitnet base benchmark was ~70 min into its 200-prompt CPU run when
killed (no artifact); adapter_gap r32 and escape paths A1-A4 not yet run.
escape_a1.json proof exists (exact_collapse false; r32 changed_entries
60,858,422 / 2,084,044,800 = 2.92%). Phase-3 not run.

Bundles (verified sha256 both ends, results/v2/_download/20261222/):
  all_weights.tgz  3,660,223,532 B  sha256 4ae6ce958d2394daca12e51dc3d59688c0a898d4a2659136591208313ce5eec2
  artifacts_d.tgz        443,521 B  sha256 012ca4c866d5116d21f13113ccc83a5b96c4c99b9e624bdfb164b05e17c3daee
Ingested weights into local _weights (14 runs, 466 entries). Copied partial
Phase-2 artifacts into results/v2/ (benchmark_hf_eager_bitnet.json,
benchmark_hf_eager_qwen_4bit.json, phase2.log, escape_a1.json). README status
and local stop_state updated. Resume: start supervisor (L4; restore weights/
JSON; skips B1/B2) or directly push code + rerun phase2_runner --stage all
(skips eager benchmark JSONs, reruns compile with E99 fix, llamacpp base,
gap, escape); re-provision llama.cpp after session termination; then Phase-3.


### 8.46 L4 capacity outage stopped work 2026-12-22 23:00

After the 00:56 stop, Phase-2 resume was blocked all day by Colab L4 capacity:
27 allocation attempts (22 in the 3-min loop 15:45-17:43; backoff loop 30/60
min) all returned HTTP 503. Per user instruction, one final attempt ran at
22:35 and the allocator stopped at 23:00 without a GPU
(results/v2/alloc_status.txt: STOPPED_NO_GPU at 23:00; no L4 allocated;
resume tomorrow). Zero sessions, 0.00 CU/h, balance 348.96 CU; no local
workers. All Phase-2 inputs staged locally (zip, needed_adapters.tgz, two
eager benchmark JSONs + escape_a1.json); repo clean at 495b05f.


### 8.47 Web-allocated L4 adopted into CLI; Phase-2 restarted (E101, 2026-12-24 13:16)

L4 CLI allocation stayed HTTP 503 on Dec 24 (plus all Dec 22 attempts); T4
allocated in 4s and CPU in 3s. Web search (google-colab-cli issues #282/#273)
confirmed a known bug: POST /tun/m/assign returns 503 for L4/A100/G4 while
the Colab web UI allocates fine on the same account. Workaround implemented:
tools/adopt_web_session.py uses colab_cli's Client.list_assignments() (server
`runtimeProxyInfo` token/url/expiry) and writes the server assignment into
~/.config/colab-cli/sessions.json as session `bitnet`. After the user opened
an L4 in the Colab web UI (assignment gpu-l4-s-ass1c0-14hrgannibn4s), the
adoption succeeded and `colab exec -s bitnet` verified an NVIDIA L4 23034 MiB
fresh runtime (hostname 1d495e720d1b, 236 GB free). Allocator loop killed.
Setup runtime completed 07:53 UTC; adapters tarball extracted to /content/runs
(bitnet_r32_all_lr1e4/checkpoint_epoch3, qwen_4bit_seed42/checkpoint_epoch2);
partial artifacts (2 eager benchmarks, escape_a1.json, seed42 per-example)
pushed to /content/results; provision_llamacpp.sh launched niced (PID 4105).
Run with system Python (C:\Python313\python.exe) because colab_cli is not in
the .venv. Keep the web tab open/minimized while using the adopted runtime.


### 8.48 Dec 24 Phase-2 running on web-adopted L4; Phase-3 label parser fixed (E102)

Phase-2 resumed at 08:09 UTC on the adopted L4 and ran the fixed
hf_compile_bitnet benchmark (E99) to completion: 200 examples, TTFT 160.55 ms,
prefill 1697.31 tok/s, decode 6.47 tok/s, e2e 9013.19 ms, peak VRAM 4.96 GB,
energy 101188.87 J (0.1134 tok/J). At 14:16 local it moved to the
llamacpp_bitnet base benchmark (CPU TQ2_0, 200 prompts, no per-prompt logs).
A detached watcher (not shell-attached, survives harness restarts) polls every
8 min, backs up small phase-2 artifacts locally, and retries transient
`colab exec` timeouts. Zero-shot BitNet per-example results were also staged
under /content/results/b2/zero_shot_bitnet/ for the A1 exact-collapse path.

E102: phase3_runner.parse_run_label split labels on "_" and returned None for
qwen_4bit runs (e.g. extraction_qwen_4bit_r4_attn_seed42, 6 parts). That would
have dropped all Qwen rows from winner_configs (model=None) and skipped Qwen
from eval-test via _run_matches_winner. Replaced with an anchored regex that
captures the model name with underscores; added regression tests (parse qwen
label + Qwen winner match). Phase-3 task datasets were pre-built locally under
results/v2/phase3_data_staging (5000/1000 extraction, 5000/1000 classification,
77 labels) to avoid remote download/CPU during benchmark timing.

Table 9 fix: A3 CPU path now renders peak memory as n/a (CPU) instead of
PENDING, and the caption says A1 is exact only when exact_collapse is true
(otherwise notes the r32 finalist is not bit-exact and shows the empirical
merged row). Test suite 358 passing; paper test count updated.


### 8.49 Phase-3 spec gaps closed (E103, 2026-12-24 14:47)

Before Phase-3 launched, audited phase3_runner against spec section 9:
- Spec 9.4 requires zero-shot base BitNet + Qwen 4-bit evals on the same task
  prompts for the adaptation-delta table. Added `stage_zero_shot` (CLI
  `--stage zero-shot`, included in `--stage all` after eval-test): evaluates
  base models with no adapters on the seed-42 200-example task test subsets,
  writes `phase3_zero_shot_{task}_{model}.json`, per-example results, and
  `phase3_zero_shot.json`; never used for selection. Uses `/content/bitnet_bf16`
  when present to avoid re-downloading the BitNet base.
- Spec 9.3 requires generation stopping at first `}`/newline/`###`
  (extraction) or newline (classification), with strict parsing. Added
  `_make_stop_criteria` and task budgets (320/32 max new tokens) to `_generate`.
- Spec 11 requires per-example predictions archived for every eval. Both
  `stage_eval` and `stage_zero_shot` now write `*_results.json` next to each
  summary (gold, prediction, raw generation, parse_ok) so failure-mode
  analysis and paired tests need no re-run.
Added 4 regression tests (task scoring extraction/classification, task budget +
stop criteria, zero-shot writer). Full suite 362 passing; paper test count
updated. Changes are local/committed; push phase3_runner.py + staged task data
to the runtime once the CPU llama.cpp benchmark finishes to avoid timing noise.


### 8.50 Phase-3 reporting tool (E104, 2026-12-24 14:51)

Added tools/phase3_report.py to generate Table 10 (multi-task transfer:
val-selected winner per task/model, test mean/sd over seeds 42/123/456,
zero-shot task baseline, adaptation delta) and Table 11 (extraction failure
modes: JSON parse failure / type error / span-boundary error / other, from
archived per-example records) into docs/tables/. It validates selection from
phase3_val_metrics.json and renders PENDING when artifacts are absent; 5
synthetic tests added. Full suite 367 passing; paper test count updated.

Follow-up to E103: classification parsing now derives the full 77-label schema from the prompt (not only labels present in the test subset), so a valid predicted label is recorded accurately in per-example archives; accuracy semantics unchanged. Added regression test; suite 368 passing.


### 8.51 Escape-path representation bugs found and fixed before re-run (E105, 2026-12-24 18:05)

While Phase-2 ran on the web-adopted L4, A1 empirical eval completed with
0/300 EX and every output collapsed to a repeated comma string. Root cause:
BitNet HF config uses `quantization_config: bitnet online / AutoBitLinear`;
forward runs WeightQuant(gamma=mean|W|, round(W/gamma))*gamma. a1_merge_bf16
saved merged_s*gamma directly; online WeightQuant then recomputed
gamma'=mean|merged_s|*gamma = nonzero_fraction*gamma and shrank effective
weights by the nonzero fraction, collapsing generation. This was a harness
representation bug, not the A1 result. Fix in src/escape_paths.py: scale the
latent tensor by gamma/mean|merged_s| so online WeightQuant reconstructs
exactly gamma*merged_s (regression test simulates WeightQuant). The bad v1
artifacts (/content/merged_a1_best, /content/results/escape_a1_eval,
escape_a1_merge.json) are kept untouched for provenance; v2 paths are used.

Same review found A2 was also invalid: merge_bf16_adapter saved a config that
still carried `quantization_config: bitnet online`, so evaluate_spider loaded
it as AutoBitLinear ternary online instead of dense BF16; it also merged the
LoRA delta into full-precision latent base weights rather than the dequantized
ternary base. Fix: load dense BitNet with quantization_config cleared,
reconstruct W_q = gamma*round(W/gamma) for the 210 projection matrices
(gamma per tensor), attach/merge the PEFT adapter in BF16, save with
quantization_config removed from config.json. v2 merged dirs
(/content/merged_a1_best_v2, /content/merged_bf16_best_v2) + v2 metadata are
used; phase2_runner --stage all will skip completed engines/gap and run the
escape stage from A1 onward correctly.

The invalid A2 eval was stopped at ~30/300 (~18:00) to avoid wasting ~2 h;
all completed engine benchmarks, gap, A1 proof and local artifacts remain.
A4 (fake-quantized adapter on online ternary base + runtime LoRA) and A3
(llama.cpp TQ2_0 + LoRA GGUF) representations are unchanged and valid.

E105 validation (18:10): corrected merges ran clean on the runtime.
A1_RC=0 with changed_entries 60,858,422 and materialization field recorded;
A1 config intentionally keeps quantization_config (online forward) so the
scaled latent weights reconstruct gamma*merged_s. A2_RC=0 with 210 ternary
base projections reconstructed, merged_bytes 4,842,891,001, and
/config.json quantization_config absent (verified). Invalid v1 A2 eval was
stopped at ~30-40/300. Phase2 relaunched (`--stage all`, PID 109803) at 18:09
on the corrected v2 paths; watcher restarted (detached, deadline +30h).
Table 6 CPU energy cells now render n/a (CPU) instead of PENDING; tests 370.


### 8.52 A1/A2/A4 measured; A3 TQ2_0 runtime path degrades (E106, 2026-12-24 23:35)

Corrected escape artifacts now measured on the 300-example subset (manifest
seed 42; finalist reference 107/300 = 35.67% EX, EM 23.0%):
- A1 latent merge + requant (fixed v2 representation): 0/300 EX, EM 0.
  Weight-level probe confirms effective gamma*merged_s (max diff 0.00123 vs
  gamma=1.219, BF16 rounding); all 300 generations still repeat commas to 256
  tokens. This is genuine catastrophic collapse from the 60.86M ternary-symbol
  flips (2.92%). The fixed-gamma ternary-grid merge variant has 0 flips by the
  margin<1 proof and equals zero-shot base on the subset: 56/300 = 18.67% EX,
  14/300 = 4.67% EM.
- A2 dense BF16 (quantization_config removed): 110/300 = 36.67% EX,
  66/300 = 22.0% EM, 15.5 min eval, peak 4.98 GB. Adaptation survives (+1.0 pp
  vs finalist runtime LoRA on the subset), ternary eligibility lost.
- A4 adapter int8 and int4: both 105/300 = 35.0% EX, 70/300 = 23.33% EM,
  4051.3s / 3988.8s, peak 5.17 GB. Adapter relative error 0.755% (int8) and
  13.69% (int4); quantized bytes 43.25 MB / 21.63 MB. Adaptation is robust to
  int4 fake quantization.
- A3 runtime LoRA on TQ2_0: partial run reached 80/300 with 1/80 = 1.25% EX
  before being stopped for diagnosis. Diagnostics: adapter GGUF metadata and
  tensors are correct (420 tensors, adapter.lora.alpha 64, rank 32 inferred
  from shapes, lora_a values match HF A bit-for-bit within BF16); base TQ2_0
  weights match HF online ternary W_q (100% sign agreement, max diff <0.001).
  LoRA is applied but llama.cpp greedy generation diverges from HF: prompt 0
  starts with exact gold SELECT then repeats WHERE... instead of emitting ';'
  (HF finalist emits SELECT count(*) FROM singer;); user-scale 0.5 gives
  coherent wrong SQL, 0.25 base-like, 2.0 numeric loop. 10-example smoke:
  base 0/10, lora 0/10, outputs repetitive/generic. This is a measured
  property of this llama.cpp TQ2_0 runtime path (BitNet graph lacks HF's
  8-bit ActQuant and/or greedy degenerates), not a parser/conversion scaling
  bug. A3 eval was killed mid-run and Phase-2 relaunched to complete all 300
  + the 200-prompt LoRA benchmark for an honest Table 6/9 report. a3_eval_subset
  now passes stdin=DEVNULL explicitly and records max_new_tokens/ctx/threads/
  decoding provenance. Tests: escape_paths+phase2_runner 31 passing.


### 8.53 Stop during Phase-2 on 2026-12-25 00:15 local (E107)

Stopped at user request ("lets stop for today"). Local workers killed first
(watchers/allocator already gone; local left 0). Remote stop started
18:43:20Z, stop log 18:43:37Z: phase2_runner, phase3_runner, benchmark_engines,
llama-cli, escape_paths, evaluate_spider, adapter_gap, trainers all killed;
left counts 0 for every pattern. GPU idle; session terminated via
`colab stop -s bitnet`: no active sessions, 0.00 CU/h, Active assignments 0,
balance 170.11 CU. Stop artifacts/log local under
results/v2/_download/20261225/ and stop_state_20261225.json (and
b1_running_curves.json stop_state updated).

Bundles verified sha256 on both ends:
  all_weights_20261225.tgz  169,583,155 B  sha256 be1ee5187b19528a92318cacedaa94677b1826179fb344f66becd33445215eb2
  artifacts_20261225.tgz        224,377 B  sha256 5a617e095ec1d06d5535b5ff9b6d7a0c2a8432964b736fbde461b03413fbfaf3
Weights ingested into local _weights: 2 runs / 16 entries (existing 14-run
Dec22 _weights retained). Artifacts tar (31 entries) extracted to
results/v2/_download/20261225/artifacts_extracted; root json/log files and
escape_* dirs copied into results/v2/ (matching local copies overwritten;
remote b2 not overwritten). A1/A2/A4 summaries, v2 merge JSONs, engine
benchmarks, r32 adapter_gap and phase2.log are now local/authoritative.

State at stop:
- B1/B2 COMPLETE as before (BitNet 35.14+/-0.34% EX, Qwen 64.44+/-1.34% EX;
  all-seed delta -29.30 pp CI [-32.11,-26.43], p<1e-4).
- Phase-2 engine benchmarks all 4 complete: hf_eager_bitnet, hf_compile_bitnet
  (E99 fixed), hf_eager_qwen_4bit, llamacpp_bitnet base. r32 adapter-gap
  complete (210/210 layers collapse, gamma 2.1729, margins 0.0095-0.1469,
  rounding_fraction 1.0, mean delta norm 19.2332, max|dW| 0.1469).
- Escape subset n=300 (manifest seed42; finalist reference 107/300 = 35.67% EX,
  EM 23.0%):
  * A1 latent merge + requant, corrected v2 representation: 0/300 EX / 0 EM.
    Weight probe confirms gamma*merged_s reconstruction within BF16 rounding
    (max diff 0.00123); outputs comma-repeat to 256 tokens. Genuine collapse
    from 60,858,422 / 2,084,044,800 (2.92%) symbol flips.
  * A1 fixed-gamma ternary-grid variant (E105/E106): 0 flips by margin<1 proof;
    equals zero-shot base subset 56/300 = 18.67% EX, 14/300 = 4.67% EM.
  * A2 dense BF16: 110/300 = 36.67% EX, 66/300 = 22.0% EM, 15.5 min, 4.98 GB.
  * A4 int8: 105/300 = 35.0% EX, 70/300 = 23.33% EM, eval 4051.3s, 5.17 GB,
    relative adapter error 0.755%, 43.25 MB.
  * A4 int4: 105/300 = 35.0% EX, 70/300 = 23.33% EM, eval 3988.8s, 5.17 GB,
    relative adapter error 13.69%, 21.63 MB.
  * A3 runtime LoRA TQ2_0: partial 80/300, 1/80 = 1.25% EX (1.2% at 80) when
    stopped. No escape_a3_runtime_lora.json, no escape_paths.json, no
    benchmark_llamacpp_bitnet_lora.json. Diagnostics E106: adapter GGUF 420
    tensors/alpha64/rank32 values match HF A/B; base TQ2_0 matches HF online Wq
    sign 100% max diff <0.001; LoRA applied (correct SQL prefix then repeats);
    low score is llama.cpp TQ2_0 greedy/runtime behavior, not parser or conversion.
- Phase-3 NOT run; val-selected orchestrator + zero-shot baselines + stop
  criteria + per-example archives + reporting tool (Tables 10-11) committed;
  task data staged local results/v2/phase3_data_staging (5000/1000 extraction,
  5000/1000 classification, 77 labels).

Resume path: allocate L4 (CLI 503 workaround tools/adopt_web_session.py; web
session adoption if needed), setup_runtime, restore adapters (2 needed runs
from local _weights) and Phase-2 artifacts (results tar), upload staged Phase3
data, re-run tools/provision_llamacpp.sh (~10 min: llama-cli, bitnet_bf16,
TQ2_0 GGUF, converter patch), push latest code. Then `phase2_runner --stage all`
skips all completed engines/gap/A1/A2/A4 (A1/A2 eval summaries exist in restored
results; no merged dirs needed) and runs only A3 full 300 eval (~80 min) +
200-prompt LoRA benchmark (~67 min), writes escape_paths.json. Then copy local
and build Tables 6/9; then `phase3_runner --stage all` (val-selection -> winners
-> test -> zero-shot), run tools/phase3_report.py, fill paper sections 4.3/4.6/
4.7/Abstract/Conclusion, tests 370, strict consistency, commit/push.

Post-termination accounting: session list empty, 0.00 CU/h, Active assignments 0, final balance 169.89 CU (170.11 at stop). Repo clean/pushed at 4fdaa5c.



### 8.54 Resume 2026-12-26: IPv4 workaround, runtime restored, A1b table row; provisioning + auto-handoff armed

User re-opened an L4 in the Colab web UI. Local IPv6 routing was blackholed
(Python/Colab CLI hung preferring IPv6; curl -4 worked, curl -6 timed out).
Added local-only sitecustomize at
C:\Users\shahe\AppData\Local\Temp\opencode\ipv4_force\sitecustomize.py that
filters socket.getaddrinfo to AF_INET and sets PYTHONPATH for colab/scp/ssh
commands. Adoption then worked immediately: assignment
gpu-l4-s-ase1b1-2juyo7kn1rv5q, balance 169.10 at adoption. Fresh runtime
verified 23,034 MiB L4. setup_runtime completed 08:12:06Z (repo from rebuilt
zip 295 files, deps, Spider 166 DBs, data audit). Restored adapters (2 runs),
run histories/configs, completed Phase-2 artifacts (18-file
phase2_resume_artifacts_20261226.tgz: engines, r32 gap, A1/A2/A4 summaries,
v2 merge metadata, selection, B2 finalist/zero-shot per-example), and staged
Phase-3 data (4 jsonl + audit). phase2_runner --stage plan confirmed r32
checkpoint_epoch3, qwen seed42 checkpoint_epoch2, adapter_gap true,
llamacpp_bitnet false until provisioning.

Provisioning launched niced detached (PID 3054) at 08:14Z; automatic handoff
resume_after_prov.sh waits for 'provision done', verifies llama-cli/GGUF/BF16,
then launches `env -u ARGS setsid nohup python3 -u notebooks/phase2_runner.py
--stage all` detached. It will skip 4 engine benchmarks, r32 gap, A1 v2, A2 v2,
A4 int8/int4 (summaries restored), and run only full A3 300 eval + 200-prompt
LoRA benchmark, then write escape_paths.json. Detached IPv4-aware watcher
PID 14036 waits through provisioning and mirrors artifacts every 8 min.

Also added A1b ternary-grid merge artifact locally
(results/v2/escape_a1b_ternary_grid.json: 2084044800 entries, 0 changed by
margin<1 proof, zero-shot subset 56/300=18.67% EX, 14/300=4.67% EM) and
make_paper_tables.py now merges it into Table 9 as a separate
A1b_ternary_grid_merge row alongside the latent-merge A1 row; test added.
Full suite 371 passing; paper test count updated to 371. Commit bf63f7d.


### 8.55 A3/TQ2_0 low accuracy root cause: qvac BitNet FFN used SiLU instead of ReLU^2 (E108, 2026-12-26 15:10 local)

User questioned 0.8% A3 EX; re-inspection found a real kernel bug. Base config
has hidden_act: relu2 (HF BitNetMLP: relu2(gate_proj(x)) * up_proj(x)), but
qvac-fabric-llm.cpp src/models/bitnet.cpp passed LLM_FFN_SILU, LLM_FFN_PAR to
build_ffn. LLM_FFN_RELU_SQR exists in llama-graph.h/.cpp and applies relu^2 to
gate then multiplies by up in PAR mode. Patch
tools/patch_qvac_bitnet_ffn.py replaces the call with LLM_FFN_RELU_SQR
(idempotent; unit test added; now inlined before build in
tools/provision_llamacpp.sh). Earlier checks still valid: adapter GGUF values,
base TQ2_0 weights, and LoRA scaling were correct; the FFN activation was the
bug. After patching + rebuilding llama-cli (14:52 local), first-prompt
diagnostic with --lora generated exact gold 'SELECT count(*) FROM singer;'
(matching HF finalist) and base generated coherent SQL prose + query. The
invalid A3 partial run and old SILU-built base benchmark were stopped; old
benchmark preserved as results/v2/benchmark_llamacpp_bitnet_silu_bug.json
(remote too). Relaunched phase2_runner --stage all (PID 29913 at 15:10): skips
HF benchmarks and A1/A2/A4; re-runs TQ2_0 base benchmark on patched binary,
then full A3 300-example eval + 200-prompt LoRA benchmark + escape_paths.json.


### 8.56 Phase-2 COMPLETE (2026-12-26 18:32 local): corrected A3 45.0% EX, all escape paths + engine matrix

After the ReLU^2 FFN patch (E108), Phase-2 completed all artifacts:
- TQ2_0 base benchmark (patched build, 200 prompts): decode 11.09 tok/s,
  prefill 27.89, TTFT 7.715 s, e2e 19.26 s, CPU energy n/a. Old SILU build
  benchmark preserved as benchmark_llamacpp_bitnet_silu_bug.json and excluded
  from Table 6.
- A3 runtime LoRA 300-example eval: EX 45.0% (135/300), EM 30.33% (91/300),
  0 timeouts, 0 errors, eval 5155.9 s, peak 5.0 GB, lora GGUF 86,536,992 B.
  A3 LoRA benchmark (200 prompts): decode 9.45 tok/s, prefill 18.43, TTFT
  2.224 s, e2e 15.79 s, CPU energy n/a.
- Escape subset finalist reference: 35.67% EX / 23.0% EM (107/300);
  zero-shot base 18.67% EX / 4.67% EM (56/300).
  * A1 latent merge: 0.0% EX / 0.0% EM (catastrophic collapse from 2.92% flips;
    corrected v2 materialization verified; genuine).
  * A1b grid merge: 0% flips by margin<1; equals zero-shot 18.67% EX / 4.67%.
  * A2 dense BF16: 36.67% EX / 22.0% EM (110/300), 4.98 GB, 15.5 min.
  * A4 int8: 35.0% EX / 23.33% EM (105/300; rel err 0.755%; 43.3 MB).
  * A4 int4: 35.0% EX / 23.33% EM (105/300; rel err 13.69%; 21.6 MB).
- `escape_paths.json` written at 13:02:02 UTC (18:32 local) and copied local
  along with benchmark_llamacpp_bitnet_lora.json, escape_a3_runtime_lora.json,
  escape_a3 summaries/results, phase2.log. Tables 1-9 regenerated locally with
  0 PENDING; Table 6 now includes 5 paths (excludes SILU provenance artifact),
  Table 9 includes A1b row. Paper updated: Abstract, 3.6, 3.7, 4.1, 4.3,
  4.6 engine matrix, 4.7 multi-task in flight, Limitations 8/9, Conclusion
  (Phase-3 pending). README updated. Tests 372.
- Phase-3 launched at 18:37 local via launch_phase3.py (PID 101989) after
  uploading the 5 staged task files to /content/data (previous upload was lost
  to 422/429); phase3_runner --stage plan confirmed data_ready both tasks,
  16 seed42 jobs + 8 winner-seed jobs + 4 zero-shot jobs. Training job 1
  (extraction/bitnet/r4_attn/seed42) started immediately (~4.6 s/step, 1126
  steps, ~85 min/job; total training ~30-35 h projected). Monitor and mirror
  /content/runs_phase3 + /content/results/phase3 periodically; server restarts
  can cancel local watchers but runtime workers survive. Remaining budget after
  Phase-2 ~? check colab usage; balance at 17:00 159.84 CU.


### 8.57 Stop during Phase-3 (2026-12-27 00:28 local / 18:59Z)

Stopped at user request (“lets stop for today”). Local phase3 watcher/ssh
children killed first (local left 0). Remote stop log 18:59:05Z-19:00:50Z:
phase3_runner, train_bitnet, train_qwen, prepare_tasks, phase2/benchmark/
llama-cli/escape/evaluate processes all killed (left counts 0); GPU idle.
Session terminated via colab stop: no active sessions, 0.00 CU/h, 0 active
assignments, balance 138.91 CU.

Phase-3 progress at stop: 3 completed seed-42 grid jobs (extraction/bitnet
r4_attn, r4_all, r16_attn; metrics.json present), 4th job r16_all at 370/1126
steps (32.9%, loss 0.07531, 34:19 elapsed); 0 task eval/winner/test/zero-shot
results yet. Every run directory was bundled (including r16_all partial
checkpoint files) plus /content/runs adapters and /content/results artifacts.

Bundles (sha256 verified on both ends; results/v2/_download/20261227/):
  phase3_runs_20261227.tgz  1,314,742,410 B  sha256 43508143d287b199db32090dfe85ced90a4f3578a62078c84baddd18fbe50736
  all_weights_20261227.tgz    169,585,307 B  sha256 0bd6b98f23c6d79e6e82ccf47413a24eaf24dc22295b99ef97d16640d8c8ad87
  artifacts_20261227.tgz          336,409 B  sha256 d178d90cc48bb55ceb8e177d1b489438785abce8544608d34c437ebb4e5cc42a
Phase3 runs extracted to results/v2/_download/20261227/phase3_runs_extracted
(183 entries, 4 run dirs) and copied into results/v2/phase3/_runs_backup
(3 completed metrics + r16_all partial). all_weights ingested via
tools/ingest_stop_weights.py (2 runs/18 entries); artifacts extracted and
copied into results/v2. Stop state in stop_state_20261227.json.

Resume: new L4 session (CLI allocation or web UI + tools/adopt_web_session.py),
setup_runtime, upload staged Phase-3 data to /content/data, restore
_runs_backup to /content/runs_phase3, push latest code, run
phase3_runner --stage all (skips the 3 completed jobs; resumes/restarts only
in-flight r16_all), then phase3_report.py, final paper/abstract/conclusion,
full tests/consistency, commit/push. Balance 138.91 CU (~50.9 GPU-h) remains.


### 8.58 CRITICAL: Banking77 biased slice fixed; stale classification runs quarantined; Phase-3 restarted (E110, 2026-12-29 01:15)

Independent review caught a serious Phase-3 data bug: src/prepare_tasks.py
used `idx = list(range(len(split)))[:n]` for Banking77. The dataset is ordered
by intent, so the old staging files had only 40/77 labels in train (5000) and
25/77 in test (1000, exactly 40 each). All Phase-3 classification training
done so far (3 complete + partial r16_all) was on biased data and cannot be
used. Extraction data was unaffected (verified regenerated extraction files
are byte-identical, sha 9abf71f8... train / 8fbc1267... test).

Fix in src/prepare_tasks.py: `_seeded_indices` (sorted random.Random(seed).sample);
Banking77 train = seeded random 5000 (seed 42), test = full 3080 split (spec
9.2); audit records sampling_seed/train_sampling/test_sampling, seen label
counts (must equal 77) and sha256 of all 4 JSONL; build fails if any label
missing. New classification train: 5000 rows, 77/77 labels (min 19, max 103),
sha 26382325...; full test 3080, 77/77 labels (40 each), sha 12aa34a4...;
audit sha in results/v2/phase3_data_v2/tasks_audit.json (extraction files
copied byte-identical). Local staged old data preserved in
results/v2/phase3_data_staging (do not train on it); new data in
results/v2/phase3_data_v2 and tar phase3_data_v2_20261229.tgz.

Phase-3 runner guard added: stage_data validates audit certification
(seed-locked random train, full test, seen labels == n_labels) and rebuilds
or fails loudly instead of reusing stale audit. Eval rows now record
`checkpoint_selection_basis` and best_checkpoint docstring clarifies Phase-3
uses the final-epoch artifact (no per-epoch task-EX callback; config
selection is on the val split). Tests 65 pass in phase3/prepare suites
(adds sampling-coverage, full-test branch, audit-guard tests).

Actions: killed Phase-3 runner/trainer at 01:05; moved remote old
classification runs to /content/runs_phase3_stale_banking77/ and old
classification data/task_splits to /content/data_stale_banking77/; moved
local backup classification dirs to results/v2/phase3/_stale_banking77_backup/
(no deletion); uploaded corrected data, prepare_tasks.py, phase3_runner.py,
audit; relaunched Phase-3 at 01:12; it skipped the 8 completed extraction jobs
and started classification/bitnet/r4_attn/seed42 on the corrected 4500/500
random split. Python watcher PID 9184 re-armed with last_done=8. Old 3
classification metrics removed from active backup count (8 extraction only).


### 8.59 External review fixes: TTFT zero rows, honest A3/A4/A1b labels, r16 caveats, A3 paired test (E111, 2026-12-29)

Addressed the independent review while Phase-3 classification retrains on
corrected Banking77 data:
- benchmark_engines.compute_metrics now excludes invalid llama.cpp rows
  (zero prompt tokens/TTFT) from TTFT/prefill/e2e means and records
  n_valid_ttft/n_invalid_ttft; test added. Existing artifacts post-processed in
  Table 6 (no rerun): base prefill 30.3 tok/s, TTFT 8386 ms, 184/200 valid;
  A3 LoRA prefill 27.3, TTFT 3294 ms, 135/200 valid; decode means unchanged.
  Table 6 title corrected to HF checkpoints + TQ2_0 base ± runtime LoRA and
  surfaces valid counts.
- Table 9 honesty: A3 Δ changed to n/r † with cross-runtime footnote (qvac
  TQ2_0 CPU vs HF AutoBitLinear, different activation quant/token budget; no
  base-only TQ2_0 control on 300 rows); A1b marked 18.7% †derived, Δ — and note
  "analytic endpoint, not a measured run"; A4 relabeled "HF fake-quant int8/4
  adapter", TQ2_0 eligible "no (HF only)", theoretical packed bytes.
- A3 paired comparison artifact created (paired_a3_vs_finalist.json, manifest
  order verified 300/300 gold match): A3 vs HF finalist subset 135 vs 107/300,
  Δ +9.33 pp, 95% CI [+4.67,+14.00], bootstrap/randomization p<1e-4
  (discordant 41 vs 13); A3 vs zero-shot 135 vs 56, Δ +26.33 pp CI
  [+20.67,+32.33]. Added as a clearly marked cross-runtime row in Table 5.
- Paper updated: Abstract/§3.7/§4.3/§4.6/§4.7/Limitations 8-10/Conclusion
  reflect A1b derived, A4 HF-only, A3 cross-runtime descriptive, TTFT valid n,
  and no base-only control. Paper wording softened on r16/r32 (curve-selected
  r32 only; Stage-A re-eval r16 55 > r32 49; r16 no full-dev eval): abstract,
  §3.1, §4.2 table/footnote/text. Stale lines fixed: §3.5 Stage E complete,
  §3.7 heading r32 finalist, §4.1 3 HF/2 llama rows + rank row, §4.7 Banking77
  corrected data + final-epoch checkpoint disclosure + 200-example subset.
- Banking77 sampling fix/guard committed in 2fd1ac0 (E110); old staged data
  kept local for provenance; corrected data in results/v2/phase3_data_v2 and
  phase3_data_v2_20261229.tgz; remote Phase-3 restarted 01:12 on 4500/500
  random split (all 77 labels), skipping 8 extraction jobs.
- Tests 379 passing (new sampling coverage, audit guard, zero-row benchmark
  exclusion tests); paper test count updated. Regenerated Tables 5/6/9 (0
  PENDING); consistency checker passes.



### 8.60 Stop 2026-12-29 (Phase-3 corrected Banking77 in flight; E112)

User requested stop for the day at 2026-12-29 ~01:28 local. Full stop
protocol executed:

- Local workers killed first (Python watcher PID 9184, no local
  watcher/waiter processes left).
- Remote jobs stopped at 2026-12-28T19:58:51Z; stop log confirms 0 processes
  for phase3_runner/train_bitnet/train_qwen/prepare_tasks/phase2_runner/
  benchmark_engines/llama-cli/escape_paths/evaluate_spider. Active
  classification_bitnet_r4_attn_seed42 was at step 380/1126 (34%, ~29:23
  elapsed, loss 0.6884) on corrected 4500/500 split; 8 extraction grid jobs
  complete (metrics preserved). The 4 older biased classification runs remain
  quarantined in /content/runs_phase3_stale_banking77 and locally in
  results/v2/phase3/_stale_banking77_backup.
- Bundles created on remote and verified by SHA-256 locally under
  results/v2/_download/20261229:
  - phase3_runs_20261229.tgz: 3,230,252,398 B, sha256
    929f96a886eea42ffead9d1f16bab4b2da05d1b5331ce6a0f22ed20a8010cc07
    (active /content/runs_phase3: 8 extraction runs + partial classification
    run weights).
  - artifacts_20261229.tgz: 1,119,908 B, sha256
    04a27fc8d932822b77abf549611f8df4ff58fd07986af6747d0b242081f854d6
    (results + corrected extraction/classification JSONLs + tasks_audit.json).
  - No Phase-2 adapters existed on this runtime, so no all_weights bundle.
- Local ingestion: artifacts extracted and copied into results/v2; phase3 runs
  extracted and merged into results/v2/phase3/_runs_backup (8 completed
  extraction metrics + partial classification run).
- Session terminated: colab stop confirmed; 0 active sessions, 0 assignments,
  usage rate 0.00 CU/h, balance 106.50 CU.
- Stop state: results/v2/stop_state_20261229.json. Repo committed/pushed.
- Resume: start fresh L4 (IPv4 forced), setup runtime, upload corrected task
  data from results/v2/phase3_data_v2_20261229.tgz (or _download/20261229
  artifacts), restore /content/runs_phase3 from phase3_runs_20261229.tgz,
  sync latest repo, launch notebooks/phase3_runner.py --stage all (completed
  extraction jobs skipped, partial classification resumes from checkpoint),
  finish remaining 7 classification grid + 8 winner seeds + val/test/zero-shot
  evals, then tools/phase3_report.py -> Tables 10-11 and paper sections.



### 8.61 Resume 2026-12-29 09:22Z on L4 (E113)

User opened a fresh Colab web UI session on L4 after a T4 misfire was declined
(L4-only protocol; CLI `colab new --gpu L4` again returned "Allocation refused
(precondition failed)"). Web-created assignment `gpu-l4-s-ase1b1-37zfk3nyf3qv0`
adopted via tools/adopt_web_session.py (system Python, IPv4 force); verified
NVIDIA L4 23034 MiB, fresh /content, balance ~106 CU.

Restore (all hashes verified against local):
- rebuilt conferencepaper.zip (141 files, sha 90cd43f71489eb19...) containing
  commit 83a2697; uploaded zip + setup_runtime.sh + kaggle.json; setup_runtime
  completed 09:18:42Z (deps import torch 2.14.1+cu130 CUDA True; Spider 166 DBs;
  /content/data spider splits/audit).
- uploaded corrected task data from results/v2/phase3_data_v2: extraction
  train/test sha 9abf71f8.../8fbc1267..., Banking77 train/test sha 26382325.../
  12aa34a4..., tasks_audit sha 49540f0c...; all five match local exactly.
- restored slim Phase-3 runs tarball (401,292,296 B; 8 completed extraction runs
  with metrics + final adapters, plus partial classification run with
  checkpoint-100/200/300); verified 9 run dirs, 8 metrics, 8 final dirs,
  phase3_runner.py sha f9ef1d82... and prepare_tasks.py sha 51d24a7b... match
  local commit.
- phase3_runner --stage plan: data_ready both true, blocked_by_training false.
  First launch was refused by a false-positive `training_active()` because the
  ssh wrapper command line itself contained the grep patterns (pgrep -f);
  relaunched with a clean ssh command (no pattern strings), PID 5521.
- Log confirms 8 `[skip] extraction_* done`, then classification
  bitnet/r4_attn resumed from checkpoint-300 on corrected 4500/500 split.
- Python watcher PID 5344 armed (temp watch_phase3_py.py, last_done=8); local
  _runs_backup holds 8 extraction runs + partial classification.

Remaining after resume: finish classification grid (bitnet r4_attn resumed,
then r4_all/r16_attn/r16_all + 4 qwen), eval-val + winner seeds 123/456 + test
eval + zero-shot, then phase3_report.py and Tables 10-11/paper.



### 8.62 A3 base-only TQ2_0 control and markdown-fence parser audit (E114, 2026-12-29)

Ran the optional base-only TQ2_0 300-example control on the fresh L4 runtime
alongside Phase-3 (CPU-only, nice 19) to isolate adapter vs engine effects.
Provisioning: qvac-fabric-llm.cpp git rev 6b83d2277393ac288dedeaabbef0d143a05cffbf,
BitNet FFN patched to LLM_FFN_RELU_SQR before build; binary bytes 6,747,456
sha256 737e4b60...; TQ2_0 GGUF bytes 1,203,563,616 sha256 e1a9bfb0...; subset
/content/data/dev_subset_300.jsonl sha256 894e1a4a... (verified identical to
manifest). Eval args identical to A3 LoRA except no --lora: max_new_tokens 128,
ctx 1024, threads 2, temp 0, seed 42; 0 timeouts/errors, eval_time 6344.1 s.

Initial strict result: 29/300 EX (9.67%), 4/300 EM (1.33%) -- flagged by user
as suspiciously low vs HF zero-shot 18.67%. Audit found a parser/format
artifact, not a broken model:
- qvac base raw outputs are markdown-fenced/prose-wrapped in 300/300 rows
  (78 start with a fence, 222 have prose before it). Existing strict
  extract_sql only strips fences when the string starts with them and splits
  at the first ';', mangling prose+code outputs. A fence-aware extractor
  (first ```...``` block, then existing extract_sql) changes 192 extracted
  predictions and rescoring the same generations gives 76/300 EX (25.33%),
  5/300 EM (1.67%) -- artifacts eval_summary_subset300_robust.json /
  eval_results_subset300_robust.json (strict sanity check reproduces 29 EX / 4
  EM exactly).
- A3 LoRA raw outputs contain 0/300 fences and 0/300 predictions change under
  the fence-aware extractor (135/300 = 45.0% unchanged). All 6 finalist full-dev
  outputs also contain 0 fences. HF BitNet zero-shot full-dev outputs contain
  fences in 1023/1034 rows: strict 213/1034 EX (20.60%) / 40 EM (3.87%) ->
  fence-aware 247/1034 (23.89%) / 42 EM (4.06%); subset300 strict 56/300
  (18.67%) -> fence-aware 72/300 (24.0%), EM 14 -> 15. Qwen zero-shot has 0
  fences and is unchanged (51.74% EX / 10.15% EM). Saved
  results/v2/b2/zero_shot_bitnet_robust_rescore.json.

Paired results (subset 300, seed-locked rows, stats.py bootstrap/randomization):
- A3 LoRA vs same-runtime TQ2_0 base (fence-aware): 135 vs 76, delta +19.67 pp,
  95% CI [+14.00, +25.33], bootstrap/randomization p<1e-4; both 62, A3-only 73,
  base-only 14. Strict-parser sensitivity (not primary): 135 vs 29, +35.33 pp,
  CI [29.67, 41.00] (recorded in paired_a3_vs_base.json).
- qvac base vs HF zero-shot base (fence-aware): 76 vs 72, delta +1.33 pp,
  95% CI [-3.00, +5.67], bootstrap p=0.5972 / randomization p=0.6542 --
  statistically indistinguishable. Against HF zero-shot strict the difference
  is +6.67 pp (CI [2.00, 11.33], p=0.0046), i.e. parser-confounded.
- qvac base vs HF finalist: 76 vs 107, delta -10.33 pp, CI [-16.33, -4.33],
  p=0.0004 / 0.0019.
- A3 LoRA vs HF zero-shot fence-aware: 135 vs 72, +21.00 pp, CI [15.00, 27.00],
  p<1e-4.
Artifacts: results/v2/escape_a3_base/{eval_summary_subset300.json (strict),
eval_summary_subset300_robust.json, eval_results_subset300.json,
eval_results_subset300_robust.json, control_manifest.json,
paired_a3_vs_base.json, a3_base_eval.log, provision_llamacpp.log,
control_manifest_raw.txt}. The summary path is distinguished as
A3_base_only_llamacpp vs A3_runtime_lora_llamacpp (code/test commit 2e0dcee).

Code/paper/tables: src/escape_paths.py a3_eval_subset labels base-only path
distinctly + test. make_paper_tables now: Table 5 adds same-runtime A3 LoRA vs
TQ2_0 base row + parser footnote; Table 8 shows strict vs fence-aware zero-shot
columns + footnote; Table 9 adds A3_base_only_llamacpp row (fence-aware 25.3%,
strict 9.7% note), updates A1b derived to 24.0% fence-aware (strict 18.7%) and
caption same-runtime control/parser note. Paper Abstract, 3.7, 4.3, 4.4, 4.5,
Limitations 8-9, Conclusion updated; README updated; full tests 384 passed;
zero-shot/fence-aware artifacts and tables regenerated (0 PENDING);
consistency check passes.

Phase-3 at this point: job2 classification_bitnet_r4_all_seed42 completed
(metrics=10; watcher backup ok done=10); job3 classification_bitnet_r16_attn
running at 718/1126 (64%, 13:25 UTC), balance 94.55 CU, session cap ~09:03 UTC
Dec 30.



### 8.63 Stop 2026-12-30 (Phase-3 14/16 grid done + partial qwen r16_attn; E115)

User requested stop at 2026-12-30 ~00:28 local (2026-12-29 ~18:58 UTC).

- Local workers stopped first: Phase-3 watcher PIDs 9524/3360 (plus a lingering
  duplicate) and local waiter loops killed; no local watcher/ssh/scp processes
  left.
- Remote stop log /content/stop_20261230.log: stop start 2026-12-29T19:01:32Z,
  stop done 19:04:15Z; left counts 0 for phase3_runner, train_bitnet,
  train_qwen, prepare_tasks, phase2_runner, benchmark_engines, llama-cli,
  escape_paths, evaluate_spider.
- Progress at stop: 14/16 seed-42 grid jobs have metrics.json (8 extraction +
  classification bitnet r4_attn/r4_all/r16_attn/r16_all + qwen r4_attn/r4_all);
  active job classification_qwen_4bit_r16_attn_seed42 was killed at 1026/1126
  steps (91%, epoch 1.812, loss 0.0627, elapsed 49:18); retained checkpoints
  checkpoint-800/900/1000; remaining after resume: finish qwen r16_attn from
  checkpoint-1000, train qwen r16_all, then 8 winner-seed jobs, val/test evals,
  4 zero-shot jobs, phase3_report.py -> Tables 10-11 and final paper sections.
  15 run dirs in active backup; 14 metrics.
- Bundles created remotely and verified locally under
  results/v2/_download/20261230/:
  - phase3_runs_20261230.tgz: 2,338,760,446 B, sha256
    58f4f8d6fe81e4a003e0e0a1048ba53c4ee6b6758e15d40bf34639c84447c38c
    (423 entries; runs_phase3 including all run weights/checkpoints).
  - artifacts_20261230.tgz: 1,172,654 B, sha256
    c0f72f1ec29ae485a52635b74d66736989ec517ab862457b0b9da8440dabc332
    (16 entries: phase3.log, escape_a3_base/*, zero_shot_bitnet_robust_rescore,
    corrected data + dev_subset_300 + manifests/tasks_audit).
  - No all_weights bundle: no /content/runs (Phase-2 adapters) existed on this
    fresh runtime; all Phase-3 run weights are in phase3_runs_20261230.tgz.
- Local ingestion: artifacts extracted and copied into results/v2; runs
  extracted (423 entries) and merged into results/v2/phase3/_runs_backup
  (15 dirs, 14 metrics; partial qwen r16_attn has checkpoint-800/900/1000).
- Session terminated via colab stop: 0 active sessions, 0 assignments,
  0.00 CU/h, balance 78.85 CU. Stop state written to
  results/v2/stop_state_20261230.json. Repo committed/pushed.
- Resume: new L4 (CLI allocation or web UI + tools/adopt_web_session.py, IPv4
  forced), setup_runtime, upload corrected task data (results/v2/phase3_data_v2
  or artifacts_20261230.tgz), restore /content/runs_phase3 from
  phase3_runs_20261230.tgz, sync latest repo zip (commit after 369e5ed), launch
  notebooks/phase3_runner.py --stage all; it skips 14 complete grid jobs and
  resumes classification_qwen_4bit_r16_attn_seed42 from checkpoint-1000, then
  qwen r16_all, winners (seeds 123/456), evals, zero-shot, report.



### 8.64 Resume 2026-12-30 17:10 local (E116)

User asked to continue. No active runtime; CLI `colab new --gpu L4` again
returned HTTP 503 (an earlier spaced loop made 5 failed attempts 15:25-16:11
local), and a session the user opened showed as CPU Standard/T4 and was
stopped (not used; L4-only protocol). User then connected an L4 via the Colab
web UI; adopted assignment gpu-l4-s-ass1a0-1pl2b0qfhezqt via
tools/adopt_web_session.py (system Python, IPv4 force); verified NVIDIA L4
23034 MiB, fresh /content, balance 78.60 CU.

Restore:
- rebuilt conferencepaper.zip from commit e3ad682 (141 files, sha256 eeb23bca...),
  uploaded zip + setup_runtime.sh + kaggle.json; setup_runtime completed
  2026-12-30T11:34:28Z.
- uploaded corrected task data from results/v2/phase3_data_v2 (all hashes match:
  extraction 9abf71f8.../8fbc1267..., classification 26382325.../12aa34a4...,
  tasks_audit 49540f0c...); phase3_runner.py f9ef1d82... and prepare_tasks.py
  51d24a7b... match repo.
- built slim runs bundle locally from the verified 20261230 stop bundle
  (595,211,180 B): 14 completed runs with metrics/run_config/loss_history/final
  + partial classification_qwen_4bit_r16_attn_seed42 with run_config and
  checkpoint-1000 only; extracted to /content/runs_phase3 (15 dirs, 14 metrics;
  partial has checkpoint-1000).
- launched phase3_runner --stage all (PID 3675, launched 11:39 UTC):
  data audit passed (all 77 labels both splits); 14 grid jobs skipped; qwen
  r16_attn resumed from checkpoint-1000 (log shows Loading Qwen2.5-3B NF4 on
  GPU NVIDIA L4). Remaining: finish qwen r16_attn, train qwen r16_all, 8
  winner-seed jobs, val/test evals, 4 zero-shot jobs, phase3_report.py ->
  Tables 10-11 and final paper sections.
- local watcher PID 19696 restarted with last_done derived from backup
  (14 metrics); fresh check 17:09:44 local.



### 8.65 E117: extraction val stop-criterion bug fixed; val re-eval in progress (2026-12-30 ~20:25 local)

After resume, all 16/16 seed-42 grid jobs finished (qwen r16_attn resumed
from checkpoint-1000, then qwen r16_all). Classification val eval looked
sane (accuracy 0.50-0.88; bitnet winner r16_all 0.64, qwen winner r16_attn
0.88), and winner training started with classification_bitnet_r16_all_seed123
(checkpoints 300/400/500 retained).

But extraction val eval showed entity_f1 0.0 for all 8 runs (tp=0 fp=0 fn=155)
and only 13-23/100 parse_ok. Root cause: `_make_stop_criteria` for extraction
stopped as soon as ANY `}` appeared in decoded text; nested entity JSON
truncated at the first inner object (e.g. generated
`{"entities": [{"text": "Mary Joe Fernandez", "type": "PER"}`), so
parse_extraction_prediction returned None for most rows. This affected val
only (no test eval had run yet) and would have made extraction winners a
0.0 tie and test extraction F1 0.0.

Fix: new pure helper `_json_object_complete(text)` scans braces outside JSON
strings and the extraction criterion stops only when the top-level object is
balanced (max_new_tokens 320 unchanged). Regression test added in
tests/test_phase3_runner.py (nested partial vs complete, braces inside strings,
StoppingCriteria call). Full suite 385 passed; commit 03a6aa2.

Actions:
- paused runner and local watcher at ~20:14 local (no runner/trainer left);
  preserved the valid partial classification winner dir (checkpoints 300/400/500).
- quarantined invalid extraction val artifacts + phase3_val_metrics.json to
  remote /content/results/phase3_stale_stopcrit_val_20261230 (17 files) and
  local results/v2/phase3/_stale_stopcrit_val_20261230 (17 files); kept valid
  classification val summaries (16 files) in place.
- uploaded fixed phase3_runner.py (sha 0cc2964a...) and relaunched --stage all
  at ~14:48 UTC: all 16 grid jobs skipped; val stage reuses classification
  summaries and recomputes extraction val (8 runs x 100 examples); first
  extraction result extraction_bitnet_r16_all_seed42 entity_f1 = 0.836
  (tp 130, fp 26, fn 25) confirming the fix; remaining 7 extraction val runs
  then winners resume.
- local watcher restarted (PID 17252, last_done from 16 metrics); local stale
  extraction val files moved aside; new remote val outputs will overwrite via
  watcher download. Commit 03a6aa2 pushed; paper test count updated 384 -> 385.



### 8.66 Stop 2026-12-31 01:06 local (Phase-3 16/16 grid + 3/8 winner seeds; E118)

User requested stop when the current winner job finished. A local waiter
checked remote metrics every 45 s and fired at 2026-12-31T00:59:28 local when
metrics reached 19 (classification_qwen_4bit_r16_attn_seed123 completed).

- Local watcher killed first (0 local watchers left).
- Remote stop log /content/stop_20261231.log: start 2026-12-30T19:31:42Z, done
  19:35:57Z; left counts 0 for all 9 patterns. Remote state: 19 metrics
  (16 grid + 3 winner seeds: classification_bitnet_r16_all_seed123/456 and
  classification_qwen_4bit_r16_attn_seed123). The next winner job
  classification_qwen_4bit_r16_attn_seed456 had just started and was killed
  at ~40/1126 steps (dir contains run_config.json only; no checkpoint; will
  restart fresh).
- Corrected val metrics (after E117 fix): extraction/bitnet winner r16_all
  entity_f1 0.836 (range 0.667-0.836), extraction/qwen r16_all 0.971
  (0.948-0.971), classification/bitnet r16_all accuracy 0.64 (0.50-0.64),
  classification/qwen r16_attn 0.88 (0.86-0.88). Stale all-zero extraction val
  files preserved remotely in /content/results/phase3_stale_stopcrit_val_20261230
  and locally in results/v2/phase3/_stale_stopcrit_val_20261230 (and in the
  stop artifacts bundle).
- Bundles downloaded and SHA-256 verified under
  results/v2/_download/20261231/:
  - phase3_runs_20261231.tgz: 3,783,075,762 B, sha256
    a957f69918465247b605240d72dba5ff82e50d3e1817f79eabf5e7d226d53bfd
    (411 entries; 20 run dirs incl partial seed456 dir).
  - artifacts_20261231.tgz: 1,003,217 B, sha256
    e8b18f3316617a7421188697180c83616591b25dc32f35e2b90cbff40d47bc6f
    (58 entries: results/phase3 val outputs + phase3.log + stale val dir +
    data files; tar warned dev_subset_300 files absent on this runtime).
  - No all_weights bundle (no /content/runs Phase-2 adapters).
  - Data caveat: classification_test.jsonl was NOT uploaded to this runtime
    (omitted during resume; val split uses classification_train/task_splits
    so val was unaffected); artifacts_20261231.tgz therefore lacks it. Local
    results/v2/phase3_data_v2/classification_test.jsonl is intact (sha
    12aa34a4...) and must be uploaded on resume along with the other four
    corrected files.
- Local ingestion: runs extracted (411 entries) and merged into
  results/v2/phase3/_runs_backup (20 dirs, 19 metrics; partial seed456 dir
  has run_config.json only); artifacts extracted and copied into results/v2.
- Session terminated: 0 active sessions, 0 active assignments, 0.00 CU/h,
  balance 55.93 CU. Stop state: results/v2/stop_state_20261231.json.
  README/findings committed/pushed.
- Remaining: 5 winner-seed jobs (classification_qwen_4bit_r16_attn_seed456
  fresh, extraction_bitnet_r16_all seeds 123/456, extraction_qwen_4bit_r16_all
  seeds 123/456), then test eval (12 runs x 200 examples), 4 zero-shot jobs,
  phase3_report.py -> Tables 10-11, final paper/abstract/conclusion/tests.



### 8.67 Resume 2026-12-31 12:50 local (E119)

User connected a fresh L4 via Colab web UI; adopted assignment
gpu-l4-s-ass1a0-zsn1kx9mn08e (verified NVIDIA L4 23034 MiB, fresh /content,
balance 55.93 CU). Rebuilt conferencepaper.zip from commit bd5c321 (E117 fix
included; 141 files, sha256 64126773...); setup_runtime completed
2026-12-31T07:16:33Z.

Restore:
- uploaded all five corrected task files from results/v2/phase3_data_v2 to
  /content/data (including classification_test.jsonl which was missing on the
  previous runtime) and verified hashes: extraction 9abf71f8.../8fbc1267...,
  classification 26382325.../12aa34a4..., tasks_audit 49540f0c...;
  phase3_runner.py sha 0cc2964a... (E117 fix) matches local.
- built slim runs bundle from verified 20261231 stop bundle
  (846,315,561 B): 19 completed runs with metrics/run_config/loss_history/final
  (skipped empty partial seed456 dir; runner restarts it fresh); 19 dirs /
  19 metrics in /content/runs_phase3.
- uploaded and extracted artifacts_20261231.tgz (results/phase3 including
  corrected val files + stale dir + phase3.log, data files); controls/val
  results are present locally and on runtime.
- launched phase3_runner --stage all at ~07:20 UTC (PID 4058): winner_configs
  printed classification/bitnet r16_all 0.64, classification/qwen r16_attn 0.88,
  extraction/bitnet r16_all 0.836, extraction/qwen r16_all 0.9709; skipped 3
  completed winner runs (classification_bitnet_r16_all seed123/456,
  classification_qwen_4bit_r16_attn seed123) and restarted
  classification_qwen_4bit_r16_attn_seed456 fresh. Remaining: seed456
  classification qwen, extraction_bitnet r16_all seeds 123/456, extraction
  qwen r16_all seeds 123/456; then test eval (12 runs x 200 examples), 4
  zero-shot jobs, phase3_report.py -> Tables 10-11 + final paper sections.
- local watcher restarted (PID 11224; last_done derived from 19 local metrics);
  fresh check 12:50:18 local.



### 8.68 Phase-3 COMPLETE + final paper/tables + L4 closed (E120, 2026-12-31 ~23:00 local)

Phase-3 completed on L4 gpu-l4-s-ass1a0-zsn1kx9mn08e:
- 24/24 training runs complete (16 seed-42 grid + 8 winner-seed jobs).
- Validation winners (seed 42, n=100): extraction/bitnet r16_all 0.836,
  extraction/qwen_4bit r16_all 0.9709, classification/bitnet r16_all 0.64,
  classification/qwen_4bit r16_attn 0.88 (tied with r4_all 0.88; deterministic
  first-max order).
- Test evals (seed-42 200-example task test subsets; 3 seeds; final-epoch
  checkpoints; zero parse failures after E117 fix):
  * extraction entity F1: BitNet 0.7898/0.7625/0.7817 -> mean 0.7780 +/- 0.0140;
    Qwen 0.8967/0.9146/0.9039 -> 0.9051 +/- 0.0090; zero-shot 0.2613 / 0.2530
    (adaptation gains +51.7 / +65.2 pp).
  * classification accuracy: BitNet 0.605/0.555/0.575 -> 0.5783 +/- 0.0252;
    Qwen 0.920/0.905/0.910 -> 0.9117 +/- 0.0076; zero-shot 0.140 / 0.285
    (adaptation gains +43.8 / +62.7 pp).
  * Extraction failure audit (Table 11; 600 predictions/model): exact 406 vs
    520; JSON parse failures 0 vs 0; type 53 vs 38; span-boundary 111 vs 36;
    other 30 vs 6.
  * Caveats recorded: Banking77 test subset covers 74/77 labels (1-7 per
    covered label; full test 3,080); final-epoch checkpoint protocol; no paired
    task-level CIs yet; Qwen val tie at 0.88.
- tools/phase3_report.py generated docs/tables/table10_multitask.md and
  table11_extraction_failures.md (0 PENDING); results/v2/phase3 contains
  phase3_val_metrics.json, phase3_metrics.json, phase3_zero_shot.json + all
  per-run summaries/results (67 JSONs, mirrored locally) and _runs_backup has
  24/24 completed runs (metrics + final adapters).
- Paper finalized: status complete; Abstract/Introduction/Table 4.1/§4.7/
  Limitations 8 & 10/Conclusion updated with Phase-3 numbers and E117/tie/
  subset-coverage disclosures; "same-hardware" engine-matrix phrasing changed
  to "controlled engine matrix (GPU HF vs CPU-only TQ2_0; not same-hardware)";
  test count 385; findings E-range E1-E120. README updated (Phase-3 complete,
  zero-shot strict/fence-aware labels, tests 385, E-range); analysis_summary
  header now labels gain vs strict zero-shot and notes fence-aware 23.89%.
- L4 session terminated after verifying local mirror (67 JSONs, 24 metrics):
  0 active sessions, 0 assignments, 0.00 CU/h, balance 27.83 CU.
- Venue research done separately (see conversation): free/no-travel primary
  recommendation Computational Linguistics (explicit substantially-extended
  conference-paper route; free; no conference travel), with JAIR (explicit
  accepted-not-published prior-work route, >=20% new material) and NCA
  subscription route as free fallbacks; TMLR/ARR ineligible for this extended
  v2 under current overlap policies; disclose v1 accepted-at-ICINCDS-not-yet-
  published.
