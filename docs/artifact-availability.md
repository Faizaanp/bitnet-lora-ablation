# Artifact availability

The submitted paper's claims are reproducible from local artifacts under
`results/v2/` (gitignored in the working repo because it contains large
per-example and checkpoint mirrors). A reviewer-facing bundle containing
per-example JSONs, manifests/hashes, selection/statistics/paired JSONs, Phase-3
results, generated tables and the paper/manifest is built locally with:

```bash
python tools/build_artifact_bundle.py
# -> results/v2/artifact_bundle_v2.tar.gz (+ .manifest.json)
```

The manifest lists every included file with SHA-256 and byte size. The bundle
deliberately excludes model/adapter weights (`.safetensors`, `.gguf`, `.pt`),
checkpoint mirrors (`results/v2/phase3/_runs_backup`, `_download`), and raw
Spider/CoNLL/Banking77 JSONLs, which remain available from their original
sources:

- Spider 1.0: https://yale-lily.github.io/spider (Kaggle mirror used in setup;
  166 SQLite databases; manifests/hashes in `data_audit.json` and
  `dev_subset_300_manifest.json`).
- CoNLL-2003: https://www.clips.uantwerpen.be/conll2003/ner/ (parquet mirror via
  `tomaarsen/conll2003`; audit in `results/v2/phase3_data_v2/tasks_audit.json`).
- BANKING77: https://github.com/PolyAI-LDN/task-specific-datasets
  (seed-locked 5,000-train sample and full 3,080-row test audit recorded in
  `tasks_audit.json`).

## Environment and pinning

- Evaluated qvac-fabric-llm.cpp revision:
  `6b83d2277393ac288dedeaabbef0d143a05cffbf`; `tools/provision_llamacpp.sh` now
  pins this commit by default (`QVAC_COMMIT` override) and applies the two
  committed patches before building `llama-cli`.
- Runtime observed for reported L4 runs: NVIDIA L4 (23,034 MiB) on Colab,
  Python 3.13, PyTorch `2.14.1+cu130`; local CPU tests use the versions resolved
  by `requirements.txt`. CPU model/RAM of the ephemeral Colab host was not
  logged (documented limitation for CPU TQ2_0 rows).
- Table regeneration:
  `python tools/make_paper_tables.py --results_dir results/v2 --out_dir docs/tables`
  (Tables 1–9), `python tools/phase3_report.py --results_dir results/v2 --out_dir docs/tables`
  (Tables 10–11), `python tools/check_paper_consistency.py --strict`.
- Paired Phase-3 stats: `python tools/phase3_paired_stats.py --results_dir results/v2`.
- Benchmark summary refresh (E111 valid-TTFT): `python tools/regenerate_benchmark_summaries.py --results_dir results/v2`.

A public archive (e.g., Zenodo/OSF DOI) still needs to be created by the
authors before journal submission; the bundle SHA-256 is recorded in
`results/v2/artifact_bundle_v2.tar.gz.manifest.json` after the final build.
