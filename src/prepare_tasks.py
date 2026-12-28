#!/usr/bin/env python3
"""Phase-3 (Contribution B): multi-task transfer data preparation.

Spec §9.2: test whether the ternary LoRA recipe (rank 4 / attention-only /
lr 1e-4) is a *ternary-model property* or a *Text-to-SQL artifact*.

Tasks
  extraction      CoNLL-2003 NER rendered as JSON generation:
                  sentence -> {"entities":[{"type":T,"text":S}, ...]}
                  metric: entity-level precision/recall/F1 (exact span+type)
  classification  Banking77 intent classification:
                  query -> exact label string (all 77 labels in the prompt)
                  metric: accuracy (exact match after normalisation)

The prompt skeleton mirrors Spider's discipline (task / schema / input /
output) so the same completion-only masking applies unchanged.

Design notes
  * The pure conversion + scoring functions take plain Python data, so they
    are unit-testable offline (no dataset download, no GPU).
  * Loaders try HuggingFace first and fail with an actionable message; the
    spec's fallbacks (MIT-Restaurant slot filling, TREC-50/AG-News) plug in at
    the same interface.
  * Dataset sizes are printed and recorded at build time, never assumed
    (spec §9.2 requires the data audit to correct the table).
"""
import argparse
import json
import os
import random
import re

TASK_TEMPLATE = (
    "### Task: {task}\n\n"
    "### Schema:\n{schema}\n\n"
    "### Input:\n{input}\n\n"
    "### Output:\n"
)
RESPONSE_TEMPLATE = "\n### Output:\n"

EXT_TASK = ("Extract named entities from the sentence. Return JSON with an "
            "\"entities\" list; each item has \"type\" and \"text\". "
            "Entity types: PER, ORG, LOC, MISC.")
EXT_SCHEMA = ('{"entities": [{"type": "PER|ORG|LOC|MISC", "text": "<exact surface string>"}]}')
CLS_TASK = "Classify the customer query into exactly one of the intents below."
OUTPUT_TEMPLATE = "### Output:\n"

# ---------------------------------------------------------------------------
# Extraction (CoNLL-2003 -> JSON)
# ---------------------------------------------------------------------------

def _tokens_to_text(tokens):
    """Detokenise (CoNLL tokens are pre-split)."""
    out = ""
    for tok in tokens:
        if not out:
            out = tok
        elif tok in ".,;:!?)]}'\"%":
            out += tok
        elif out.endswith(("(", "/", "[", "{", "'", '"')):
            out += tok
        else:
            out += " " + tok
    return out


def spans_to_entities(tokens, tags):
    """Convert BIO tags to [{"type","text"}] spans (pure).

    CoNLL-2003 tags look like B-PER / I-PER / O (and the legacy I-<TYPE>
    continuation form). Adjacent same-type spans are merged; a B- tag always
    starts a new entity.
    """
    ents, cur, cur_type = [], [], None
    for tok, tag in zip(tokens, tags):
        if isinstance(tag, int):          # HF integer class ids
            continue
        if tag == "O" or tag == "":
            if cur:
                ents.append({"type": cur_type, "text": _tokens_to_text(cur)})
            cur, cur_type = [], None
            continue
        prefix, _, etype = tag.partition("-")
        if prefix == "B":
            if cur:
                ents.append({"type": cur_type, "text": _tokens_to_text(cur)})
            cur, cur_type = [tok], etype
        else:                              # I- (or bare type)
            if cur and etype == cur_type:
                cur.append(tok)
            else:                          # I- opening without B-
                if cur:
                    ents.append({"type": cur_type, "text": _tokens_to_text(cur)})
                cur, cur_type = [tok], etype
    if cur:
        ents.append({"type": cur_type, "text": _tokens_to_text(cur)})
    return ents


def format_extraction_example(tokens, tags):
    """Return the dict the trainers consume: prompt/text/gold."""
    text = _tokens_to_text(tokens)
    gold = json.dumps({"entities": spans_to_entities(tokens, tags)},
                      ensure_ascii=False, sort_keys=True)
    prompt = TASK_TEMPLATE.format(task=EXT_TASK, schema=EXT_SCHEMA, input=text)
    return {"prompt": prompt, "text": prompt + gold,
            "gold": gold, "input_text": text, "task": "extraction"}


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_extraction_prediction(generated: str):
    """Parse a model's JSON answer -> list of entities, or None if invalid."""
    if not generated:
        return None
    m = _JSON_OBJ.search(generated)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    ents = obj.get("entities") if isinstance(obj, dict) else None
    if not isinstance(ents, list):
        return None
    out = []
    for e in ents:
        if isinstance(e, dict) and "type" in e and "text" in e:
            out.append({"type": str(e["type"]).strip().upper(),
                        "text": str(e["text"]).strip()})
    return out


def _norm_ent(e):
    return (e["type"].upper(), " ".join(e["text"].split()))


def entity_prf(gold, pred):
    """Entity-level precision/recall/F1 with exact span+type matching."""
    g = {_norm_ent(e) for e in gold}
    p = {_norm_ent(e) for e in pred} if pred is not None else set()
    tp = len(g & p)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"tp": tp, "n_gold": len(g), "n_pred": len(p),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}


def entity_micro_prf(golds, preds):
    """Micro-averaged entity P/R/F1 over a set of sentences (E84).

    Per-sentence macro averaging understated a perfect model: an all-O sentence
    has empty gold and empty pred, so entity_prf([], []) returns f1 = 0.0 and a
    perfect prediction on a mix of sentences scored ~0.5 instead of 1.0.
    Micro aggregation counts TP/FP/FN over the whole test set, which is what
    seqeval-style entity F1 reports.
    """
    tp = fp = fn = 0
    for g, p in zip(golds, preds):
        gs = {_norm_ent(e) for e in g}
        ps = {_norm_ent(e) for e in p} if p is not None else set()
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "entity_f1": round(f1, 4)}


# ---------------------------------------------------------------------------
# Classification (Banking77)
# ---------------------------------------------------------------------------

def format_classification_example(query, label, labels):
    """Query -> exact label string; all labels enumerated in the schema."""
    schema = "One of: " + ", ".join(labels)
    prompt = TASK_TEMPLATE.format(task=CLS_TASK, schema=schema, input=query)
    return {"prompt": prompt, "text": prompt + label,
            "gold": label, "input_text": query, "task": "classification"}


def normalize_label(s):
    return re.sub(r"[\s_]+", " ", str(s).strip().lower())


def parse_classification_prediction(generated: str, labels):
    """Match the first label that appears in the output (normalised)."""
    if not generated:
        return None
    gen = normalize_label(generated.split("\n")[0])
    best = None
    for lab in labels:
        nl = normalize_label(lab)
        if nl and nl in gen:
            if best is None or len(nl) > len(normalize_label(best)):
                best = lab
    return best


def classification_accuracy(pairs):
    """pairs: [(gold, pred)] -> accuracy dict."""
    ok = sum(1 for g, p in pairs if p is not None and normalize_label(g) == normalize_label(p))
    return {"correct": ok, "total": len(pairs),
            "accuracy": round(ok / len(pairs), 4) if pairs else 0.0}


# ---------------------------------------------------------------------------
# Dataset loaders (network; called only by the CLI)
# ---------------------------------------------------------------------------

CONLL_CANDIDATES = [
    # E46: datasets >=3 removed loading-script support, and the canonical
    # "conll2003" repo is script-based, so it raises on any current Colab.
    # These mirrors are parquet, verified to load on datasets 5.0.1 with the
    # real splits (14041/3250/3453).
    ("tomaarsen/conll2003", {}),
    ("conll2003", {"revision": "refs/convert/parquet"}),
    ("conll2003", {"trust_remote_code": True}),
]


def load_conll2003():
    """Load CoNLL-2003, trying parquet mirrors before script-based repos."""
    from datasets import load_dataset
    errors = []
    for name, kw in CONLL_CANDIDATES:
        try:
            ds = load_dataset(name, **kw)
            print(f"[conll2003] loaded {name} {kw or ''} "
                  f"splits={ {k: len(v) for k, v in ds.items()} }")
            return ds
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name} {kw or ''}: {type(exc).__name__}: {exc}")
    raise SystemExit(
        "conll2003 unavailable from every candidate:\n  "
        + "\n  ".join(errors)
        + "\nFallback per spec §9.2: MIT-Restaurant slot filling, or supply a "
          "JSONL with {'tokens': [...], 'tags': [...]}."
    )


def load_banking77():
    from datasets import load_dataset
    try:
        return load_dataset("PolyAI/banking77")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"banking77 unavailable: {type(exc).__name__}: {exc}\n"
            "Fallback per spec §9.2: TREC-50 or AG-News via --classification_jsonl."
        )


def write_jsonl(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extraction_rows(examples, label_names, n, rng, drop_all_o=False):
    """Sample ``n`` CoNLL examples into prompt/gold rows.

    All-``O`` sentences are kept by default: they are the negatives that teach
    the empty answer, and the official test split contains them. ``drop_all_o``
    reproduces the old biased behaviour (E53). Returns ``(rows, n_dropped)``.
    """
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    rows, skipped = [], 0
    for i in idx[:n]:
        ex = examples[i]
        tags = [label_names[t] if isinstance(t, int) else t
                for t in ex["ner_tags"]]
        if all(t == "O" for t in tags) and drop_all_o:
            skipped += 1
            continue
        rows.append(format_extraction_example(ex["tokens"], tags))
    return rows, skipped


def _seeded_indices(n_total, n, seed):
    """Sorted deterministic random sample of n indices from range(n_total)."""
    if n is None or int(n) >= int(n_total):
        return list(range(int(n_total)))
    n = int(n)
    if n < 0:
        raise ValueError("sample size must be non-negative")
    rng = random.Random(int(seed))
    return sorted(rng.sample(range(int(n_total)), n))


def main():
    ap = argparse.ArgumentParser(description="Build Phase-3 multi-task data")
    ap.add_argument("--output_dir", default="/content/data")
    ap.add_argument("--max_train", type=int, default=5000)
    ap.add_argument("--max_test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_all_o", action="store_true",
                    help="drop sentences with no entities (biased: the model "
                         "then never learns the empty answer). Default keeps "
                         "them, matching the official CoNLL test split (E53).")
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)
    audit = {}

    # --- extraction --- (unchanged sampling; existing completed runs valid)
    ds = load_conll2003()
    labels = ds["train"].features["ner_tags"].feature.names
    tr, sk_tr = extraction_rows(list(ds["train"]), labels, args.max_train, rng,
                                drop_all_o=args.drop_all_o)
    te, sk_te = extraction_rows(list(ds["test"]), labels, args.max_test, rng,
                                drop_all_o=args.drop_all_o)
    write_jsonl(tr, os.path.join(args.output_dir, "extraction_train.jsonl"))
    write_jsonl(te, os.path.join(args.output_dir, "extraction_test.jsonl"))
    audit["extraction"] = {"train": len(tr), "test": len(te),
                           "all_O_dropped": [sk_tr, sk_te],
                           "all_O_policy": ("dropped" if args.drop_all_o else
                                            "kept (negatives; matches CoNLL eval)"),
                           "entity_types": sorted({e["type"] for r in tr
                                                   for e in json.loads(r["gold"])["entities"]})}

    # --- classification ---
    # E110: Banking77 is ordered by label; slicing [:n] covered only a subset
    # of intents (40/77 train, 25/77 test). Use a seed-locked random sample of
    # 5000 train rows and the FULL 3080-row test split per spec section 9.2.
    b = load_banking77()
    cats = b["train"].features["label"].names

    def cls_rows(split, n, seed):
        idx = _seeded_indices(len(b[split]), n, seed)
        return [format_classification_example(b[split][i]["text"],
                                              cats[b[split][i]["label"]], cats)
                for i in idx]

    ctr = cls_rows("train", args.max_train, args.seed)
    cte = cls_rows("test", None, args.seed)
    n_train_labels = len({r["gold"] for r in ctr})
    n_test_labels = len({r["gold"] for r in cte})
    if n_train_labels != len(cats) or n_test_labels != len(cats):
        raise SystemExit(
            f"Banking77 sampling coverage failure: train sees {n_train_labels}/"
            f"{len(cats)} labels, test sees {n_test_labels}/{len(cats)}; "
            "refusing to write biased task data")
    write_jsonl(ctr, os.path.join(args.output_dir, "classification_train.jsonl"))
    write_jsonl(cte, os.path.join(args.output_dir, "classification_test.jsonl"))
    audit["classification"] = {"train": len(ctr), "test": len(cte),
                               "n_labels": len(cats),
                               "sampling_seed": int(args.seed),
                               "train_sampling": "seeded random sample",
                               "test_sampling": "full test split",
                               "n_train_labels_seen": n_train_labels,
                               "n_test_labels_seen": n_test_labels}

    def _sha(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    audit["files_sha256"] = {
        name: _sha(os.path.join(args.output_dir, name))
        for name in ("extraction_train.jsonl", "extraction_test.jsonl",
                     "classification_train.jsonl", "classification_test.jsonl")
    }
    with open(os.path.join(args.output_dir, "tasks_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
