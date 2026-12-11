import json
import os

p = "/content/runs/bitnet_r4_all_lr1e4/eval_history.json"
data = json.load(open(p)) if os.path.isfile(p) else None
print("REEVAL_JSON:", json.dumps(data, ensure_ascii=True))

# also the resolved sample provenance, to prove what the 100 examples were
man = "/content/data/sample_manifest.json"
if os.path.isfile(man):
    m = json.load(open(man))
    print("MANIFEST:", json.dumps({k: m.get(k) for k in
                                   ("source_split", "size", "seed", "stratified")},
                                  ensure_ascii=True))
audit = "/content/data/data_audit.json"
if os.path.isfile(audit):
    a = json.load(open(audit))
    print("AUDIT:", json.dumps({k: a.get(k) for k in ("train", "val", "dev", "sample")},
                               ensure_ascii=True))
