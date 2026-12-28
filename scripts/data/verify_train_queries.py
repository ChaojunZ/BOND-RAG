#!/usr/bin/env python3
import argparse,hashlib,json,sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.core import records_jsonl
from baselines.adapters.common import strict_train
from bond_rag.runtime import digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True);p.add_argument("--source",required=True)
    p.add_argument("--prepared",required=True);p.add_argument("--train",required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--count",type=int,default=1500)
    a=p.parse_args()
    prepared=Path(a.prepared);train=Path(a.train);meta=train.with_suffix(".metadata.json")
    if not train.is_file() or not meta.is_file():raise FileNotFoundError("Training query file and its metadata sidecar are both required.")
    m=json.loads(meta.read_text(encoding="utf-8"));tests=records_jsonl(prepared/"queries.jsonl");tr=records_jsonl(train)
    strict_train(tests,tr)
    expected={
      "dataset":a.dataset,"seed":a.seed,"count":a.count,
      "source_sha256":hashlib.sha256(Path(a.source).read_bytes()).hexdigest(),
      "prepared_manifest_sha256":hashlib.sha256((prepared/"manifest.json").read_bytes()).hexdigest(),
      "test_digest":digest([(r["query_id"],r["question"]) for r in tests]),
      "training_sha256":hashlib.sha256(train.read_bytes()).hexdigest(),
    }
    if m!=expected or len(tr)!=a.count:raise RuntimeError(f"Training-query metadata mismatch: {train}")
    print(f"Verified {len(tr)} disjoint training queries: {train}")
if __name__=="__main__":main()
