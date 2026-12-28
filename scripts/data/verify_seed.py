#!/usr/bin/env python3
import argparse, json
from collections import Counter
from pathlib import Path
from bond_rag_core.config import load_config
from bond_rag_core.utils import json_load

def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args()
    c=load_config(a.config);root=Path(c.data.prepared_dir);m=json_load(root/"manifest.json")
    for k,v in (("seed",c.data.seed),("num_queries",300),("num_clients",10),("partition","random")):
        if m.get(k)!=v:raise RuntimeError(f"Prepared manifest mismatch {k}: {m.get(k)} != {v}")
    qs=rows(root/"queries.jsonl")
    if len(qs)!=300 or len({q["query_id"] for q in qs})!=300:raise RuntimeError("Expected 300 unique query IDs")
    owner={};docs={}
    for i in range(10):
        cid=f"client-{i:02d}"
        for d in rows(root/f"{cid}.documents.jsonl"):
            title=str(d["title"])
            if title in owner:raise RuntimeError(f"Duplicate document across clients: {title}")
            owner[title]=cid;docs[title]=d
    for q in qs:
        context=set(q["context_titles"]);support=set(q["support_titles"])
        if not support or not support.issubset(context) or not context.issubset(owner):
            raise RuntimeError(f"Invalid context/support document mapping: {q['query_id']}")
        actual_doc={t:owner[t] for t in context}
        if q.get("document_clients")!=actual_doc:raise RuntimeError(f"document_clients mismatch: {q['query_id']}")
        actual_support=sorted({owner[t] for t in support})
        if q.get("support_clients")!=actual_support:raise RuntimeError(f"support_clients mismatch: {q['query_id']}")
    print(json.dumps({"seed":c.data.seed,"queries":len(qs),"documents":len(docs),
        "docs_per_client":dict(Counter(owner.values())),
        "support_split_rate":sum(len(q["support_clients"])>=2 for q in qs)/len(qs),
        "status":"PASS"},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
