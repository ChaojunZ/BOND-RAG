#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--output",required=True);p.add_argument("--seed",type=int,required=True);a=p.parse_args()
    out=Path(a.output);meta=out.with_suffix(".metadata.json")
    if not out.is_file() or not meta.is_file():raise FileNotFoundError(f"Missing converted dataset or metadata: {out}")
    m=json.loads(meta.read_text(encoding="utf-8"));rows=json.loads(out.read_text(encoding="utf-8"))
    raw_sha=hashlib.sha256(Path(a.input).read_bytes()).hexdigest()
    if m.get("seed")!=a.seed or m.get("n_queries")!=300 or m.get("raw_sha256")!=raw_sha or len(rows)!=300:
        raise RuntimeError(f"Converted data seed/source mismatch: {out}")
    print(f"Verified converted {out}: 300 queries, seed={a.seed}")
if __name__=="__main__":main()
