import hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
paths=['data/raw/hotpot_dev_distractor_v1.json','data/raw/2wiki/dev.json','data/raw/emanual_ragbench/train-00000-of-00001.parquet','data/raw/emanual_ragbench/test-00000-of-00001.parquet']
hashes={}
for rel in paths:
    p=root/rel
    if not p.is_file():raise FileNotFoundError(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    hashes[rel]=h.hexdigest()
    print(rel,hashes[rel])
out=root/'data/raw/download_sha256.json'
if out.is_file() and json.loads(out.read_text())!=hashes:raise RuntimeError('Downloaded inputs differ from the previously recorded input files')
out.write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')
