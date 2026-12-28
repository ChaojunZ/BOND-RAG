import argparse,json
from pathlib import Path
from bond_rag.runtime import digest,read_rows,atomic_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--prepared',type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    key=f'{a.dataset}:{a.seed}'
    expected=json.loads((root/'reproducibility/expected_runs.json').read_text())[key]
    rows=read_rows(a.prepared/'queries.jsonl')
    if len(rows)!=expected['n'] or digest(rows)!=expected['query_digest']:
        raise RuntimeError(f'Prepared query digest does not match the experiment manifest: {key}')
    owners={}
    for i in range(10):
        cid=f'client-{i:02d}'
        for row in read_rows(a.prepared/f'{cid}.documents.jsonl'):
            doc_id=row['doc_id']
            if doc_id in owners:raise RuntimeError(f'Duplicate document {doc_id}')
            owners[doc_id]=cid
    atomic_json(a.prepared/'client_partitions.json',owners)
    print(f'Verified {key}: {len(rows)} queries, {len(owners)} documents')
if __name__=='__main__':main()
