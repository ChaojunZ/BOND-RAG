import argparse, json, random, hashlib
from pathlib import Path
from .core import records_jsonl

def read_examples(dataset,path):
    d=json.loads(Path(path).read_text(encoding='utf8'))
    if isinstance(d,dict):d=d.get('data',d.get('validation',[]))
    if not isinstance(d,list):raise ValueError('Raw dataset must decode to list')
    return d

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['hotpot','2wiki'],required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--prepared',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--count',type=int,default=1500)
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    tests=records_jsonl(Path(a.prepared)/'queries.jsonl')
    testids={r['query_id'] for r in tests}
    normalized_test={' '.join(r['question'].lower().split()) for r in tests}
    samples=[];seen=set()
    for r in read_examples(a.dataset,a.source):
        qid=str(r.get('_id',r.get('id','')));question=str(r.get('question',''))
        n=' '.join(question.lower().split())
        if not qid or not question or qid in testids or n in normalized_test or n in seen:continue
        seen.add(n);samples.append({'query_id':qid,'question':question})
    random.Random(a.seed).shuffle(samples)
    if len(samples)<a.count:
        raise ValueError(f'Only {len(samples)} non-overlapping source queries; need {a.count}')
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf8') as f:
        for row in samples[:a.count]:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    from bond_rag.runtime import digest
    prepared=Path(a.prepared)
    metadata={
        'dataset':a.dataset,'seed':a.seed,'count':a.count,
        'source_sha256':hashlib.sha256(Path(a.source).read_bytes()).hexdigest(),
        'prepared_manifest_sha256':hashlib.sha256((prepared/'manifest.json').read_bytes()).hexdigest(),
        'test_digest':digest([(r['query_id'],r['question']) for r in tests]),
        'training_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'Prepared {a.count} training queries disjoint from {len(tests)} evaluation questions: {output}')

if __name__=='__main__':main()
