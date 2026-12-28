import json
from pathlib import Path
import pytest
from bond_rag_core.data import prepare_hotpot
from bond_rag_core.utils import jsonl_read


def synthetic(path: Path, n=8):
    data=[]
    for i in range(n):
        data.append({'_id':str(i),'question':f'Who wrote Work {i}?','answer':f'Writer{i}',
          'type':'bridge','level':'medium',
          'context':[[f'Book{i}',[f'Book {i} has writer {i}.']],
                    [f'Writer{i}',[f'Writer{i} is in London.']],
                    [f'Distractor{i}',[f'A different item {i}.']]],
          'supporting_facts':[[f'Book{i}',0],[f'Writer{i}',0]]})
    path.write_text(json.dumps(data));return data


def test_random_is_deterministic_and_balanced(tmp_path):
    f=tmp_path/'in.json';synthetic(f)
    a=prepare_hotpot(f,tmp_path/'a',6,4,42,'random')
    b=prepare_hotpot(f,tmp_path/'b',6,4,42,'random')
    assert a['client_document_counts']==b['client_document_counts']
    assert max(a['client_document_counts'].values())-min(a['client_document_counts'].values())<=1
    assert jsonl_read(tmp_path/'a/queries.jsonl')==jsonl_read(tmp_path/'b/queries.jsonl')
    assert all(len(q['support_clients'])>=1 for q in jsonl_read(tmp_path/'a/queries.jsonl'))


def test_gold_not_used_in_random_partition(tmp_path):
    f=tmp_path/'in.json';items=synthetic(f)
    a=prepare_hotpot(f,tmp_path/'a',8,4,42,'random')
    for ex in items:ex['supporting_facts']=[[f'Distractor{ex["_id"]}',0]]
    f.write_text(json.dumps(items))
    b=prepare_hotpot(f,tmp_path/'b',8,4,42,'random')
    assert a['client_document_counts']==b['client_document_counts']
    aa={title:cid for cid in [f'client-{i:02d}' for i in range(4)] for row in jsonl_read(tmp_path/'a'/f'{cid}.documents.jsonl') for title in [row['title']]}
    bb={title:cid for cid in [f'client-{i:02d}' for i in range(4)] for row in jsonl_read(tmp_path/'b'/f'{cid}.documents.jsonl') for title in [row['title']]}
    assert aa==bb


def test_support_cut_explicit_stress(tmp_path):
    f=tmp_path/'in.json';synthetic(f)
    m=prepare_hotpot(f,tmp_path/'out',8,4,42,'support_cut')
    assert 'Gold' in m['warning']
    assert m['support_split_rate']>=0


def test_bad_sample_rejected(tmp_path):
    f=tmp_path/'in.json';synthetic(f,2)
    with pytest.raises(ValueError):prepare_hotpot(f,tmp_path/'out',3,4,42)


def test_same_sample_order_as_v060(tmp_path):
    import random
    f=tmp_path/'in.json';synthetic(f,9)
    prepare_hotpot(f,tmp_path/'out',3,3,42,'random')
    indices=list(range(9));random.Random(42).shuffle(indices)
    assert [r['query_id'] for r in jsonl_read(tmp_path/'out/queries.jsonl')]==list(map(str,indices[:3]))
