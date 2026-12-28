from types import SimpleNamespace
import json
import pytest
from bond_rag_core.reader import parse_reader
from bond_rag_core.evaluation import per_question,summarize,answer_f1,aggregate_files
from bond_rag_core.config import load_config
from bond_rag_core.utils import jsonl_write


def make_data():
    q={'query_id':'a','question':'Q?','answer':'Paris','support_titles':['Doc A','Doc B'],'support_clients':['client-00','client-01']}
    p=SimpleNamespace(ranked_titles=['Doc A','Doc X'],answer='Paris',selected_clients=['client-00','client-02'],evidence=[],metadata={
        'pool_titles':['Doc A','Doc B','Doc X'],'accessed_clients':['client-00','client-02'],
        'mode':'routed','simulated_bytes':1234,'message_count':4,'online_total_ms':1500,
        'generation_ms':200,'router_coverage':.8,'router_uncertainty':.2})
    return q,p


def test_doc_metrics_not_chunk_count():
    q,p=make_data();r=per_question(q,p)
    assert r['evidence_recall_at_k']==.5
    assert r['all_recall_at_k']==0
    assert r['pool_all_recall']==1
    assert r['client_recall']==.5
    assert r['client_full_coverage']==0
    assert r['answer_em']==1


def test_all_gold_complete():
    q,p=make_data();p.ranked_titles=['Doc B','Doc A'];p.metadata['accessed_clients']=['client-00','client-01']
    r=per_question(q,p)
    assert r['all_recall_at_k']==1
    assert r['mrr_at_k']==1
    assert r['client_full_coverage']==1


def test_reader_strict_json():
    r=parse_reader('{"answer":"yes","sufficient":true,"evidence_refs":[1,2]}')
    assert r.answer=='yes' and r.evidence_refs==[1,2]
    assert parse_reader('not json').answer=='insufficient evidence'


def test_em_f1():
    assert answer_f1('The Paris','Paris')==1.
    assert answer_f1('Paris','London')==0.


def test_summary():
    q,p=make_data();r=per_question(q,p);r['top_k']=5
    s=summarize([r,r]);assert s['n']==2 and s['top_k']==5
    assert s['simulated_bytes']==1234


def test_compare_requires_same_queries(tmp_path):
    q,p=make_data();r=per_question(q,p);r['top_k']=5
    r2=dict(r,query_id='different')
    jsonl_write(tmp_path/'a.jsonl',[r]);jsonl_write(tmp_path/'b.jsonl',[r2])
    with pytest.raises(ValueError):aggregate_files([tmp_path/'a.jsonl',tmp_path/'b.jsonl'],tmp_path/'c.csv')


def test_config_unknown_field(tmp_path):
    conf=tmp_path/'conf.yaml';conf.write_text('data:\n  seed: 42\n  mystery_key: 1\n')
    with pytest.raises(ValueError):load_config(conf)


def test_config_budget(tmp_path):
    conf=tmp_path/'conf.yaml';conf.write_text('data:\n  num_clients: 3\nretrieval:\n  max_clients: 4\n')
    with pytest.raises(ValueError):load_config(conf)
