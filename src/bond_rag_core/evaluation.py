from __future__ import annotations
import csv
import json
import math
import re
import string
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from .utils import jsonl_read, json_dump
from .utils import evidence_title as chunk_title


def norm(s):
    s=str(s).lower().translate(str.maketrans('','',string.punctuation))
    s=re.sub(r'\b(a|an|the)\b',' ',s)
    return ' '.join(s.split())


def answer_f1(a,b):
    a,b=norm(a).split(),norm(b).split()
    if not a or not b: return float(a==b)
    common=sum((Counter(a)&Counter(b)).values())
    return 2*common/(len(a)+len(b)) if common else 0.


def summarize(rows):
    if not rows:return {'n':0}
    keys=['evidence_recall_at_k','all_recall_at_k','pool_evidence_recall',
          'pool_all_recall','mrr_at_k','client_recall','client_full_coverage',
          'client_hit','num_clients_accessed','simulated_bytes','messages_sent',
          'latency_sec','generation_sec']
    if any(r.get('answer_evaluated') for r in rows):keys+=['answer_em','answer_f1']
    result={'n':len(rows),'top_k':rows[0]['top_k'],'answer_evaluated':bool(rows[0].get('answer_evaluated')),
            'communication_measurement':'simulated_serialized_json_bytes',
            'mode':rows[0]['mode']}
    for k in keys:
        vals=[float(x[k]) for x in rows if k in x and x[k] is not None]
        if vals:result[k]=sum(vals)/len(vals)
    durations=sorted(float(r['latency_sec']) for r in rows)
    result['p50_latency_sec']=durations[round(.50*(len(durations)-1))]
    result['p95_latency_sec']=durations[math.ceil(.95*(len(durations)-1))]
    result['full_support_questions']=sum(r['all_recall_at_k']==1 for r in rows)
    return result


def per_question(query, pred, no_answer=False):
    gold=set(query['support_titles'])
    pool=set(pred.metadata['pool_titles'])
    final=list(pred.ranked_titles)
    found=gold&set(final)
    client_gold=set(query['support_clients'])
    chosen=set(pred.metadata['accessed_clients'])
    recall=len(found)/len(gold) if gold else 1.
    pool_recall=len(gold&pool)/len(gold) if gold else 1.
    mrr=next((1./(i+1) for i,t in enumerate(final) if t in gold),0.)
    result={
        'query_id':query['query_id'],'question':query['question'],'mode':pred.metadata['mode'],
        'gold_answer':query['answer'],'pred_answer':pred.answer,
        'support_titles':sorted(gold),'retrieved_titles':final,
        'pool_titles':sorted(pool),'support_clients':sorted(client_gold),
        'selected_clients':pred.selected_clients,'accessed_clients':pred.metadata['accessed_clients'],
        'top_k':len(final),
        'evidence_recall_at_k':recall,'all_recall_at_k':float(gold.issubset(final)),
        'mrr_at_k':mrr,'pool_evidence_recall':pool_recall,
        'pool_all_recall':float(gold.issubset(pool)),
        'client_recall':len(client_gold&chosen)/len(client_gold) if client_gold else 1.,
        'client_full_coverage':float(client_gold.issubset(chosen)),
        'client_hit':float(bool(client_gold&chosen)),
        'num_clients_accessed':len(chosen),
        'simulated_bytes':pred.metadata['simulated_bytes'],
        'messages_sent':pred.metadata['message_count'],
        'latency_sec':pred.metadata['online_total_ms']/1000,
        'generation_sec':pred.metadata['generation_ms']/1000,
        'router_coverage':pred.metadata['router_coverage'],
        'router_uncertainty':pred.metadata['router_uncertainty'],
        'answer_evaluated':not no_answer,
        'sources':{x:sum(e.source==x for e in pred.evidence) for x in sorted({e.source for e in pred.evidence})},
    }
    if not no_answer:
        result['answer_em']=float(norm(pred.answer)==norm(query['answer']))
        result['answer_f1']=answer_f1(pred.answer,query['answer'])
    return result


def write_jsonl_line(fp,row):
    fp.write(json.dumps(row,ensure_ascii=False)+'\n');fp.flush()


def aggregate_files(files,output):
    data={}
    for f in files:
        rows=jsonl_read(f)
        if not rows:raise ValueError('Empty results '+str(f))
        for r in rows:
            if r['query_id'] in data.get(str(f),{}):raise ValueError('Duplicate query id')
        data[str(f)]={r['query_id']:r for r in rows}
    ref_ids=set(next(iter(data.values())))
    if any(set(v)!=ref_ids for v in data.values()):
        raise ValueError('Result sets use different query IDs; do not compare unmatched runs')
    ref_fingerprints={r.get('build_fingerprint') for r in next(iter(data.values())).values()}
    if len(ref_fingerprints)>1:raise ValueError('Mixed build signatures inside a run')
    ref_labels={k:(r['gold_answer'],tuple(sorted(r['support_titles']))) for k,r in next(iter(data.values())).items()}
    for filename,rows in data.items():
        if {r.get('build_fingerprint') for r in rows.values()}!=ref_fingerprints:
            raise ValueError(f'Incomparable corpus/index signatures: {filename}')
        if any(ref_labels[q]!=(r['gold_answer'],tuple(sorted(r['support_titles']))) for q,r in rows.items()):
            raise ValueError(f'Mismatched Gold labels: {filename}')
    stats={f:summarize(list(v.values())) for f,v in data.items()}
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    fields=['name','n','evidence_recall_at_k','all_recall_at_k','pool_evidence_recall','pool_all_recall','client_full_coverage','answer_em','answer_f1','num_clients_accessed','simulated_bytes','latency_sec']
    with out.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader()
        for f,s in stats.items():w.writerow({**{k:s.get(k) for k in fields},'name':Path(f).stem})
    json_dump(out.with_suffix('.json'),stats)
    return stats
