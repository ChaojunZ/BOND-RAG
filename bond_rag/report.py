import argparse,csv,math,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .runtime import read_rows,read_json,unique,digest,atomic_json

METRICS=('evidence_recall_at_k','all_recall_at_k','answer_em','answer_f1','mrr_at_k','client_recall','client_full_coverage','client_hit','pool_all_recall','pool_evidence_recall','pool_chunks','simulated_bytes','latency_sec','generation_sec','cloud_routing_ms','local_retrieval_wall_ms','fusion_ms')
COMPARE=('local_fingerprint','cloud_fingerprint','base_cloud_stats_sha','base_config_digest','native_signature','runtime_code','bond_rag_code','baseline_code','query_digest','profiles_sha','options','hashseed','top_k','answer_evaluated','n','latency_protocol','communication_protocol')
def write_csv(path,rows,empty_fields=()):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) or list(empty_fields)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def interval(d,seed=42):
    rng=np.random.default_rng(seed);d=np.asarray(d,float)
    means=np.concatenate([d[rng.integers(0,len(d),size=(500,len(d)))].mean(axis=1) for _ in range(20)])
    return np.quantile(means,[.025,.975]).tolist()


def compare(a,b):
    dif=[100*(a[q]['all_recall_at_k']-b[q]['all_recall_at_k']) for q in sorted(a)]
    lo,hi=interval(dif);wins=sum(v>0 for v in dif);losses=sum(v<0 for v in dif);n=wins+losses
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(delta_AR_pp=float(np.mean(dif)),CI_low_pp=lo,CI_high_pp=hi,wins=wins,losses=losses,p_raw=p)

def report(root,expect,require=(),budgets=()):
    root=Path(root);runs={};summary=[];audit=[];paired=[];ref=None;refrows=None
    for path in sorted(root.glob('B*_*.jsonl')):
        m=read_json(path.with_suffix('.manifest.json'));rows=unique(read_rows(path));key=(m['budget'],m['method'])
        if len(rows)!=expect or m['n']!=expect or key in runs:raise ValueError(f'Incomplete/duplicate run {path}')
        if any(r.get('run_id')!=digest(m) or r['budget']!=m['budget'] or r['mode']!=m['method'] or r['top_k']!=m['top_k'] or r['answer_evaluated']!=m['answer_evaluated'] or r['build_fingerprint']!=m['local_fingerprint'] or r['cloud_variant_build_id']!=m['cloud_variant_build_id'] or len(set(r['accessed_clients']))!=m['budget'] for r in rows.values()):raise ValueError(f'Row protocol mismatch: {path}')
        if ref is None:ref=m;refrows=rows
        elif any(m[k]!=ref[k] for k in COMPARE) or set(rows)!=set(refrows):raise ValueError(f'Incomparable manifests: {path}')
        for q,r in rows.items():
            if any(r[k]!=refrows[q][k] for k in ('question','gold_answer','support_titles','support_clients','profile_sha')):raise ValueError(f'Mismatched query/label {q}')
            if r['all_recall_at_k']>r['pool_all_recall'] or r['pool_all_recall']>r['client_full_coverage']:
                audit.append(dict(B=key[0],method=key[1],query_id=q,issues='nesting'))
        runs[key]=(m,rows)
        s=dict(B=key[0],method=key[1],alignment=m['alignment'],n=len(rows),answer_evaluated=m['answer_evaluated'])
        for k in METRICS:
            if k in next(iter(rows.values())):s[k]=sum(r[k] for r in rows.values())/len(rows)
        s['route_fail']=sum(not r['client_full_coverage'] for r in rows.values());s['pool_fail_after_route']=sum(r['client_full_coverage'] and not r['pool_all_recall'] for r in rows.values());s['rank_fail_after_pool']=sum(r['pool_all_recall'] and not r['all_recall_at_k'] for r in rows.values())
        summary.append(s)
    if not runs:raise ValueError(f'No runs in {root}')
    missing=[(b,m) for b in budgets for m in require if (b,m) not in runs]
    if missing:raise ValueError(f'Missing required runs: {missing}')
    for b in sorted({b for b,_ in runs}):
        if (b,'bond_rag') in runs:
            _, ar = runs[b,'bond_rag']
            for (bb,m),(_,zr) in sorted(runs.items()):
                if bb==b and m!='bond_rag':
                    paired.append(dict(B=b,reference='bond_rag',comparison=m,**compare(ar,zr)))

    prev=0.
    for i,r in enumerate(sorted(paired,key=lambda x:x['p_raw'])):
        prev=max(prev,min(1.,r['p_raw']*(len(paired)-i)));r['p_holm_dataset']=prev
    write_csv(root/'summary.csv',summary);write_csv(root/'paired_seed.csv',paired,('B','reference','comparison','delta_AR_pp'));write_csv(root/'audit.csv',audit,('B','method','query_id','issues'))
    atomic_json(root/'report.json',{'runs':summary,'paired_seed':paired,'audit_failures':len(audit), 'protocol':{k:ref[k] for k in ('bond_rag_code','baseline_code','native_signature','options','hashseed','top_k','answer_evaluated','n','latency_protocol','communication_protocol')}})
    if audit:raise RuntimeError(f'{len(audit)} audit failures; see {root}/audit.csv. Do not interpret affected comparisons.')
    print(f'{root}: {len(runs)} runs, zero audit issues')
    return summary

def dataset_summary(roots,out):
    all_rows={};protocol=None;out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    for dataset,root in roots:
        data=read_json(Path(root)/'report.json')
        if data['audit_failures']:raise RuntimeError(f'Audit failed {root}')
        if protocol is None:protocol=data['protocol']
        elif data['protocol']!=protocol:raise RuntimeError(f'Cross-dataset protocol mismatch: {root}')
        all_rows[dataset]={(r['B'],r['method']):r for r in data['runs']}
    datasets=list(all_rows);order=['random','dense_centroid','ragroute','mkp_qa','ragspot_full','fedgrag_route','resllm','bond_rag']
    keys=sorted({k for data in all_rows.values() for k in data},key=lambda k:(k[0],order.index(k[1]) if k[1] in order else len(order),k[1]));rows=[]
    for b,m in keys:
        r={'B':b,'Method':m}
        for d in datasets:
            s=all_rows[d].get((b,m),{})
            for metric,label in zip(METRICS[:4],('R@5','AR@5','EM','F1')):r[f'{d} {label}']=round(100*s[metric],2) if metric in s else ''
        rows.append(r)
    write_csv(out,rows)
    heads=['B','Method',*[f'{d} {m}' for d in datasets for m in ('R@5','AR@5','EM','F1')]]
    out.with_suffix('.md').write_text('| '+' | '.join(heads)+' |\n| '+' | '.join(['---']*len(heads))+' |\n'+'\n'.join('| '+' | '.join('—' if r[h]=='' else f'{r[h]:.2f}' if isinstance(r[h],float) else str(r[h]) for h in heads)+' |' for r in rows)+'\n',encoding='utf-8')
    print('Dataset summaries:',out,out.with_suffix('.md'))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('audit');s.add_argument('root');s.add_argument('--expect',type=int,default=300);s.add_argument('--require',nargs='*',default=[]);s.add_argument('--budgets',nargs='*',type=int,default=[])
    s=sub.add_parser('summary');s.add_argument('--dataset',action='append',nargs=2,required=True,metavar=('NAME','ROOT'));s.add_argument('--out',required=True)
    a=p.parse_args()
    if a.cmd=='audit':report(a.root,a.expect,a.require,a.budgets)
    else:dataset_summary(a.dataset,a.out)
