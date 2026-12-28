import argparse,csv,json
from pathlib import Path
from .core import records_jsonl
from bond_rag_core.evaluation import summarize

def main():
    a=argparse.ArgumentParser()
    a.add_argument('result_dirs',nargs='+')
    a.add_argument('--out',default='results/baselines/overall.csv')
    args=a.parse_args()
    files=[]
    for value in args.result_dirs:
        p=Path(value)
        files.extend(sorted(p.glob('*.jsonl')) if p.is_dir() else [p])
    table=[];reference={}
    for file in files:
        rows=records_jsonl(file)
        if not rows:continue
        ids={r['query_id'] for r in rows}
        if len(ids)!=len(rows):raise RuntimeError('Duplicate IDs '+str(file))
        fingerprint={r.get('build_fingerprint') for r in rows}
        if len(fingerprint)!=1:raise RuntimeError('Mixed fingerprint '+str(file))
        sig={r['query_id']:(r['gold_answer'],tuple(sorted(r['support_titles']))) for r in rows}
        key=(str(file.parent),list(fingerprint)[0],len(rows))
        if key in reference and reference[key]!=sig:
            raise RuntimeError('Query/GOLD mismatch within dataset '+str(file))
        reference[key]=sig
        summary=summarize(rows)
        table.append({'file':str(file),'dataset_dir':str(file.parent),'method':summary['mode'],
                      'budget':summary['num_clients_accessed'],'all_recall_at_5':summary['all_recall_at_k'],
                      'client_full_coverage':summary['client_full_coverage'],'EM':summary.get('answer_em',''),
                      'F1':summary.get('answer_f1',''),'bytes':summary['simulated_bytes'],
                      'latency':summary['latency_sec'],'fingerprint':next(iter(fingerprint))})
    output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
    fields=['file','dataset_dir','method','budget','all_recall_at_5','client_full_coverage','EM','F1','bytes','latency','fingerprint']
    with output.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
    print('Wrote',output,'rows=',len(table))
if __name__=='__main__':main()
