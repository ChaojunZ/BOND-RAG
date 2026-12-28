import argparse, csv, json, statistics
from pathlib import Path

DATASETS={'hotpot':'hotpot300','2wiki':'2wiki300','emanual':'emanual300_train_qseed42'}
METRICS={'R@5':'evidence_recall_at_k','AR@5':'all_recall_at_k','EM':'answer_em','F1':'answer_f1','CR':'client_recall','ACR':'client_full_coverage','Communication (bytes)':'simulated_bytes','Latency (s)':'latency_sec'}
def main():
    p=argparse.ArgumentParser(description='Aggregate evaluation metrics across random seeds.')
    p.add_argument('--root',type=Path,default=Path('results/bond_rag/multiseed'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--budgets',nargs='+',type=int,default=[2,3,4,5])
    p.add_argument('--methods',nargs='+',default=['bond_rag'])
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--answers',type=int,choices=[0,1],default=1)
    p.add_argument('--out',type=Path,default=Path('results/summary.csv'))
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
    result=[]
    for ds in a.datasets:
      for b in a.budgets:
        for m in a.methods:
          values={k:[] for k in METRICS}
          for seed in a.seeds:
            path=a.root/f'seed{seed}'/DATASETS[ds]/f'n{a.n}_ans{a.answers}'/f'B{b}_{m}.jsonl'
            rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            manifest=json.loads(path.with_suffix('.manifest.json').read_text())
            if len(rows)!=a.n or len({r['query_id'] for r in rows})!=a.n or manifest['method']!=m or manifest['budget']!=b or str(manifest['hashseed'])!=str(seed):
                raise ValueError(f'Incomplete or mismatched run {path}')
            for k,field in METRICS.items():
                if (not a.answers and k in ('EM','F1')) or (ds=='emanual' and k=='EM'):continue
                if any(r.get(field) is None for r in rows):raise ValueError(f'Missing {field} in {path}')
                values[k].append(statistics.mean(float(r[field]) for r in rows)*(100 if k in ('R@5','AR@5','EM','F1','CR','ACR') else 1))
          row={'dataset':ds,'budget':b,'method':m,'n_seeds':len(a.seeds)}
          for k,v in values.items():
            if v:
                row[k+'_mean']=statistics.mean(v)
                row[k+'_std']=statistics.stdev(v) if len(v)>1 else ''
          result.append(row)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)));w.writeheader();w.writerows(result)
    print(a.out)
if __name__=='__main__':main()
