from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
from collections import defaultdict
from .core import records_jsonl,save_json,index_dir,budget
from .policies import choose
from .indexing import build_route_metadata,load_metadata

METHODS=['dense_centroid','ragroute','ragspot_full','fedgrag_route']


def rank_fuse(chunks,scores,top_k=5,reader_chunks=10,max_per_doc=2):
    from bond_rag_core.utils import evidence_title
    grouped=defaultdict(list)
    for ch in chunks:grouped[ch.client_id].append(ch)
    global_order=sorted(scores,key=lambda c:(-scores[c],c))
    global_rank={cid:i+1 for i,cid in enumerate(global_order)}
    items=[]
    for cid,rows in grouped.items():
        rows=sorted(rows,key=lambda x:(-float(x.score),x.chunk_id))
        for j,ch in enumerate(rows,1):
            ch.final_score=1.0/(60+j)+5.0/(60+global_rank[cid])
            items.append(ch)
    items.sort(key=lambda e:(-e.final_score,e.client_id,e.chunk_id))
    by_doc={}
    for e in items:
        d=evidence_title(e)
        if d and d not in by_doc:by_doc[d]=e
    titles=list(by_doc)[:top_k]
    selected=[by_doc[d] for d in titles]
    counts={t:1 for t in titles}
    for e in items:
        if len(selected)>=reader_chunks:break
        t=evidence_title(e)
        if t not in counts or e is by_doc[t] or counts[t]>=max_per_doc:continue
        selected.append(e);counts[t]+=1
    return titles,selected,len(by_doc)


async def run_eval(args):
    from bond_rag_core.config import load_config
    from bond_rag_core.cli import preflight,_marker
    from bond_rag_core.system import BondFederation
    from bond_rag_core.evaluation import per_question,summarize,write_jsonl_line
    import bond_rag_core.system as system_mod
    from bond_rag_core.router import RoutePlan
    from .ragroute_train import _cached_model
    import hashlib

    c=load_config(args.config)
    b=budget(c,args.budget)
    c.retrieval.min_clients=c.retrieval.max_clients=c.retrieval.target_clients=b
    preflight(c,'evaluate')
    if args.method not in METHODS:raise ValueError('Unknown formal baseline')
    queries=records_jsonl(Path(c.data.prepared_dir)/'queries.jsonl')
    if args.limit:queries=queries[:args.limit]
    outfile=Path(args.output or f'results/baselines/{Path(c.data.prepared_dir).name}/B{b}_{args.method}.jsonl')
    outfile.parent.mkdir(parents=True,exist_ok=True)
    previous={}
    if outfile.exists() and args.resume:
        for row in records_jsonl(outfile):
            if row['query_id'] in previous:raise ValueError('Duplicate query IDs in existing output')
            if row.get('mode')!=args.method or row.get('build_fingerprint')!=_marker(c) or row.get('answer_evaluated')==bool(args.no_answer):
                raise ValueError('Resume mismatch: method/fingerprint/answer flag')
            previous[row['query_id']]=row
    elif outfile.exists():
        if not args.overwrite:raise FileExistsError(f'{outfile} exists; use --resume or --overwrite')
        outfile.unlink()
    qids={q['query_id'] for q in queries}
    if set(previous)-qids:raise ValueError('Resume contains foreign query IDs')
    meta=load_metadata(c,args.index_root);meta['_index_root']=str(index_dir(c,args.index_root))
    if args.method=='ragroute':
        if not args.checkpoint or not Path(args.checkpoint).is_file() or not args.train_queries or not Path(args.train_queries).is_file():
            raise FileNotFoundError('RAGRoute requires --checkpoint and its exact --train-queries file')
        ckpt_sha=hashlib.sha256(Path(args.train_queries).read_bytes()).hexdigest()
        _,ckpt=_cached_model(str(args.checkpoint))
        if ckpt.get('fingerprint')!=meta['fingerprint'] or ckpt.get('train_sha256')!=ckpt_sha:
            raise RuntimeError('RAGRoute checkpoint/index/training-query mismatch')

    system=BondFederation(c);original_fuse=system_mod.fuse_chunks
    try:
        await system.initialize()
        original_plan=system.router.plan
        policy_scores={}
        async def policy_plan(question,profile,mode='routed',seed=42):
            selected,scores=await choose(args.method,system,question,profile,meta,b,
                checkpoint=args.checkpoint,seed=c.data.seed)
            full=await original_plan(question,profile,'all',seed)
            policy_scores.clear();policy_scores.update(scores)
            return RoutePlan({cid:full.requests[cid] for cid in selected},selected,1.,0.,
                             {'method':args.method,'proxy_coverage_defined':False,'scores':scores})
        system.router.plan=policy_plan
        if args.method=='ragspot_full':
            async def fusion(embed,question,chunks,top_k=5,reader_chunks=10,max_per_doc=2):
                return rank_fuse(chunks,policy_scores,top_k,reader_chunks,max_per_doc)
            system_mod.fuse_chunks=fusion
        with outfile.open('a',encoding='utf8') as f:
            for j,q in enumerate(queries,1):
                if q['query_id'] in previous:continue
                pred=await system.query(q['question'],mode='routed',no_answer=args.no_answer)
                pred.metadata['mode']=args.method
                row=per_question(q,pred,no_answer=args.no_answer)
                row['top_k']=c.retrieval.final_top_k
                row['build_fingerprint']=_marker(c)
                row['baseline_impl']='federated_adapter'
                row['baseline_index_fingerprint']=meta['fingerprint']
                write_jsonl_line(f,row)
                print(f'[{j}/{len(queries)}] {args.method} B={b} AR={row["all_recall_at_k"]:.0f}',flush=True)
        rows=records_jsonl(outfile)
        if len(rows)!=len(queries) or {r['query_id'] for r in rows}!=qids:
            raise ValueError('Incomplete output; rerun with --resume')
        stats=summarize(rows);stats.update(build_fingerprint=_marker(c),baseline_method=args.method)
        save_json(outfile.with_suffix('.summary.json'),stats)
        print(json.dumps(stats,ensure_ascii=False,indent=2))
    finally:
        system_mod.fuse_chunks=original_fuse
        await system.close()


async def run_prepare(args):
    from bond_rag_core.config import load_config
    from bond_rag_core.cli import preflight
    from bond_rag_core.system import BondFederation
    config=load_config(args.config)
    preflight(config,'evaluate')
    system=BondFederation(config)
    try:
        await build_route_metadata(system,config,args.prototypes,args.knn,args.index_root,args.graph_nodes_cap)
    finally:await system.close()


async def run_train(args):
    from bond_rag_core.config import load_config
    from bond_rag_core.cli import preflight
    from bond_rag_core.system import BondFederation
    from .ragroute_train import train
    import hashlib
    c=load_config(args.config);preflight(c,'evaluate')
    meta=load_metadata(c,args.index_root);meta['_index_root']=str(index_dir(c,args.index_root))
    train_sha=hashlib.sha256(Path(args.train_queries).read_bytes()).hexdigest()
    output=Path(args.checkpoint)
    if output.exists():
        import torch
        ckpt=torch.load(output,map_location='cpu',weights_only=False)
        if (ckpt.get('fingerprint')==meta['fingerprint'] and ckpt.get('train_sha256')==train_sha
            and ckpt.get('teacher_k')==args.teacher_k and ckpt.get('epochs')==args.epochs
            and ckpt.get('seed')==c.data.seed):
            print('[RAGRoute] Reusing matching checkpoint:',output)
            return
        raise RuntimeError(f'Existing RAGRoute checkpoint is incompatible: {output}; choose a fresh path, do not overwrite.')
    system=BondFederation(c)
    try:
        await system.initialize()
        await train(system,c,meta,args.train_queries,args.checkpoint,
                    teacher_k=args.teacher_k,epochs=args.epochs,seed=c.data.seed)
    finally:await system.close()


def main():
    p=argparse.ArgumentParser(description='Federated RAG baselines')
    p.add_argument('--config',required=True,help='BOND-RAG configuration YAML')
    p.add_argument('--index-root',help='Optional route index output directory; must match across prepare/train/evaluate')
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare-index')
    prep.add_argument('--prototypes',type=int,default=8)
    prep.add_argument('--knn',type=int,default=6)
    prep.add_argument('--graph-nodes-cap',type=int,default=0,help='0=all local graph nodes; dev shortcut otherwise')
    train=sub.add_parser('train-ragroute')
    train.add_argument('--train-queries',required=True)
    train.add_argument('--checkpoint',required=True)
    train.add_argument('--teacher-k',type=int,default=5)
    train.add_argument('--epochs',type=int,default=30)
    ev=sub.add_parser('evaluate')
    ev.add_argument('--method',choices=METHODS,required=True)
    ev.add_argument('--budget',type=int,choices=[1,2,3,4,5,10])
    ev.add_argument('--limit',type=int,default=300)
    ev.add_argument('--output')
    ev.add_argument('--checkpoint',help='RAGRoute checkpoint')
    ev.add_argument('--train-queries',help='Exact disjoint training-query file used by RAGRoute')
    ev.add_argument('--no-answer',action='store_true')
    ev.add_argument('--resume',action='store_true')
    ev.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    if args.command=='prepare-index':asyncio.run(run_prepare(args))
    if args.command=='train-ragroute':asyncio.run(run_train(args))
    if args.command=='evaluate':asyncio.run(run_eval(args))

if __name__=='__main__':main()
