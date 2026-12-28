from __future__ import annotations
import argparse,asyncio,hashlib,json,logging,os,uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from .runtime import load,query_rows,profile_key,profiles,read_json,read_rows,unique,atomic_json,digest,file_sha
from .native import install_router
from .options import Options,METHODS,BASELINES
from .routing import FactRouter,objective

log=logging.getLogger('bond_rag')


def own_signature():
    return digest({p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))})

def baseline_signature():
    import baselines
    root=Path(baselines.__file__).parent
    files=[*root.glob('*.py'),*(root/'adapters').glob('*.py')]
    return digest({str(p.relative_to(root)):file_sha(p) for p in sorted(files)})

def get_options(args):
    return Options(**read_json(args.options)) if getattr(args,'options',None) else Options()

def cloud_info(c,info,alignment):
    if alignment=='native':return Path(c.retrieval.cloud_working_dir),'native:'+info['base_cloud_stats_sha']
    p=variant_dir(c,info,alignment)
    marker=p/'bond_rag_build.json'
    if not marker.is_file():raise FileNotFoundError(f'Cloud variant not ready: {p}; run build-cloud --alignment {alignment}')
    m=read_json(marker)
    if not m.get('complete') or m.get('signature')!=build_signature(info,alignment) or m.get('stats_sha')!=file_sha(p/'build_stats.json'):
        raise RuntimeError(f'Incomplete or incompatible cloud: {p}. Archive and rebuild using --rebuild.')
    return p,m['build_id']

def build_signature(info,alignment):
    return digest({'base':info,'alignment':alignment,'alignment_code':file_sha(Path(__file__).with_name('alignment.py'))})

def variant_dir(c,info,alignment):
    return Path(c.project_root)/'runs'/'bond_rag'/Path(c.data.prepared_dir).name/(alignment+'-'+build_signature(info,alignment)[:12])

async def build_cloud(args):
    from bond_rag_core.system import BondFederation
    c,info=load(args);alignment=args.alignment
    if alignment=='native':print('Native cloud reused');return
    if not args.rebuild:
        try:
            p,bid=cloud_info(c,info,alignment);print('Existing cloud reused:',p,bid);return
        except FileNotFoundError:pass
    p=variant_dir(c,info,alignment)
    if p.resolve()==Path(c.retrieval.cloud_working_dir).resolve():raise RuntimeError('Refusing to touch native cloud')
    if p.exists():
        if not args.rebuild:raise RuntimeError(f'Partial build exists: {p}; use --rebuild (archives old directory).')
        p.rename(p.with_name(p.name+'.backup-'+uuid.uuid4().hex[:8]))
    p.mkdir(parents=True,exist_ok=False);c.retrieval.cloud_working_dir=str(p)
    x=BondFederation(c)
    try:
        from .alignment import install
        install(x.publisher.aligner)
        await x.initialize()


        stats=await x.build_cloud()
    finally:await x.close()
    m={'complete':True,'alignment':alignment,'signature':build_signature(info,alignment),'build_id':uuid.uuid4().hex,
       'stats_sha':file_sha(p/'build_stats.json'),'stats':stats}
    atomic_json(p/'bond_rag_build.json',m);print(json.dumps(m,ensure_ascii=False,indent=2))


async def query(x,question,profile,method,options,baseline_meta=None,checkpoint=None,publication_index=None):
    from bond_rag_core.system import QueryResult,fuse_chunks
    from bond_rag_core.reader import read_answer
    from bond_rag_core.utils import evidence_title
    from baselines.policies import choose
    from baselines.evaluate import rank_fuse
    from bond_rag_core.router import RoutePlan
    import numpy as np


    t0=perf_counter();policy_scores={};state=None;route_diag={}
    if method in METHODS:
        plan=await x.router.plan(question,profile,'routed',x.c.data.seed)
        if isinstance(x.router,FactRouter):state=x.router.last
    elif method=='random':
        plan=await x.router.plan(question,profile,'random',x.c.data.seed)
    elif method in BASELINES:
        b=x.c.retrieval.target_clients
        if method=='mkp_qa':
            from baselines.adapters import mkp_qa
            if checkpoint is None:raise ValueError('MKP-QA checkpoint is required')
            qvec=np.asarray((await x.embed([question],context='query'))[0],np.float32)
            policy_scores=mkp_qa.probabilities(checkpoint,qvec)
            selected,route_diag=mkp_qa.gate(policy_scores,b,question,x.c.data.seed)
        elif method=='resllm':
            from baselines.adapters import publication,resllm
            if publication_index is None:raise ValueError('ReSLLM published metadata is required')
            qvec=np.asarray((await x.embed([question],context='query'))[0],np.float32)
            cards,_,_=publication.query_cards(publication_index,qvec)
            selected,policy_scores,route_diag=await resllm.select(x,question,cards,b)
        else:
            selected,policy_scores=await choose(method,x,question,profile,baseline_meta,b,
                                                  checkpoint=checkpoint,seed=x.c.data.seed)
        if len(selected)!=b or len(set(selected))!=b:
            raise RuntimeError(f'{method} selected {len(selected)} clients for budget {b}')


        base=await x.router.plan(question,profile,'all',x.c.data.seed)
        plan=RoutePlan({c:base.requests[c] for c in selected},selected,1.,0.,
                       {'mode':method,'proxy_coverage_defined':False,**route_diag})
    else:
        raise ValueError(f'Unknown method: {method}')

    t_route=perf_counter()
    expected=x.c.data.num_clients if method=='all' else x.c.retrieval.target_clients
    if len(plan.requests)!=expected or set(plan.requests)!=set(plan.routed_clients):
        raise RuntimeError('Budget/dispatch invariant violated')
    for c,req in plan.requests.items():
        if req.client_id!=c or any(r.get('client_id')!=c for r in [*req.local_edge_refs,*req.local_entity_refs]):
            raise RuntimeError('Foreign source refs')
    request_hashes={c:digest(asdict(req)) for c,req in plan.requests.items()}
    request_bytes=sum(len(json.dumps(asdict(req),ensure_ascii=False).encode()) for req in plan.requests.values())

    async def fetch(c,req):
        t=perf_counter();rows=await x.clients[c].fetch_path_evidence(req)
        if any(r.client_id!=c for r in rows):raise RuntimeError('Foreign returned evidence')
        return c,rows,(perf_counter()-t)*1000

    fetched=await asyncio.gather(*(fetch(c,r) for c,r in plan.requests.items()))
    t_local=perf_counter()
    response_bytes=sum(len(json.dumps([asdict(e) for e in rows],ensure_ascii=False).encode()) for _,rows,_ in fetched)
    chunks=[r for _,rows,_ in fetched for r in rows]
    pool_hash=digest(sorted((e.client_id,e.chunk_id,evidence_title(e)) for e in chunks))
    fusion_kwargs=dict(top_k=x.c.retrieval.final_top_k,reader_chunks=x.c.retrieval.final_evidence_chunks,
                       max_per_doc=x.c.retrieval.max_chunks_per_document)
    fd={}
    if method=='ragspot_full':
        titles,evidence,pool=rank_fuse(chunks,policy_scores,**fusion_kwargs)
    elif method=='mkp_qa':
        from baselines.adapters import mkp_qa
        titles,evidence,pool=await mkp_qa.weighted_fuse(x.embed,question,chunks,policy_scores,**fusion_kwargs)
        fd={'mode':'mkp_qa_domain_probability_times_cosine'}
    else:
        titles,evidence,pool=await fuse_chunks(x.embed,question,chunks,**fusion_kwargs)
    t_fuse=perf_counter()
    answer='';parse_status='disabled'
    if not x._bond_no_answer:
        result=await read_answer(x.llm,question,evidence,x.c.retrieval.reader_max_tokens)
        answer=result.answer;parse_status=result.parse_status
    end=perf_counter()
    native=x.router.native if isinstance(x.router,FactRouter) else x.router
    W=state.matrix if state else getattr(native,'_native_signals',{})
    p=state.priors if state else getattr(native,'_native_priors',{})
    md={'mode':method,'routed_clients':plan.routed_clients,'accessed_clients':list(plan.requests),
        'router_coverage':plan.coverage,'router_uncertainty':plan.uncertainty,
        'route_diagnostics':plan.diagnostic,'pool_unique_titles':pool,
        'pool_titles':list(dict.fromkeys(evidence_title(e) for e in chunks if evidence_title(e))),
        'simulated_bytes':request_bytes+response_bytes,'simulated_request_bytes':request_bytes,
        'simulated_response_bytes':response_bytes,'message_count':2*len(plan.requests),
        'client_time_ms':{c:t for c,rows,t in fetched},'query_analysis_ms':0.,
        'cloud_routing_ms':(t_route-t0)*1000,'local_retrieval_wall_ms':(t_local-t_route)*1000,
        'fusion_ms':(t_fuse-t_local)*1000,'generation_ms':(end-t_fuse)*1000,
        'online_total_ms':(end-t0)*1000,'reader_parse_status':parse_status}
    extra={'router_weights':W,'router_priors':p,'policy_scores':policy_scores,
           'request_hashes':request_hashes,'pool_hash':pool_hash,'pool_chunks':len(chunks),
           'candidate_sources':dict(Counter(e.source for e in chunks)),
           'router_diagnostics':plan.diagnostic,'fusion_diagnostics':fd,
           'cloud_routing_ms':md['cloud_routing_ms'],'local_retrieval_wall_ms':md['local_retrieval_wall_ms'],
           'fusion_ms':md['fusion_ms'],'simulated_request_bytes':request_bytes,
           'simulated_response_bytes':response_bytes,
           'fact_signals':[asdict(f) for f in state.facts] if state else [],
           'fact_paths':state.paths if state else [],'reader_parse_status':parse_status}
    return QueryResult(question,answer,evidence,titles,plan.routed_clients,md),extra


async def evaluate(args):
    from bond_rag_core.system import BondFederation
    from bond_rag_core.schemas import QueryKeywords
    from bond_rag_core.evaluation import per_question,summarize,write_jsonl_line
    from baselines.indexing import load_metadata
    from baselines.core import index_dir
    c,info=load(args);qs=query_rows(c,args.limit);options=get_options(args)
    if not 1<=args.budget<=c.data.num_clients:raise ValueError('Invalid budget')
    if c.retrieval.final_top_k!=5 or c.retrieval.final_evidence_chunks<5:raise ValueError('Expected Top-5 with >=5 reader chunks')
    cache=read_json(args.profiles)
    if cache.get('signature')!=profile_key(c,info,qs) or set(cache['profiles'])!={q['query_id'] for q in qs}:
        raise RuntimeError('Frozen profile cache mismatch; run profiles using same config/limit.')
    method=args.method
    alignment,kind,policy,recovery,fusion=METHODS.get(method,('native','native','coverage',False,False))
    cloud,bid=cloud_info(c,info,alignment);c.retrieval.cloud_working_dir=str(cloud)
    c.retrieval.min_clients=c.retrieval.target_clients=c.retrieval.max_clients=args.budget
    meta=None;meta_sha=None;ckpt_sha=None;train_sha=None;publication_sha=None
    checkpoint_data=None;publication_index=None;tokenizer_sha=None
    if method in BASELINES and method!='random':
        meta=load_metadata(c,args.index_root)
        meta_path=index_dir(c,args.index_root)/'metadata.json'
        meta_sha=file_sha(meta_path)
        meta['_index_root']=str(index_dir(c,args.index_root))
    if method in ('ragroute','mkp_qa'):
        if not args.checkpoint or not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f'Existing {method} checkpoint required; no automatic training during evaluation.')
        if not args.train_queries or not Path(args.train_queries).is_file():
            raise FileNotFoundError(f'{method} requires the exact disjoint --train-queries file used for training.')
        ckpt_sha=file_sha(args.checkpoint);train_sha=file_sha(args.train_queries)
        if method=='ragroute':
            import torch
            ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            if ckpt.get('fingerprint')!=meta['fingerprint'] or ckpt.get('train_sha256')!=train_sha:
                raise RuntimeError('RAGRoute checkpoint/index/training-query mismatch')
            checkpoint_data=args.checkpoint
        else:
            from baselines.adapters import mkp_qa
            checkpoint_data=read_json(args.checkpoint)
            key=checkpoint_data.get('key',{})
            tests=read_rows(Path(c.data.prepared_dir)/'queries.jsonl')
            expected_test_digest=digest([(q['query_id'],q['question']) for q in tests])
            if (key.get('fingerprint')!=meta['fingerprint'] or key.get('metadata_sha')!=meta_sha
                or key.get('code')!=mkp_qa.signature() or key.get('train_sha')!=train_sha
                or key.get('seed')!=c.data.seed or key.get('teacher_k')!=5
                or key.get('test_digest')!=expected_test_digest
                or checkpoint_data.get('head_sha')!=digest(checkpoint_data.get('head'))):
                raise RuntimeError('MKP-QA checkpoint/index/training-query mismatch')
    if method=='resllm':
        from baselines.adapters import publication
        if not args.publication or not Path(args.publication).is_file():
            raise FileNotFoundError('ReSLLM requires --publication metadata prepared from this seed/index.')
        public=publication.load_public(c,args.publication)
        if (public['key'].get('fingerprint')!=meta['fingerprint']
            or public['key'].get('code')!=publication.signature()
            or public['key'].get('seed')!=c.data.seed):
            raise RuntimeError('ReSLLM publication/index/code mismatch')
        publication_index=publication.card_index(public['registry'])
        publication_sha=file_sha(args.publication)
        tokenizer_path=Path(os.environ.get('QWEN_TOKENIZER',str(Path(c.project_root)/'models/Qwen2.5-7B-Instruct')))
        token_files=[p for p in tokenizer_path.glob('*') if p.is_file() and
                     (p.name.startswith('tokenizer') or p.name in ('vocab.json','merges.txt','chat_template.jinja','added_tokens.json','special_tokens_map.json'))]
        if not token_files:raise FileNotFoundError(f'Qwen tokenizer files missing: {tokenizer_path}')
        tokenizer_sha=digest({p.name:file_sha(p) for p in sorted(token_files)})
    manifest={**info,'bond_rag_code':own_signature(),'baseline_code':baseline_signature(),'method':method,'alignment':alignment,
       'cloud_variant_build_id':bid,'budget':args.budget,'top_k':5,'answer_evaluated':not args.no_answer,
       'query_digest':digest(qs),'profiles_sha':file_sha(args.profiles),'options':asdict(options),'config_digest':digest(asdict(c)),
       'checkpoint_sha':ckpt_sha,'training_query_sha':train_sha,'baseline_metadata_sha':meta_sha,
       'publication_sha':publication_sha,'tokenizer_sha':tokenizer_sha,
       'hashseed':os.environ.get('PYTHONHASHSEED','unset'),
       'latency_protocol':'frozen_profiles_excluded','communication_protocol':'serialized_json_pre_fusion','n':len(qs)}
    run_id=digest(manifest);out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);mp=out.with_suffix('.manifest.json')
    if out.exists() or mp.exists():
        if not args.resume or not mp.exists() or read_json(mp)!=manifest:raise RuntimeError('Output exists / resume manifest mismatch; choose fresh output.')
    else:atomic_json(mp,manifest)
    previous=unique(read_rows(out)) if out.exists() else {};qids={q['query_id'] for q in qs}
    if set(previous)-qids or any(r.get('run_id')!=run_id for r in previous.values()):raise RuntimeError('Foreign resume rows')
    if len(previous)<len(qs):
        x=BondFederation(c);x._bond_no_answer=args.no_answer
        try:
            await x.initialize()
            install_router(x.router)
            if kind=='bond_rag':
                from .model import BondRAGRouter
                x.router=BondRAGRouter(x.router,c.retrieval,x.clients,options)
            if method=='resllm':
                from baselines.adapters import resllm
                tok_path=os.environ.get('QWEN_TOKENIZER',str(Path(c.project_root)/'models/Qwen2.5-7B-Instruct'))
                tok=resllm.tokenizer(tok_path)

                await resllm.score_resource(x.llm,tok,'What is photosynthesis?','client-00','Plant biology')
            with out.open('a',encoding='utf-8') as f:
                for i,q in enumerate(qs,1):
                    if q['query_id'] in previous:continue
                    profile=QueryKeywords(**cache['profiles'][q['query_id']])

                    pred,extra=await query(x,q['question'],profile,method,options,meta,checkpoint_data,publication_index)
                    row=per_question(q,pred,no_answer=args.no_answer)
                    row.update(extra,mode=method,top_k=5,budget=args.budget,build_fingerprint=info['local_fingerprint'],
                               run_id=run_id,cloud_variant_build_id=bid,profile_sha=digest(asdict(profile)))
                    write_jsonl_line(f,row);log.info('%s B%d %d/%d AR %.0f',method,args.budget,i,len(qs),row['all_recall_at_k'])
        finally:await x.close()
    rows=list(unique(read_rows(out)).values())
    if {r['query_id'] for r in rows}!=qids:raise RuntimeError('Incomplete results')
    stats=summarize(rows)
    for k in ('pool_chunks','cloud_routing_ms','local_retrieval_wall_ms','fusion_ms','simulated_request_bytes','simulated_response_bytes'):
        stats[k]=sum(r[k] for r in rows)/len(rows)
    stats.update(run_id=run_id,build_fingerprint=info['local_fingerprint'],budget=args.budget,
                 alignment=alignment,cloud_variant_build_id=bid,latency_protocol=manifest['latency_protocol'],communication_protocol=manifest['communication_protocol'])
    atomic_json(out.with_suffix('.summary.json'),stats);print(json.dumps(stats,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(prog="bond-rag",description='BOND-RAG evaluation and boundary graph construction.');p.add_argument('--config',required=True);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('check')
    s=sub.add_parser('profiles');s.add_argument('--profiles',required=True);s.add_argument('--limit',type=int,default=300)
    s=sub.add_parser('build-cloud');s.add_argument('--alignment',choices=['native','conservative'],required=True);s.add_argument('--rebuild',action='store_true')
    s=sub.add_parser('evaluate');s.add_argument('--method',choices=[*METHODS,*BASELINES],required=True);s.add_argument('--budget',type=int,required=True)
    s.add_argument('--limit',type=int,default=300);s.add_argument('--profiles',required=True);s.add_argument('--output',required=True)
    s.add_argument('--options');s.add_argument('--index-root');s.add_argument('--checkpoint')
    s.add_argument('--publication',help='ReSLLM published metadata JSON for this seed')
    s.add_argument('--train-queries',help='Disjoint training queries used by RAGRoute/MKP-QA')
    s.add_argument('--no-answer',action='store_true');s.add_argument('--resume',action='store_true')
    a=p.parse_args();logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if a.command=='check':
        c,info=load(a);print(json.dumps({**info,'bond_rag_code':own_signature(),'baseline_code':baseline_signature()},indent=2));return
    asyncio.run({'profiles':profiles,'build-cloud':build_cloud,'evaluate':evaluate}[a.command](a))
