from __future__ import annotations
import hashlib,json,logging,inspect
from dataclasses import asdict
from pathlib import Path
from .native import check

log=logging.getLogger('bond_rag.runtime')

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def file_sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def code_signature():
    return digest({name:file_sha(Path(__file__).with_name(name)) for name in ('runtime.py','native.py')})

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def read_rows(p):
    with Path(p).open(encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]

def unique(rows):
    result={}
    for r in rows:
        q=r['query_id']
        if q in result: raise ValueError(f'Duplicate query id: {q}')
        result[q]=r
    return result

def atomic_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)

def native_guard():
    from bond_rag_core.router import CoverageRouter
    from bond_rag_core.alignment import EntityAligner
    from bond_rag_core.local_node import LocalLightRAGNode
    check(CoverageRouter.plan,'router');check(EntityAligner.align,'align');check(LocalLightRAGNode.fetch_path_evidence,'fetch')
    from bond_rag_core import system, analyzer, reader, cloud_graph, publisher, evaluation, local_node, router, alignment, config, schemas, models, utils
    return digest({m.__name__:file_sha(inspect.getfile(m)) for m in (system,analyzer,reader,cloud_graph,publisher,evaluation,local_node,router,alignment,config,schemas,models,utils)})

def load(args):
    from bond_rag_core.config import load_config
    from bond_rag_core.cli import preflight, _marker, _cloud_marker
    c=load_config(args.config)
    preflight(c,'evaluate')
    source=native_guard()
    full_stats=Path(c.retrieval.cloud_working_dir)/'build_stats.json'
    info={'local_fingerprint':_marker(c),'cloud_fingerprint':_cloud_marker(c),
          'base_cloud_stats_sha':file_sha(full_stats),'base_config_digest':digest(asdict(c)),'native_signature':source,'runtime_code':code_signature()}
    return c,info

def query_rows(c,limit):
    rows=read_rows(Path(c.data.prepared_dir)/'queries.jsonl')
    unique(rows)
    if limit<1 or limit>len(rows): raise ValueError(f'Limit {limit} incompatible with {len(rows)} queries')
    return rows[:limit]

def profile_key(c,info,qs):
    return digest({'local_fingerprint':info['local_fingerprint'],'native_signature':info['native_signature'],
                   'model':asdict(c.models),'queries':[(q['query_id'],q['question']) for q in qs]})

async def profiles(args):
    from bond_rag_core.system import BondFederation
    c,info=load(args);qs=query_rows(c,args.limit);path=Path(args.profiles)
    key=profile_key(c,info,qs)
    saved=read_json(path) if path.exists() else {'signature':key,'profiles':{}}
    if saved.get('signature')!=key: raise ValueError('Profile cache mismatch; choose a new output path')
    if set(saved['profiles'])-{q['query_id'] for q in qs}: raise ValueError('Foreign profile IDs')
    if len(saved['profiles'])==len(qs): print('Profiles already complete:',path);return
    x=BondFederation(c)
    try:
        await x.llm.ensure_loaded()
        for i,q in enumerate(qs,1):
            if q['query_id'] in saved['profiles']:continue
            profile=await x.analyzer.analyze(q['question'])
            saved['profiles'][q['query_id']]=asdict(profile)
            atomic_json(path,saved)
            log.info('Profile %d/%d',i,len(qs))
    finally: await x.llm.close()
    print('Profiles:',path)

