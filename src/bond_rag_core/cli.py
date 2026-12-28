from __future__ import annotations
import argparse
import asyncio
import json
import logging
import shutil
import hashlib
from pathlib import Path
from dataclasses import asdict
from .config import load_config
from .data import prepare_hotpot
from .download import download_data,download_models
from .utils import json_dump,json_load,jsonl_read
from .evaluation import summarize,per_question,aggregate_files,write_jsonl_line

log=logging.getLogger(__name__)


def _marker(config):
    raw={'data':asdict(config.data),'models':{'embedding_model_path':config.models.embedding_model_path,
            'embedding_max_length':config.models.embedding_max_length,
            'query_prefix':config.models.query_prefix,
            'qwen_model_name':config.models.qwen_model_name},
         'local_rag':asdict(config.local_rag)}

    prepared=Path(config.data.prepared_dir)/'manifest.json'
    if prepared.is_file():raw['prepared_manifest']=json_load(prepared)
    return hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _cloud_marker(config):
    raw={'local_fingerprint':_marker(config),'publication':asdict(config.publication)}
    return hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def preflight(c,stage='build'):
    from lightrag import __version__ as lr_ver
    if str(lr_ver)!='1.5.0':
        raise RuntimeError(f'LightRAG must be 1.5.0 (installed {lr_ver})')
    if not (Path(c.models.embedding_model_path)/'config.json').is_file():
        raise FileNotFoundError('BGE-M3 weights missing: '+c.models.embedding_model_path)
    if stage in ('build','evaluate'):
        prep=Path(c.data.prepared_dir)
        manifest=prep/'manifest.json'
        if not manifest.is_file():raise FileNotFoundError(f'Prepare corpus first: {manifest}')
        m=json_load(manifest)
        for key,v in [('num_clients',c.data.num_clients),('num_queries',c.data.num_queries),
                      ('seed',c.data.seed),('partition',c.data.partition)]:
            if m.get(key)!=v:raise ValueError(f'Config/manifest mismatch {key}: {m.get(key)} != {v}')
        for i in range(c.data.num_clients):
            path=prep/f'client-{i:02d}.documents.jsonl'
            if not path.exists():raise FileNotFoundError(path)
    if stage=='evaluate':
        cloud_stats=Path(c.retrieval.cloud_working_dir)/'build_stats.json'
        if not cloud_stats.is_file():
            raise FileNotFoundError('Cloud index not built')
        if json_load(cloud_stats).get('cloud_fingerprint')!=_cloud_marker(c):
            raise RuntimeError('Cloud graph or publication configuration changed; rebuild with --cloud-only --force-cloud')
        marker=Path(c.local_rag.working_root)/'bond_build_marker.json'
        if not marker.is_file() or json_load(marker).get('fingerprint')!=_marker(c) or not json_load(marker).get('complete'):
            raise RuntimeError('Local indexes missing or mismatched; run build with matching config')
    return {'lightrag_version':lr_ver,'stage':stage,'project':c.project_root,
            'data':c.data.prepared_dir,'model':c.models.embedding_model_path}


async def build(c,force_local=False,cloud_only=False,force_cloud=False):
    from .system import BondFederation
    preflight(c,'build')
    localroot=Path(c.local_rag.working_root)
    cloudroot=Path(c.retrieval.cloud_working_dir)
    marker=localroot/'bond_build_marker.json'
    fingerprint=_marker(c)
    if force_local and cloud_only:raise ValueError('Cannot combine --force-local and --cloud-only')
    if force_local:
        shutil.rmtree(localroot,ignore_errors=True)
    elif marker.exists() and json_load(marker).get('fingerprint')!=fingerprint:
        raise RuntimeError('Index signature differs. Use --force-local to rebuild from scratch')
    elif localroot.exists() and not marker.exists():

        if any(localroot.iterdir()):
            raise RuntimeError('Untracked local directory exists. Run --force-local for a clean build')
    if cloud_only and (not marker.exists() or not json_load(marker).get('complete')):
        raise RuntimeError('No complete local build marker for --cloud-only')
    if force_cloud:shutil.rmtree(cloudroot,ignore_errors=True)
    system=None
    try:
        system=BondFederation(c)
        counts=None
        if not cloud_only:
            localroot.mkdir(parents=True,exist_ok=True)
            json_dump(marker,{'fingerprint':fingerprint,'complete':False})
            counts=await system.index_all()
            json_dump(marker,{'fingerprint':fingerprint,'complete':True,'client_counts':counts})
        stats=await system.build_cloud()
        stats['cloud_fingerprint']=_cloud_marker(c)
        json_dump(cloudroot/'build_stats.json',stats)
        return {'local':counts or 'reused','cloud':stats,'fingerprint':fingerprint}
    finally:
        if system:await system.close()


async def evaluate(c,mode='routed',limit=0,output=None,no_answer=False,resume=False):
    from .system import BondFederation
    preflight(c,'evaluate')
    queries=jsonl_read(Path(c.data.prepared_dir)/'queries.jsonl')
    if limit>0:queries=queries[:limit]
    output=Path(output or (Path(c.project_root)/'results'/f'{mode}.jsonl'))
    output.parent.mkdir(parents=True,exist_ok=True)
    existing={}
    if output.exists() and resume:
        for row in jsonl_read(output):
            if row.get('mode')!=mode or row.get('answer_evaluated')==bool(no_answer) or row.get('build_fingerprint')!=_marker(c):
                raise ValueError('Cannot resume: existing output mode or --no-answer mismatch')
            if row['query_id'] in existing:raise ValueError('Duplicate query_id in existing result')
            existing[row['query_id']]=row
    elif output.exists() and not resume:
        output.unlink()
    system=None
    try:
        system=BondFederation(c)
        await system.initialize()
        with output.open('a',encoding='utf-8') as fp:
            for i,q in enumerate(queries,1):
                if q['query_id'] in existing:continue
                pred=await system.query(q['question'],mode=mode,no_answer=no_answer)
                row=per_question(q,pred,no_answer=no_answer)
                row['top_k']=c.retrieval.final_top_k
                row['build_fingerprint']=_marker(c)
                write_jsonl_line(fp,row)
                log.info('[%d/%d] %s R@%d=%.3f All=%.0f clients=%d',i,len(queries),
                         mode,row['top_k'],row['evidence_recall_at_k'],row['all_recall_at_k'],
                         row['num_clients_accessed'])
        rows=jsonl_read(output)
        if len(rows)!=len(queries) or {r['query_id'] for r in rows}!={q['query_id'] for q in queries}:
            raise ValueError('Output contains unexpected query IDs or incomplete run')
        stats=summarize(rows)
        stats['build_fingerprint']=_marker(c)
        json_dump(output.with_suffix('.summary.json'),stats)
        return stats
    finally:
        if system:await system.close()


def main():
    p=argparse.ArgumentParser(prog='bond-rag-core',description='BOND-RAG core standalone workflow')
    p.add_argument('--config',default='configs/hotpot300_10clients.yaml')
    p.add_argument('--verbose',action='store_true')
    sub=p.add_subparsers(dest='command',required=True)
    dl=sub.add_parser('download',help='Fetch HotpotQA and/or model weights')
    dl.add_argument('--what',choices=['all','data','models'],default='all')
    sub.add_parser('prepare',help='Build client corpora without Gold-assisted partition by default')
    pf=sub.add_parser('preflight')
    pf.add_argument('--stage',choices=['models','build','evaluate'],default='models')
    b=sub.add_parser('build');b.add_argument('--force-local',action='store_true')
    b.add_argument('--cloud-only',action='store_true');b.add_argument('--force-cloud',action='store_true')
    e=sub.add_parser('evaluate');e.add_argument('--mode',choices=['routed','all','semantic','random'],default='routed')
    e.add_argument('--limit',type=int,default=0);e.add_argument('--output')
    e.add_argument('--no-answer',action='store_true');e.add_argument('--resume',action='store_true')
    q=sub.add_parser('query');q.add_argument('question');q.add_argument('--mode',choices=['routed','all','semantic','random'],default='routed');q.add_argument('--no-answer',action='store_true')
    r=sub.add_parser('report');r.add_argument('inputs',nargs='+');r.add_argument('--output',default='results/comparison.csv')
    args=p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    c=load_config(args.config)
    if args.command=='download':
        out={}
        if args.what in ('all','data'):
            out['data']=download_data(Path(c.data.hotpot_input).parent)
            if Path(out['data']['path']).resolve()!=Path(c.data.hotpot_input).resolve():
                raise ValueError('Config hotpot_input must end with hotpot_dev_distractor_v1.json')
        if args.what in ('all','models'):
            out['models']=download_models(Path(c.project_root)/'models')
        print(json.dumps(out,ensure_ascii=False,indent=2))
    elif args.command=='prepare':
        print(json.dumps(prepare_hotpot(c.data.hotpot_input,c.data.prepared_dir,
              c.data.num_queries,c.data.num_clients,c.data.seed,c.data.partition),ensure_ascii=False,indent=2))
    elif args.command=='preflight':
        print(json.dumps(preflight(c,args.stage),ensure_ascii=False,indent=2))
    elif args.command=='build':
        print(json.dumps(asyncio.run(build(c,args.force_local,args.cloud_only,args.force_cloud)),ensure_ascii=False,indent=2))
    elif args.command=='evaluate':
        print(json.dumps(asyncio.run(evaluate(c,args.mode,args.limit,args.output,args.no_answer,args.resume)),ensure_ascii=False,indent=2))
    elif args.command=='query':
        from .system import BondFederation
        async def once():
            preflight(c,'evaluate')
            x=BondFederation(c)
            try:
                row=await x.query(args.question,args.mode,args.no_answer)
                return {'answer':row.answer,'titles':row.ranked_titles,'clients':row.selected_clients,
                        'metadata':row.metadata}
            finally:await x.close()
        print(json.dumps(asyncio.run(once()),ensure_ascii=False,indent=2))
    elif args.command=='report':
        print(json.dumps(aggregate_files(args.inputs,args.output),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
