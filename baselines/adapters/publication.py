from __future__ import annotations
from collections import Counter
from pathlib import Path
import re, math
import numpy as np
from baselines.core import normalize, index_dir, records_jsonl, safe_ids
from baselines.indexing import load_metadata
from bond_rag.runtime import atomic_json, read_json, file_sha, digest
from .common import signature

CAP=128
CARD_SIZE=4
STOP=set('a an the of and or to in is are was were by for as from on with it its that this these those at be been has have had which who what when where will would can could not but also one two all into more other than over about their they he she his her such during after before first then title'.split())


def terms(text):
    return [t for t in re.findall(r"[\w'-]+",str(text).casefold()) if len(t)>2 and t not in STOP and not t.isdigit()]


def keywords(docs):
    counters=[Counter(terms(d.get('text',''))) for d in docs]
    df=Counter(t for c in counters for t in c)
    return [sorted(c,key=lambda t:(-(1+math.log(c[t]))*math.log(1+len(counters)/(1+df[t])),t))[:10] for c in counters]


def sample_indices(v,centers,cap=CAP,seed=42):
    v=normalize(v); centers=normalize(centers)
    if not len(v) or not len(centers):raise ValueError('Empty corpus/prototypes')
    groups=(v@centers.T).argmax(1);rng=np.random.default_rng(seed)
    pools=[list(rng.permutation(np.flatnonzero(groups==j))) for j in range(len(centers))]
    selected=[]
    while len(selected)<min(cap,len(v)):
        for p in pools:
            if p and len(selected)<cap:selected.append(int(p.pop()))
    return selected


def source_inputs(c,index_root=None):
    root=index_dir(c,index_root);meta=load_metadata(c,index_root);ids=safe_ids(c)
    if set(meta['registry'])!=set(ids):raise RuntimeError('Client registry mismatch')
    sources={'metadata':file_sha(root/'metadata.json')}
    for cid in ids:
        sources[cid+'.docs']=file_sha(root/f'{cid}.docs.npz')
        sources[cid+'.records']=file_sha(Path(c.data.prepared_dir)/f'{cid}.documents.jsonl')
    return root,meta,sources


def prepare(c,out,index_root=None):
    out=Path(out);root,meta,sources=source_inputs(c,index_root)
    key={'sources':sources,'fingerprint':meta['fingerprint'],'cap':CAP,'card_size':CARD_SIZE,'seed':c.data.seed,'code':signature()}
    if out.exists():
        data=read_json(out)
        if data['key']!=key or data['content_sha']!=digest(data['registry']):raise RuntimeError('Published metadata mismatch; use new run directory, never overwrite existing artifacts')
        return data
    registry={}
    for cid in sorted(meta['registry']):
        docs=records_jsonl(Path(c.data.prepared_dir)/f'{cid}.documents.jsonl')
        with np.load(root/f'{cid}.docs.npz',allow_pickle=False) as arr:
            v=normalize(arr['vectors']); ids=arr['doc_ids'].tolist()
        if ids!=[str(d['doc_id']) for d in docs] or len(v)!=len(docs):raise RuntimeError(f'{cid}: document/embedding order mismatch')
        ix=sample_indices(v,np.asarray(meta['registry'][cid]['ragspot_centroids']),CAP,c.data.seed)
        kw=keywords(docs)
        items=[]
        for j in ix:
            d=docs[j];first=str(d.get('text','')).split('\n',1)[0]
            title=(first[7:].strip() if first.startswith('Title: ') else str(d.get('display_title') or d.get('title') or ''))[:140]
            items.append({'title':title,'keywords':kw[j],'vector':v[j].tolist()})
        registry[cid]={'items':items}
    result={'key':key,'registry':registry,'content_sha':digest(registry)}
    atomic_json(out,result)
    return result


def load_public(c,path):
    data=read_json(path)
    if data['content_sha']!=digest(data['registry']) or data['key']['code']!=signature():raise RuntimeError('Published metadata integrity/code mismatch')
    if set(data['registry'])!=set(safe_ids(c)):raise RuntimeError('Published client registry mismatch')
    return data


def card_index(registry):
    return {cid:(row['items'],normalize(np.asarray([s['vector'] for s in row['items']],np.float32))) for cid,row in registry.items()}


def query_cards(index,q):
    q=normalize(q); cards={};vecs={};rel={}
    for cid,(items,v) in sorted(index.items()):
        s=v@q
        ix=np.argsort(-s,kind='stable')[:CARD_SIZE]
        cards[cid]=' | '.join(f"{items[j]['title']} ({', '.join(items[j]['keywords'])})" for j in ix)
        vecs[cid]=normalize(v[ix].mean(0));rel[cid]=float(q@vecs[cid])
    return cards,vecs,rel
