from __future__ import annotations
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from baselines.core import normalize, records_jsonl, index_dir
from baselines.indexing import load_metadata
from bond_rag.runtime import atomic_json, read_json, file_sha, digest
from .common import strict_train,signature

TAU0=.5
TEACHER_K=5
EPOCHS=100


def sigmoid(z):return 1./(1.+np.exp(-np.clip(z,-40.,40.)))


def fit_head(X,Y,seed=42,epochs=EPOCHS):
    X=np.asarray(X,np.float64);Y=np.asarray(Y,np.float64)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)<20:raise ValueError('bad training arrays')
    order=np.random.default_rng(seed).permutation(len(X));nval=max(1,int(len(X)*.15));tr=order[nval:];va=order[:nval]
    mu=X[tr].mean(0);sd=np.maximum(X[tr].std(0),1e-3);X=(X-mu)/sd
    W=np.zeros((X.shape[1],Y.shape[1]));bias=np.zeros(Y.shape[1]);best=float('inf');state=None
    for epoch in range(epochs):

        p=sigmoid(X[tr]@W+bias);err=p-Y[tr];lr=.25/(1+epoch/25)
        W-=lr*(X[tr].T@err/len(tr)+.01*W);bias-=lr*err.mean(0)
        z=X[va]@W+bias;loss=float(np.mean(np.logaddexp(0,z)-Y[va]*z))
        if loss<best:best=loss;state=(W.copy(),bias.copy())
    W,bias=state
    return dict(mean=mu.tolist(),std=sd.tolist(),W=W.tolist(),bias=bias.tolist(),validation_bce=best)


def teacher_labels(Q,documents,owners,nclients,k=TEACHER_K):
    Q=normalize(Q);documents=normalize(documents);out=np.zeros((len(Q),nclients),np.float32)
    for i in range(0,len(Q),64):
        sims=Q[i:i+64]@documents.T
        for j,s in enumerate(sims):
            idx=np.argsort(-s,kind='stable')[:k];out[i+j,np.asarray(owners)[idx]]=1.
    return out


async def train(c,embed,train_file,out,index_root=None):
    tests=records_jsonl(Path(c.data.prepared_dir)/'queries.jsonl');trainq=records_jsonl(train_file);strict_train(tests,trainq)
    root=index_dir(c,index_root);meta=load_metadata(c,index_root);ids=sorted(meta['registry']);vectors=[];owners=[]
    for j,cid in enumerate(ids):
        with np.load(root/f'{cid}.docs.npz',allow_pickle=False) as a:v=normalize(a['vectors'])
        vectors.append(v);owners.extend([j]*len(v))
    key={'fingerprint':meta['fingerprint'],'metadata_sha':file_sha(root/'metadata.json'),'docs_sha':{cid:file_sha(root/f'{cid}.docs.npz') for cid in ids},'train_sha':file_sha(train_file),'n_train':len(trainq),'teacher_k':TEACHER_K,'epochs':EPOCHS,'code':signature(),'seed':c.data.seed,'clients':ids,'test_digest':digest([(q['query_id'],q['question']) for q in tests])}
    out=Path(out)
    if out.exists():
        old=read_json(out)
        if old['key']!=key or old['head_sha']!=digest(old['head']):raise RuntimeError('MKP checkpoint mismatch; use fresh output path')
        return old
    X=[]
    for i in range(0,len(trainq),64):X.extend(await embed([r['question'] for r in trainq[i:i+64]],context='query'))
    X=normalize(np.asarray(X,np.float32));Y=teacher_labels(X,np.concatenate(vectors),owners,len(ids))
    head=fit_head(X,Y,c.data.seed);data={'key':key,'head':head,'head_sha':digest(head),'positive_counts':Y.sum(0).tolist()};atomic_json(out,data);return data


def probabilities(model,q):
    h=model['head'];p=sigmoid(((normalize(q)-np.asarray(h['mean']))/np.asarray(h['std']))@np.asarray(h['W'])+np.asarray(h['bias']))
    return dict(zip(model['key']['clients'],map(float,p)))


def gate(p,b,question,seed=42,tau0=TAU0):
    ids=sorted(p);v=np.asarray([p[c] for c in ids],np.float64)
    if len(ids)<2 or not 1<=b<=len(ids) or np.any(v<0) or np.any(v>1) or not np.isfinite(v).all():raise ValueError('bad probabilities/budget')

    dist=v/max(v.sum(),1e-15);entropy=-float(np.sum(dist*np.log(np.maximum(dist,1e-15))))/np.log(len(ids));tau=tau0*max(0.,1-entropy)
    g=np.minimum(1.,v/max(tau,1e-12))
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}|{question}'.encode()).digest()[:8],'little'))
    u=rng.random(len(ids));active=[c for c,z,t in zip(ids,u,g) if z<t]


    if len(active)>b:
        weights=np.asarray([p[c] for c in active]);weights=weights/max(weights.sum(),1e-15)
        selected=rng.choice(active,size=b,replace=False,p=weights).tolist()
    else:selected=active+sorted(set(ids)-set(active),key=lambda c:(-p[c],c))[:b-len(active)]
    selected=sorted(selected,key=lambda c:(-p[c],c))
    return selected,{'entropy':entropy,'threshold':tau,'active':active,'gate_probabilities':dict(zip(ids,map(float,g)))}


async def weighted_fuse(embed,question,chunks,p,top_k=5,reader_chunks=10,max_per_doc=2):
    from bond_rag_core.utils import evidence_title
    dedup={}
    for e in chunks:
        k=(e.client_id,e.chunk_id)
        if k not in dedup or e.score>dedup[k].score:dedup[k]=e
    values=list(dedup.values())
    if not values:return [],[],0
    q=normalize(np.asarray((await embed([question],context='query'))[0]));v=normalize(np.asarray(await embed([e.content for e in values],context='document')))
    for e,s in zip(values,v@q):
        e.semantic_score=float(s);e.final_score=float(p[e.client_id]*s)
    rank=sorted(values,key=lambda e:(-e.final_score,e.client_id,e.chunk_id));best={}
    for e in rank:
        t=evidence_title(e)
        if t and t not in best:best[t]=e
    titles=list(best)[:top_k];chosen=[best[t] for t in titles];counts=defaultdict(lambda:1)
    for e in rank:
        if len(chosen)>=reader_chunks:break
        t=evidence_title(e)
        if t in titles and e is not best[t] and counts[t]<max_per_doc:chosen.append(e);counts[t]+=1
    return titles,chosen,len(best)
