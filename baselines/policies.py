from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .core import normalize, cosine_matrix, top_b, index_dir


def _registry(meta):
    return meta['registry']


def _fedgrag_graph(meta,knn=None):

    rows=[];owners=[]
    for cid,obj in sorted(_registry(meta).items()):
        for p in obj['fedgrag_prototypes']:
            rows.append(p);owners.append(cid)
    p=normalize(np.asarray(rows,np.float32))
    if not len(p):raise ValueError('Empty FedGRAG prototypes')
    sim=np.maximum(0.,p@p.T)
    np.fill_diagonal(sim,0.)
    neigh=max(1,min(int(knn or meta['knn']),len(p)-1))
    a=np.zeros_like(sim)
    if len(p)>1:
        for j in range(len(p)):
            pos=np.argpartition(sim[j],-neigh)[-neigh:]
            a[j,pos]=sim[j,pos]
        a=np.maximum(a,a.T)
        a=a/np.maximum(a.sum(axis=1,keepdims=True),1e-8)
    return p,owners,a


def fedgrag_route_scores(meta,q,alpha=.5,steps=2,knn=None):
    p,owners,a=_fedgrag_graph(meta,knn=knn)
    initial=np.maximum(0.,p @ normalize(q))
    r=initial.copy()
    for _ in range(max(0,int(steps))):
        r=alpha*initial+(1-alpha)*(a@r)
    result={c:0. for c in meta['registry']}
    for c,val in zip(owners,r):result[c]=max(result[c],float(val))
    return result


def ragspot_scores(meta,q):
    result={}
    for c,obj in meta['registry'].items():
        centers=np.asarray(obj['ragspot_centroids'],np.float32)
        radii=np.asarray(obj['ragspot_radii'],np.float32)
        dist=np.linalg.norm(centers-normalize(q)[None,:],axis=1)
        j=int(dist.argmin())
        result[c]=-float(dist[j]/max(float(radii[j]),1e-3))
    return result


def dense_centroid_scores(meta,q):
    return {cid:float(normalize(q)@normalize(np.asarray(obj['centroid'],np.float32)))
            for cid,obj in meta['registry'].items()}


def ragroute_features(meta,q):
    q=normalize(q)
    out=[]
    for cid,obj in sorted(meta['registry'].items()):
        ctr=normalize(np.asarray(obj['centroid'],np.float32))
        features=np.concatenate([q,ctr,np.asarray([
            float(np.linalg.norm(q-ctr)),np.log1p(obj['size']),obj['density']],np.float32)])
        out.append((cid,features))
    return out


def ragroute_scores(meta,q,model_path):
    from .ragroute_train import score_model
    return score_model(meta,q,model_path)


async def choose(method, system, question, profile, meta, b, *, checkpoint=None,seed=42,
                 fedgrag_steps=2,fedgrag_alpha=.5):
    q=normalize(np.asarray((await system.embed([question],context='query'))[0],np.float32))
    if method=='dense_centroid':scores=dense_centroid_scores(meta,q)
    elif method=='ragspot_full':scores=ragspot_scores(meta,q)
    elif method=='fedgrag_route':scores=fedgrag_route_scores(meta,q,alpha=fedgrag_alpha,steps=fedgrag_steps)
    elif method=='ragroute':
        if not checkpoint:raise ValueError('ragroute requires --checkpoint from a disjoint training split')
        scores=ragroute_scores(meta,q,checkpoint)
    else:raise ValueError('Unknown baseline: '+method)
    return top_b(scores,b),scores
