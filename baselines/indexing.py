from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from .core import normalize, cosine_matrix, partition_records, index_dir, hash_obj, save_json


def cluster(data,k,seed=42,iterations=30):
    data=np.asarray(data,np.float32)
    if not len(data):raise ValueError('Empty clustering input')
    k=max(1,min(int(k),len(data)))
    try:
        from sklearn.cluster import MiniBatchKMeans
        model=MiniBatchKMeans(n_clusters=k,random_state=seed,batch_size=min(512,max(32,len(data))),n_init=3)
        labels=model.fit_predict(data)
    except ImportError:
        rng=np.random.default_rng(seed)
        centers=data[rng.choice(len(data),size=k,replace=False)].copy()
        for _ in range(iterations):
            d=((data[:,None,:]-centers[None,:,:])**2).sum(axis=2)
            labels=d.argmin(axis=1)
            for j in range(k):
                mask=labels==j
                if mask.any():centers[j]=data[mask].mean(axis=0)
        labels=((data[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1)
    centers=[]; radii=[]
    for j in range(k):
        points=data[labels==j]
        if not len(points):continue
        ctr=points.mean(axis=0)
        centers.append(ctr)
        radii.append(float(np.percentile(np.linalg.norm(points-ctr,axis=1),95)))
    return np.stack(centers).astype(np.float32),np.asarray(radii,np.float32)


async def _encode(embed,texts,batch=64):
    seq=[]
    for i in range(0,len(texts),batch):
        y=await embed(texts[i:i+batch],context='document')
        seq.extend(np.asarray(y,np.float32))
    return normalize(np.asarray(seq,np.float32))


async def build_route_metadata(system, config, k=8, knn=6, index_root=None, graph_nodes_cap=0):
    from bond_rag_core.cli import _marker
    await system.initialize()
    root=index_dir(config,index_root)
    root.mkdir(parents=True,exist_ok=True)
    fingerprint=_marker(config)
    records=partition_records(config)
    payload={'fingerprint':fingerprint,'prepared_dir':config.data.prepared_dir,
             'k':k,'knn':knn,'graph_nodes_cap':graph_nodes_cap,'clients':list(records)}
    status_path=root/'metadata.json'
    if status_path.is_file():
        import json
        existing=json.loads(status_path.read_text())
        if existing.get('input_hash')==hash_obj(payload):
            print('[baselines] Reusing route index',root)
            return root
        raise RuntimeError('Baseline index signature mismatch. Use a new --index-root or remove old baseline index explicitly.')
    registry={}
    for cid,docs in records.items():
        print(f'[baselines] Embedding {cid}: {len(docs)} documents, graph nodes...',flush=True)

        doc_txt=[str(d.get('text','')) for d in docs]
        doc_vec=await _encode(system.embed,doc_txt)
        np.savez_compressed(root/f'{cid}.docs.npz',vectors=doc_vec,
            doc_ids=np.asarray([str(d.get('doc_id','')) for d in docs]),
            titles=np.asarray([str(d.get('title','')) for d in docs]))
        centroid=normalize(doc_vec.mean(axis=0))
        density=float(1-np.linalg.norm(doc_vec-centroid[None,:],axis=1).mean()/2)
        rspot_p,rspot_r=cluster(doc_vec,k,seed=config.data.seed)


        nodes,edges=await system.clients[cid]._graph_snapshot()
        if graph_nodes_cap and len(nodes)>graph_nodes_cap:

            nodes=sorted(nodes,key=lambda x:str(x.get('id','')))[:graph_nodes_cap]
        names=[str(n.get('id','')) for n in nodes]
        node_names=set(names)
        neighborhood=defaultdict(list)
        for e in edges:
            s,t=str(e.get('source','')),str(e.get('target',''))
            if s in node_names and t in node_names:
                neighborhood[s].append(t);neighborhood[t].append(s)
        if nodes:
            texts=[f"{str(n.get('id','')).strip(chr(34))}: {str(n.get('description',''))[:360]}" for n in nodes]
            node_vec=await _encode(system.embed,texts)
            loc={n:j for j,n in enumerate(names)}
            graph_vec=[]
            for j,name in enumerate(names):
                nbr=[loc[t] for t in neighborhood[name][:40] if t in loc]
                if nbr:
                    graph_vec.append(normalize(.7*node_vec[j]+.3*node_vec[nbr].mean(axis=0)))
                else:graph_vec.append(node_vec[j])
            graph_vec=normalize(np.asarray(graph_vec,np.float32))
            fg_p,_=cluster(graph_vec,k,seed=config.data.seed)
            fg_p=normalize(fg_p)
            np.savez_compressed(root/f'{cid}.graph.npz',names=np.asarray(names),vectors=graph_vec,
                                src=np.asarray([str(e.get('source','')) for e in edges]),
                                dst=np.asarray([str(e.get('target','')) for e in edges]))
        else:
            fg_p=rspot_p
            np.savez_compressed(root/f'{cid}.graph.npz',names=np.asarray([]),vectors=np.empty((0,len(centroid)),np.float32),src=np.asarray([]),dst=np.asarray([]))
        registry[cid]={'centroid':centroid.tolist(),'density':density,'size':len(docs),
                       'ragspot_centroids':rspot_p.tolist(),'ragspot_radii':rspot_r.tolist(),
                       'fedgrag_prototypes':fg_p.tolist(), 'nodes':len(nodes),'edges':len(edges)}
    meta={**payload,'input_hash':hash_obj(payload),'registry':registry,
          'fedgrag_encoder_kind':'frozen BGE-M3 attribute encoder plus one-hop neighbor mean, NOT trained dual GNN'}
    save_json(status_path,meta)
    print('[baselines] Index built:',root)
    return root


def load_metadata(config,index_root=None):
    from bond_rag_core.cli import _marker
    import json
    root=index_dir(config,index_root)
    file=root/'metadata.json'
    if not file.exists():raise FileNotFoundError(f'Run prepare-index before evaluation: {file}')
    meta=json.loads(file.read_text(encoding='utf8'))
    if meta['fingerprint']!=_marker(config):raise RuntimeError('Baseline index fingerprint != current BOND-RAG build; rebuild baseline index')
    return meta
