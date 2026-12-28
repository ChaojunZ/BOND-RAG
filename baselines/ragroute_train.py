from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from .core import normalize,validate_test_disjoint,records_jsonl,save_json,hash_obj,cosine_matrix
from .policies import ragroute_features


async def make_training_examples(system,config,meta,train_file,teacher_k=5):
    tests=records_jsonl(Path(config.data.prepared_dir)/'queries.jsonl')
    train=records_jsonl(train_file)
    validate_test_disjoint(tests,train)
    from .core import index_dir
    root=index_dir(config,meta.get('_index_root'))
    vectors={}
    for cid in sorted(meta['registry']):
        rows=np.load(root/f'{cid}.docs.npz')
        vectors[cid]=normalize(rows['vectors'])
    global_matrix=np.concatenate([vectors[c] for c in sorted(vectors)],axis=0)
    global_owners=sum(([c]*len(vectors[c]) for c in sorted(vectors)),[])
    X=[];Y=[];npositive=0
    for start in range(0,len(train),64):
        batch=train[start:start+64]
        qvec=normalize(np.asarray(await system.embed([r['question'] for r in batch],context='query'),np.float32))
        for question_vec in qvec:
            sim=global_matrix@question_vec
            idx=np.argsort(-sim,kind='stable')[:teacher_k]
            relevant={global_owners[i] for i in idx}
            for cid,vec in ragroute_features(meta,question_vec):
                X.append(vec);Y.append(float(cid in relevant));npositive+=int(cid in relevant)
    return np.asarray(X,np.float32),np.asarray(Y,np.float32),len(train),npositive


async def train(system,config,meta,train_file,output,teacher_k=5,epochs=30,seed=42):
    import torch
    from torch import nn
    torch.manual_seed(seed);np.random.seed(seed)
    X,Y,nqueries,npos=await make_training_examples(system,config,meta,train_file,teacher_k)
    nclients=len(meta['registry']);qids=nqueries
    rng=np.random.default_rng(seed)

    indices=rng.permutation(qids);valq=max(1,int(.15*qids))
    val=np.concatenate([np.arange(i*nclients,(i+1)*nclients) for i in indices[:valq]])
    tr=np.concatenate([np.arange(i*nclients,(i+1)*nclients) for i in indices[valq:]])
    if not len(tr):raise ValueError('Too few train queries after splitting for validation')
    mean=X[tr].mean(axis=0);std=np.maximum(X[tr].std(axis=0),1e-4)
    X=(X-mean)/std
    h=nn.Sequential(nn.Linear(X.shape[1],256),nn.LayerNorm(256),nn.ReLU(),nn.Dropout(.1),
                    nn.Linear(256,128),nn.LayerNorm(128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,1))
    X=torch.tensor(X);Y=torch.tensor(Y)
    positives=Y[tr].sum().item();negative=len(tr)-positives
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(1.,negative/max(1.,positives))))
    opt=torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=1e-4)
    best=float('inf');best_state=None
    for epoch in range(epochs):
        h.train()
        batchorder=np.random.default_rng(seed+epoch).permutation(tr)
        for start in range(0,len(tr),256):
            j=batchorder[start:start+256]
            opt.zero_grad();value=loss(h(X[j]).squeeze(1),Y[j]);value.backward();opt.step()
        h.eval()
        with torch.no_grad():
            val_loss=loss(h(X[val]).squeeze(1),Y[val]).item()
        if val_loss<best:
            best=val_loss;best_state={k:v.detach().cpu().clone() for k,v in h.state_dict().items()}
    h.load_state_dict(best_state)
    import hashlib
    file_digest=hashlib.sha256(Path(train_file).read_bytes()).hexdigest()
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state':h.state_dict(),'mean':mean,'std':std,'fingerprint':meta['fingerprint'],
                'input_dim':X.shape[1],'train_sha256':file_digest,
                'features':['query','client_centroid','distance','log_size','density'],
                'teacher_k':teacher_k,'epochs':epochs,'seed':seed,
                'n_queries':nqueries,'positive_pairs':npos,'val_loss':best},output)
    print('[RAGRoute] saved',output,'train_queries=',nqueries,'validation_loss=',round(best,4))
    return output


@lru_cache(maxsize=4)
def _cached_model(path):
    import torch
    from torch import nn
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    dim=checkpoint['input_dim']
    h=nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.ReLU(),nn.Dropout(.1),
                    nn.Linear(256,128),nn.LayerNorm(128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,1))
    h.load_state_dict(checkpoint['state']);h.eval()
    return h,checkpoint

def score_model(meta,q,path):
    import torch
    h,checkpoint=_cached_model(str(path))
    if checkpoint['fingerprint']!=meta['fingerprint']:raise ValueError('RAGRoute checkpoint/index mismatch')
    items=ragroute_features(meta,q)
    X=np.stack([v for _,v in items]);X=(X-checkpoint['mean'])/checkpoint['std']
    with torch.no_grad():scores=h(torch.from_numpy(X.astype(np.float32))).squeeze(-1).numpy()
    return {cid:float(score) for (cid,_),score in zip(items,scores)}
