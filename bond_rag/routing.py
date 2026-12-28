def objective(W,p,S,beta=.05):
    keys={k for c in S for k in W[c]}
    return sum(max(W[c].get(k,0.) for c in S) for k in sorted(keys))+beta*sum(p[c] for c in S)

def select(W,p,B,policy='coverage',beta=.05):
    clients=sorted(W)
    if not 1<=B<=len(clients):raise ValueError('Invalid budget')
    if policy!='coverage':raise ValueError(policy)
    S=[];covered={}
    for _ in range(B):
        c=max((c for c in clients if c not in S),key=lambda c:(sum(max(0.,v-covered.get(k,0.)) for k,v in W[c].items())+beta*p[c],p[c],c))
        S.append(c)
        for k,v in W[c].items():covered[k]=max(covered.get(k,0.),v)
    return S

def coverage(W,S):
    keys=sorted({k for row in W.values() for k in row})
    den=sum(max(row.get(k,0.) for row in W.values()) for k in keys)
    return sum(max(W[c].get(k,0.) for c in S) for k in keys)/den if den else 0.


class QueryCloud:
    def __init__(self,cloud):self.cloud=cloud;self.cache={}
    def clear(self):self.cache.clear()
    async def load_snapshot(self):return await self.cloud.load_snapshot()
    async def _search(self,kind,q,k):
        key=(kind,q,k)
        if key not in self.cache:
            snap=await self.load_snapshot()
            if not getattr(snap,kind):self.cache[key]=[]
            else:self.cache[key]=await getattr(self.cloud,'search_'+kind)(q,k)
        return self.cache[key]
    async def search_entities(self,q,k):return await self._search('entities',q,k)
    async def search_relations(self,q,k):return await self._search('relations',q,k)


class FactRouter:
    def __init__(self,native,config,client_ids,options,kind,policy,recovery=False,enable_backoff=True):
        self.native=native;self.native.cloud=QueryCloud(native.cloud);self.c=config;self.client_ids=sorted(client_ids)
        self.opt=options;self.kind=kind;self.policy=policy;self.recovery=recovery;self.enable_backoff=enable_backoff
        self.last=None
