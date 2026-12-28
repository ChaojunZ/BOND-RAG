from __future__ import annotations
import asyncio
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from .utils import normalize_entity_name, token_jaccard
from .schemas import PathEvidenceRequest, QueryKeywords


def _sim_names(a: str,b: str)->float:
    a,b=normalize_entity_name(a),normalize_entity_name(b)
    if not a or not b:return 0.0
    if a==b:return 1.0
    if min(len(a),len(b))>=5 and (a in b or b in a): return .80
    sa,sb=set(a.split()),set(b.split())
    return len(sa&sb)/len(sa|sb) if sa and sb else 0.0


@dataclass
class RoutePlan:
    requests: dict[str,PathEvidenceRequest]
    routed_clients: list[str]
    uncertainty: float
    coverage: float
    diagnostic: dict


class CoverageRouter:
    def __init__(self, cloud, config, client_ids):
        self.cloud=cloud; self.c=config; self.client_ids=sorted(client_ids)

    async def plan(self, question:str, profile:QueryKeywords, mode:str='routed',seed:int=42)->RoutePlan:
        if mode not in ('routed','all','semantic','random'):
            raise ValueError(f'Unknown mode {mode}')
        snapshot=await self.cloud.load_snapshot()
        anchors=list(dict.fromkeys(profile.low_level))[:6] or [question]
        relation_text=' '.join(profile.high_level) or question

        entity_hits=await asyncio.gather(*(self.cloud.search_entities(x,8) for x in anchors))
        rel_hits=await self.cloud.search_relations(f'{question} {relation_text}',self.c.relation_top_k)
        entity_scores:dict[str,dict[int,float]]=defaultdict(dict)
        for j,(name,hits) in enumerate(zip(anchors,entity_hits)):
            for hit in hits:
                eid=str(hit.get('id',''))
                if eid not in snapshot.entities: continue
                vec=max(0.0,float(hit.get('distance',0.0)))
                lexical=max(_sim_names(name,n) for n in [snapshot.entities[eid].get('canonical_name',''),*snapshot.entities[eid].get('aliases',[])])
                score=max(.72*lexical, .55*vec)
                if score>=.33:entity_scores[eid][j]=max(entity_scores[eid].get(j,0.),score)

        for eid,entry in snapshot.entities.items():
            names=[entry.get('canonical_name',''),*entry.get('aliases',[])]
            for j,a in enumerate(anchors):
                best=max((_sim_names(a,str(n)) for n in names),default=0)
                if best>=.78:entity_scores[eid][j]=max(entity_scores[eid].get(j,0.),best)
        selected_entities=set(sorted(entity_scores,key=lambda e:(-max(entity_scores[e].values()),e))[:self.c.anchor_top_k])
        r_hits={str(x['id']):max(0.,float(x.get('distance',0.))) for x in rel_hits if str(x.get('id','')) in snapshot.relations}
        signals:dict[str,dict[str,float]]=defaultdict(dict)
        entity_refs:dict[str,list[dict]]=defaultdict(list)
        relation_refs:dict[str,list[dict]]=defaultdict(list)
        entity_names:dict[str,list[str]]=defaultdict(list)
        rel_names:dict[str,list[str]]=defaultdict(list)
        semantic:dict[str,float]=defaultdict(float)
        for eid in selected_entities:
            ent=snapshot.entities[eid]
            conf=float(ent.get('alignment_confidence',1.0))
            for j,s in entity_scores[eid].items():
                for owner in ent.get('owner_clients',[]):
                    if owner not in self.client_ids:continue
                    key=f'anchor:{j}'
                    val=s*(.70+.30*conf)
                    signals[owner][key]=max(signals[owner].get(key,0.),val)
                    semantic[owner]=max(semantic[owner],val)
                    entity_names[owner].append(ent.get('canonical_name',''))
                    entity_refs[owner].extend(x for x in ent.get('local_refs',[]) if x.get('client_id')==owner)

            for rid in snapshot.entity_to_relations.get(eid,[])[:100]:
                rel=snapshot.relations.get(rid)
                if not rel: continue
                lexical=max((token_jaccard(h,str(rel.get('relation',''))+' '+str(rel.get('keywords',''))) for h in profile.high_level),default=0.)
                relsim=max(r_hits.get(rid,0.),lexical*.80)
                if relsim<.10:continue
                for owner in rel.get('owner_clients',[]):
                    if owner not in self.client_ids:continue
                    for j in entity_scores[eid]:
                        for k,h in enumerate(profile.high_level[:6] or [question]):
                            key=f'relation:{j}:{k}'
                            relevance=.55*relsim+.20*lexical+.25*entity_scores[eid][j]
                            confidence=float(rel.get('confidence',0.5))
                            relevance *= (.6+.4*confidence)
                            signals[owner][key]=max(signals[owner].get(key,0.),relevance)
                    relation_refs[owner].extend(dict(x,relation_id=rid,pointer_confidence=float(rel.get('confidence',0.5))) for x in rel.get('local_edge_refs',[]) if x.get('client_id')==owner)
                    rel_names[owner].append(str(rel.get('relation','')))
                    semantic[owner]=max(semantic[owner],relsim*.65)

        if not selected_entities:
            for rid,sim in r_hits.items():
                rel=snapshot.relations[rid]
                for owner in rel.get('owner_clients',[]):
                    if owner in self.client_ids:
                        signals[owner][f'rel:{rid}']=sim*.45
                        semantic[owner]=max(semantic[owner],sim*.45)
                        relation_refs[owner].extend(dict(x,relation_id=rid,pointer_confidence=float(rel.get('confidence',.5))) for x in rel.get('local_edge_refs',[]) if x.get('client_id')==owner)

        priors={c:max(semantic.get(c,0.), max(signals[c].values(),default=0.)) for c in self.client_ids}
        ranking=sorted(self.client_ids,key=lambda x:(-priors[x],x))
        if mode=='random':
            order=list(self.client_ids)
            import random
            r=random.Random(int(hashlib.sha256(f'{seed}:{question}'.encode()).hexdigest()[:16],16))
            r.shuffle(order)
            chosen=order[:self.c.target_clients]
        elif mode=='semantic':
            chosen=ranking[:self.c.target_clients]
        else:
            chosen=[]; covered={}
            target=max(self.c.min_clients,min(self.c.target_clients,self.c.max_clients))
            for _ in range(target):
                def utility(c):
                    return (sum(max(0.,v-covered.get(k,0.)) for k,v in signals[c].items())
                            +.05*priors[c])
                cand=max((c for c in self.client_ids if c not in chosen),key=lambda c:(utility(c),priors[c],c),default=None)
                if cand is None:break
                chosen.append(cand)
                for k,v in signals[cand].items(): covered[k]=max(covered.get(k,0.),v)
            weights={k:max(v.get(k,0.) for v in signals.values()) for k in {k for x in signals.values() for k in x}}
            total=sum(weights.values())
            covered_weight=sum(min(covered.get(k,0.),v) for k,v in weights.items())
            uncovered=1.-covered_weight/total if total>0 else 1.
            if mode=='routed' and uncovered>=self.c.route_uncertainty_threshold and len(chosen)<self.c.max_clients:
                def extra(c): return sum(max(0.,v-covered.get(k,0.)) for k,v in signals[c].items())+.05*priors[c]
                extra_client=max((c for c in self.client_ids if c not in chosen),key=lambda c:(extra(c),priors[c],c),default=None)
                if extra_client is not None and extra(extra_client)>.05:chosen.append(extra_client)
        if mode=='all': chosen=list(self.client_ids)

        weights={k:max(v.get(k,0.) for v in signals.values()) for k in {k for x in signals.values() for k in x}}
        reached={k:max((signals[c].get(k,0.) for c in chosen),default=0.) for k in weights}
        total=sum(weights.values())
        coverage=sum(reached.values())/total if total>0 else 0.0
        uncertainty=1.-coverage if total>0 else 1.0
        requests={}
        for c in chosen:
            rel=sorted({(r.get('relation_id',''),str(r.get('local_source_id','')),str(r.get('local_target_id',''))):r for r in relation_refs[c]}.values(),key=lambda r:(-r.get('pointer_confidence',0.),str(r)),)[:16]
            ent=sorted({str(r.get('local_entity_id','')):r for r in entity_refs[c]}.values(),key=lambda r:str(r))[:12]
            requests[c]=PathEvidenceRequest(query=question,client_id=c,path_id='COVER',
                entity_names=list(dict.fromkeys([*anchors,*entity_names[c]]))[:16],
                relation_labels=list(dict.fromkeys([*profile.high_level,*rel_names[c]]))[:16],
                local_edge_refs=rel,local_entity_refs=ent,
                max_chunks=self.c.max_chunks_per_client,
                fallback_expansion_chunks=self.c.fallback_expansion_chunks,
                entity_pointer_chunks=self.c.entity_pointer_chunks,
                pointer_confidence=max((r.get('pointer_confidence',0.) for r in rel),default=0.),
                unrestricted_fallback_chunks=self.c.unrestricted_fallback_chunks,
                pointer_strict_threshold=self.c.pointer_strict_threshold,
                pointer_soft_threshold=self.c.pointer_soft_threshold,
                candidate_multiplier=self.c.local_candidate_multiplier)
        return RoutePlan(requests,chosen,uncertainty,coverage,{'signals':len(weights),'anchor_hits':len(selected_entities),'relation_hits':len(r_hits),'mode':mode})
