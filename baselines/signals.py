from __future__ import annotations
import asyncio
from collections import defaultdict
from bond_rag_core.router import _sim_names
from bond_rag_core.utils import token_jaccard

async def coverage_features(system,question,profile):
    c=system.c.retrieval
    snapshot=await system.cloud.load_snapshot()
    ids=list(system.clients)
    anchors=list(dict.fromkeys(profile.low_level))[:6] or [question]
    relation_text=' '.join(profile.high_level) or question
    hits=await asyncio.gather(*(system.cloud.search_entities(x,8) for x in anchors))
    relation_hits=await system.cloud.search_relations(f'{question} {relation_text}',c.relation_top_k)
    entity_scores=defaultdict(dict)
    for j,(anchor,rows) in enumerate(zip(anchors,hits)):
        for hit in rows:
            eid=str(hit.get('id',''))
            if eid not in snapshot.entities:continue
            entry=snapshot.entities[eid]
            vec=max(0.,float(hit.get('distance',0.)))
            lexical=max((_sim_names(anchor,n) for n in [entry.get('canonical_name',''),*entry.get('aliases',[])]),default=0.)
            val=max(.72*lexical,.55*vec)
            if val>=.33:entity_scores[eid][j]=max(entity_scores[eid].get(j,0.),val)
    for eid,entry in snapshot.entities.items():
        names=[entry.get('canonical_name',''),*entry.get('aliases',[])]
        for j,anchor in enumerate(anchors):
            best=max((_sim_names(anchor,str(n)) for n in names),default=0.)
            if best>=.78:entity_scores[eid][j]=max(entity_scores[eid].get(j,0.),best)
    selected=set(sorted(entity_scores,key=lambda eid:(-max(entity_scores[eid].values()),eid))[:c.anchor_top_k])
    r_hits={str(x['id']):max(0.,float(x.get('distance',0.))) for x in relation_hits if str(x.get('id','')) in snapshot.relations}
    signals={cid:{} for cid in ids}
    semantic={cid:0. for cid in ids}
    def add(owner,key,val):
        if owner not in signals:return
        signals[owner][key]=max(signals[owner].get(key,0.),val)
        semantic[owner]=max(semantic[owner],val)
    for eid in selected:
        ent=snapshot.entities[eid]
        conf=float(ent.get('alignment_confidence',1.0))
        for j,s in entity_scores[eid].items():
            for owner in ent.get('owner_clients',[]):add(owner,f'anchor:{j}',s*(.70+.30*conf))
        for rid in snapshot.entity_to_relations.get(eid,[])[:100]:
            rel=snapshot.relations.get(rid)
            if not rel:continue
            lexical=max((token_jaccard(h,str(rel.get('relation',''))+' '+str(rel.get('keywords',''))) for h in profile.high_level),default=0.)
            relsim=max(r_hits.get(rid,0.),lexical*.80)
            if relsim<.10:continue
            for owner in rel.get('owner_clients',[]):
                if owner not in signals:continue
                for j in entity_scores[eid]:
                    for k,h in enumerate(profile.high_level[:6] or [question]):
                        key=f'relation:{j}:{k}'
                        relv=.55*relsim+.20*lexical+.25*entity_scores[eid][j]
                        add(owner,key,relv*(.6+.4*float(rel.get('confidence',.5))))
                semantic[owner]=max(semantic[owner],relsim*.65)
    if not selected:
        for rid,sim in r_hits.items():
            rel=snapshot.relations[rid]
            for owner in rel.get('owner_clients',[]):add(owner,f'rel:{rid}',sim*.45)
    priors={cid:max(semantic[cid],max(signals[cid].values(),default=0.)) for cid in ids}
    return signals,priors


def rank_signals(signals,priors,kind):
    if kind=='independent_signal':

        return {c:sum(signals[c].values())+.05*priors[c] for c in signals}
    if kind=='entity_only':
        return {c:sum(v for key,v in signals[c].items() if key.startswith('anchor:'))+.05*priors[c] for c in signals}
    if kind=='relation_only':
        return {c:sum(v for key,v in signals[c].items() if key.startswith(('relation:','rel:')))+.05*priors[c] for c in signals}
    raise ValueError(kind)
