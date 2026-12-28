import asyncio
from collections import defaultdict
from dataclasses import dataclass
import math
from bond_rag_core.utils import token_jaccard
from bond_rag_core.router import _sim_names
from .alignment import identity_key

@dataclass(frozen=True)
class Fact:
    rid:str
    intent:int
    relevance:float
    path_score:float
    text:str
    owners:tuple
    weight:float=0.

@dataclass
class Signals:
    facts:list
    matrix:dict
    priors:dict
    paths:list
    seed_count:int


def clamp(x):
    try:v=float(x);return max(0.,min(1.,v)) if math.isfinite(v) else 0.
    except (TypeError,ValueError):return 0.

def rel_text(r):
    return ' '.join(str(r.get(k,'')) for k in ('relation','keywords','description') if r.get(k))

def names(snap,eid):
    e=snap.entities.get(eid,{})
    return [str(e.get('canonical_name','')),*map(str,e.get('aliases',[]))]

def hit_map(hits,known):
    return {str(h['id']):clamp(h.get('distance',0.)) for h in hits if str(h.get('id','')) in known}

def pick_seeds(snap,anchors,hit_maps,cap):

    out=[]
    for j,a in enumerate(anchors):
        scores={}
        for eid,e in snap.entities.items():
            lex=max((_sim_names(a,n) for n in names(snap,eid)),default=0.)
            sem=hit_maps[j].get(eid,0.)
            score=max(lex if lex>=.78 else .72*lex,.55*sem)
            if score>=.33:scores[eid]=score

        strict={eid for eid in scores if any(identity_key(a)==identity_key(n) for n in names(snap,eid) if n)}
        if strict:scores={e:scores[e] for e in strict}
        elif any(v>=.999 for v in scores.values()):scores={e:v for e,v in scores.items() if v>=.999}
        out.extend((j,e,v) for e,v in sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:cap])
    return out


def discover(snap,anchors,intents,entity_hits,relation_hits,question_hits,opt,kind,*,seeds_override=None,trace=False,path_only=False):
    seeds=pick_seeds(snap,anchors,entity_hits,opt.anchor_seeds) if seeds_override is None else list(seeds_override)
    scores={}
    def relevance(rid):
        if rid not in scores:
            rel=snap.relations[rid];text=rel_text(rel)

            vals=[.75*max(h.get(rid,0.),token_jaccard(intent,text))+.25*question_hits.get(rid,0.)
                  for intent,h in zip(intents,relation_hits)]
            scores[rid]=vals
        return scores[rid]
    found={};paths=[]

    beam=[((eid,),(),v,v) for j,eid,v in seeds]
    beam=sorted(beam,key=lambda a:(-a[3],a[0]))[:max(opt.beam_width,len(seeds))]
    depth=1 if kind=='fact' else opt.max_hops
    for step in range(depth):
        nxt=[]
        for nodes,edges,anchor,priority in beam:
            tail=nodes[-1];used={j for _,j,_ in edges}
            candidates=[]
            for rid in sorted(set(snap.entity_to_relations.get(tail,[]))):
                r=snap.relations.get(rid)
                if not r or not any(x.get('source_ids') for x in r.get('local_edge_refs',[])):continue
                a,b=str(r.get('source_global_id','')),str(r.get('target_global_id',''))
                other=b if a==tail else a if b==tail else ''
                if not other or other in nodes or other not in snap.entities:continue
                vals=relevance(rid)

                order=sorted(range(len(vals)),key=lambda j:(-vals[j]*(.8 if j in used else 1.),j))
                j=order[0];match=vals[j]
                if match<opt.min_relation:continue
                c=clamp(r.get('confidence',.5));v=match*(.7+.3*c)
                candidates.append((v,j,rid,other))
            for v,j,rid,other in sorted(candidates,key=lambda x:(-x[0],x[2],x[3]))[:opt.beam_width]:
                ne=edges+((rid,j,v),);nn=nodes+(other,)
                geom=math.exp(sum(math.log(max(1e-8,t[2])) for t in ne)/len(ne))
                diversity=len({t[1] for t in ne})/len(ne)

                p=anchor*geom*(.8+.2*diversity)*(.95**(len(ne)-1))
                nxt.append((nn,ne,anchor,p))

        unique={}
        for item in sorted(nxt,key=lambda a:(-a[3],a[0],a[1])):
            key=tuple(t[0] for t in item[1]);key=min(key,key[::-1])
            unique.setdefault(key,item)
        ranked=list(unique.values());reserved=[];roots=set()
        for item in ranked:
            if item[0][0] not in roots:
                reserved.append(item);roots.add(item[0][0])
                if len(reserved)>=opt.beam_width:break
        beam=(reserved+[item for item in ranked if item not in reserved])[:opt.beam_width]
        for nn,ne,anchor,p in beam:
            path={'nodes':list(nn),'relations':[t[0] for t in ne],'score':p}
            if trace:path.update(intents=[t[1] for t in ne],edge_scores=[t[2] for t in ne])
            paths.append(path)
            for rid,j,v in ne:

                score=.55*v+.45*p
                old=found.get(rid)
                if old is None or score>old[0]:found[rid]=(score,j,v,p)
        if not beam:break


    represented={x[1] for x in found.values()}
    for j,hm in enumerate(relation_hits if not path_only else []):
        if j in represented:continue
        for rid,sim in sorted(hm.items(),key=lambda x:(-x[1],x[0]))[:2]:
            if rid in found or not any(x.get('source_ids') for x in snap.relations[rid].get('local_edge_refs',[])):continue
            match=relevance(rid)[j]
            if match>=opt.min_relation:found[rid]=(.5*match,j,match,.0)


    groups=defaultdict(list)
    for rid,row in found.items():groups[row[1]].append((rid,row))
    for g in groups.values():g.sort(key=lambda x:(-x[1][0],x[0]))
    chosen=[]
    for k in range(opt.max_facts):
        more=False
        for j in sorted(groups):
            if k<len(groups[j]) and len(chosen)<opt.max_facts:
                chosen.append(groups[j][k]);more=True
        if not more or len(chosen)>=opt.max_facts:break


    totals=defaultdict(float);quality=defaultdict(float)
    for rid,(score,j,v,p) in chosen:
        totals[j]+=score;quality[j]=max(quality[j],score)
    facts=[]
    for rid,(score,j,v,p) in chosen:
        r=snap.relations[rid];a=str(r.get('source_global_id',''));b=str(r.get('target_global_id',''))
        label=str(r.get('relation','') or r.get('keywords',''))
        text=f'{names(snap,a)[0]} | {label} | {names(snap,b)[0]}'
        weight=quality[j]*score/max(totals[j],1e-12)/max(1,len(intents))
        facts.append(Fact(rid,j,score,p,text,tuple(sorted(set(r.get('owner_clients',[])))),weight))
    return facts,paths,len(seeds)


