from __future__ import annotations
import asyncio
import types
from collections import defaultdict

from .native import router_source, once, compile_fn
from bond_rag_core.router import CoverageRouter, RoutePlan
from bond_rag_core.utils import token_jaccard
from .routing import FactRouter, QueryCloud, select, coverage, objective
from .signals import Signals, Fact, clamp, discover, hit_map, rel_text, names


INTENT_MIX = .50
PATH_GAIN = .65
ROOT_MIN = .78
PATH_MIN = .30
INTENT_MIN = .10


def install_capture(native):
    fn = CoverageRouter.plan
    source = router_source(fn)
    source = once(source, '    ranking=sorted(self.client_ids,key=lambda x:(-priors[x],x))',
                  '    self._bond_entities={e:dict(entity_scores[e]) for e in sorted(selected_entities)}\n'
                  '    self._bond_relation_hits=dict(r_hits)\n'
                  '    ranking=sorted(self.client_ids,key=lambda x:(-priors[x],x))')
    native.plan = types.MethodType(compile_fn(fn, source), native)


def owner_conf(rel, clients):
    owners = set(rel.get('owner_clients', [])) & set(clients)
    out = {}
    for ref in rel.get('local_edge_refs', []):
        c = ref.get('client_id')
        if c not in owners or not any(str(s).strip() for s in ref.get('source_ids', []) if s):
            continue
        val = clamp(ref.get('pointer_confidence', rel.get('confidence', .5)))
        if val > 0:
            out[c] = max(out.get(c, 0.), val)
    return out


def intent_response(rid, rel, intent, hits):
    lex = clamp(token_jaccard(intent, rel_text(rel))) if rel_text(rel).strip() else 0.
    sem = clamp(hits.get(rid, 0.))
    return max(sem, .8 * lex), lex


def intent_matrix(snap, clients, original, entity_scores, native_hits, intents, intent_hits, native_intents):
    specific = {c: {} for c in clients}
    active = set()
    for eid, scores in sorted(entity_scores.items()):
        for rid in snap.entity_to_relations.get(eid, [])[:100]:
            r = snap.relations.get(rid)
            if not r:
                continue

            native_text = str(r.get('relation', '')) + ' ' + str(r.get('keywords', ''))
            oldlex = max((token_jaccard(h, native_text) for h in native_intents), default=0.)
            if max(native_hits.get(rid, 0.), .8 * oldlex) < INTENT_MIN:
                continue
            conf = clamp(r.get('confidence', .5))
            owners = owner_conf(r, clients)
            for k, (h, hits) in enumerate(zip(intents, intent_hits)):
                sim, lex = intent_response(rid, r, h, hits)
                if sim < INTENT_MIN:
                    continue
                for j, a in sorted(scores.items()):
                    key = f'relation:{j}:{k}'
                    val = clamp((.55 * sim + .20 * lex + .25 * clamp(a)) * (.6 + .4 * conf))
                    for c in owners:
                        specific[c][key] = max(specific[c].get(key, 0.), val)
                        active.add(key)
    W = {c: dict(original.get(c, {})) for c in clients}


    keys = {k for row in W.values() for k in row if k.startswith('relation:')}
    active_anchors = {k.rsplit(':', 1)[0] for k in active}
    corrected = {k for k in keys if k.rsplit(':', 1)[0] in active_anchors}
    for c in clients:
        for k in sorted(corrected):
            old = W[c].get(k, 0.)
            new = specific[c].get(k, 0.)
            v = (1. - INTENT_MIX) * old + INTENT_MIX * new
            if v > 0:
                W[c][k] = v
    return W, len(corrected)


def strong_seeds(entity_scores, opt):
    groups = defaultdict(list)
    for eid, row in sorted(entity_scores.items()):
        for j, a in sorted(row.items()):
            if a >= ROOT_MIN:
                groups[j].append((j, eid, clamp(a)))
    return [item for j in sorted(groups) for item in sorted(groups[j], key=lambda x: (-x[2], x[1]))[:opt.anchor_seeds]]


def augment_paths(W, paths, seeds, snap, intents):
    root = {}
    for j, eid, a in seeds:
        if eid not in root or (a, -j) > (root[eid][1], -root[eid][0]):
            root[eid] = (j, a)
    bonus = {c: {} for c in W}
    accepted = []
    fact_data = {}
    for p in paths:
        rids = p['relations']
        js = p['intents']
        es = p['edge_scores']
        nodes = p['nodes']
        quality = clamp(p['score'])
        if len(rids) < 2 or quality < PATH_MIN or nodes[0] not in root:
            continue
        if not (len(nodes) == len(rids)+1 and len(rids) == len(js) == len(es)):
            raise ValueError('Malformed path trace')
        if any(not 0 <= k < len(intents) for k in js):
            raise ValueError('Invalid path intent index')
        owners = [owner_conf(snap.relations[rid], W) for rid in rids]
        if any(not o for o in owners) or set.intersection(*(set(o) for o in owners)):
            continue
        j = root[nodes[0]][0]
        accepted.append(dict(p, anchor=j))
        for index, (rid, k, edge, os) in enumerate(zip(rids, js, es, owners)):
            key = f'relation:{j}:{k}'
            for c, conf in os.items():
                u = min(quality, clamp(edge)) * conf
                bonus[c][key] = max(bonus[c].get(key, 0.), u)
            rel = snap.relations[rid]
            label = str(rel.get('relation', '') or rel.get('keywords', ''))
            text = f"{names(snap, nodes[index])[0]} | {label} | {names(snap, nodes[index+1])[0]}"
            strength = min(quality, clamp(edge))
            old = fact_data.get(rid)

            if old is None or (strength, quality, -k) > (old.relevance, old.path_score, -old.intent):
                fact_data[rid] = Fact(rid, k, strength, quality, text, tuple(sorted(os)), PATH_GAIN*strength)
    out = {c: dict(row) for c, row in W.items()}
    count = 0
    for c in out:
        for k, u in sorted(bonus[c].items()):
            w = out[c].get(k, 0.)
            v = w + PATH_GAIN * (1. - w) * u
            if v > w:
                out[c][k] = v
                count += 1
    return out, accepted, [fact_data[k] for k in sorted(fact_data)], count


class BondRAGRouter(FactRouter):
    def __init__(self, native, config, client_ids, options):
        install_capture(native)
        super().__init__(native, config, client_ids, options, 'bond_rag', 'coverage', False, False)

    async def plan(self, question, profile, mode='routed', seed=42):
        if mode != 'routed':
            raise ValueError('BondRAGRouter accepts fixed routed mode only')
        self.native.cloud.clear()
        base = await self.native.plan(question, profile, 'all', seed)
        original = self.native._native_signals
        priors = dict(self.native._native_priors)
        snap = await self.native.cloud.load_snapshot()
        anchors = list(dict.fromkeys(profile.low_level))[:6] or [question]

        intents = list(profile.high_level[:6]) or [question]
        scores = self.native._bond_entities
        r_hits = self.native._bond_relation_hits
        seeds = strong_seeds(scores, self.opt)
        W = {c: dict(original.get(c, {})) for c in self.client_ids}
        paths, facts, accepted, changed, active = [], [], [], 0, 0


        if snap.relations and scores:
            rh = await asyncio.gather(*(self.native.cloud.search_relations(h, self.opt.relation_hits) for h in intents))
            hm = [hit_map(x, snap.relations) for x in rh]
            W, active = intent_matrix(snap, self.client_ids, original, scores, r_hits, intents, hm, profile.high_level)
            if seeds and any(snap.entity_to_relations.get(eid) for _, eid, _ in seeds):


                _, paths, _ = discover(snap, anchors, intents, [], hm, r_hits, self.opt, 'path',
                                       seeds_override=seeds, trace=True, path_only=True)
                W, accepted, facts, changed = augment_paths(W, paths, seeds, snap, intents)
        self.last = Signals(facts, W, priors, accepted, len(seeds))
        chosen = select(W, priors, self.c.target_clients, 'coverage', self.opt.prior)
        cov = coverage(W, chosen)


        requests = {c: base.requests[c] for c in chosen}
        return RoutePlan(requests, chosen, 1.-cov, cov, {
            'mode': 'bond_rag_requirement_coverage', 'signals': len({k for row in W.values() for k in row}),
            'fact_count': len(facts), 'path_count': len(accepted), 'seed_count': len(seeds),
            'candidate_path_count': len(paths), 'intent_dimensions': active,
            'enhanced_client_dimensions': changed, 'intent_mix': INTENT_MIX, 'path_gain': PATH_GAIN,
            'root_min': ROOT_MIN, 'path_min': PATH_MIN, 'objective': objective(W, priors, chosen, self.opt.prior),
            'native_request_templates': True, 'recovery': False, 'fact_fusion': False,
        })
