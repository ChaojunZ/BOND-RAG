import unittest
from copy import deepcopy
from dataclasses import asdict
from bond_rag_core.router import CoverageRouter
from bond_rag_core.config import RetrievalConfig
from bond_rag_core.schemas import QueryKeywords
from bond_rag.native import install_router
from bond_rag.options import Options, METHODS
from bond_rag.routing import select
from bond_rag.model import BondRAGRouter, intent_matrix, augment_paths, strong_seeds, INTENT_MIX, PATH_GAIN
from bond_rag.tests.fixtures import Cloud, rel

class TestBondRAG(unittest.IsolatedAsyncioTestCase):
    async def test_native_requests_and_prior_unchanged(self):
        cfg=RetrievalConfig(min_clients=2,target_clients=2,max_clients=2)
        q='Which organization?';p=QueryKeywords(['Device A'],['supports protocol','specified by'])
        native=CoverageRouter(Cloud(),cfg,['A','B','C']);install_router(native)
        base=await native.plan(q,p,'all')
        x=BondRAGRouter(CoverageRouter(Cloud(),cfg,['A','B','C']),cfg,['A','B','C'],Options())
        result=await x.plan(q,p)
        self.assertEqual(x.last.priors,native._native_priors)
        self.assertEqual(set(result.routed_clients),{'A','B'})
        self.assertEqual(len(result.requests),2)
        for c,req in result.requests.items():self.assertEqual(asdict(req),asdict(base.requests[c]))
        self.assertTrue(x.last.paths)
        self.assertTrue(all(len(p['relations'])>=2 for p in x.last.paths))
        self.assertEqual(x.last.matrix['A']['anchor:0'],native._native_signals['A']['anchor:0'])
        self.assertGreater(x.last.matrix['B'].get('relation:0:1',0.),0.)
        self.assertTrue(all(0<=v<=1 for r in x.last.matrix.values() for v in r.values()))
        self.assertFalse(METHODS['bond_rag'][3]);self.assertFalse(METHODS['bond_rag'][4])
        repeat=await x.plan(q,p)
        self.assertEqual(result.routed_clients,repeat.routed_clients)
    async def test_no_graph_fallback_exact(self):
        cfg=RetrievalConfig(min_clients=2,target_clients=2,max_clients=2)
        cloud=Cloud();cloud.snap.relations={};cloud.snap.entity_to_relations={}
        p=QueryKeywords(['Device A'],['specified by']);q='question'
        native=CoverageRouter(cloud,cfg,['A','B','C']);install_router(native)
        base=await native.plan(q,p,'routed')
        x=BondRAGRouter(CoverageRouter(cloud,cfg,['A','B','C']),cfg,['A','B','C'],Options());out=await x.plan(q,p)
        self.assertEqual(x.last.matrix,native._native_signals)
        self.assertEqual(out.routed_clients,base.routed_clients)
        self.assertEqual(out.requests,base.requests)
        self.assertFalse(x.last.paths);self.assertFalse(x.last.facts)
    def test_intent_specific_floor_and_no_observation(self):
        s=Cloud().snap;clients=['A','B','C'];W={'A':{'anchor:0':.9,'relation:0:0':.8,'relation:0:1':.8},'B':{},'C':{}}
        out,n=intent_matrix(s,clients,W,{'a':{0:1.}}, {'r1':.8}, ['supports protocol','unrelated'], [{'r1':.95},{}], ['supports protocol','unrelated'])
        self.assertEqual(n,2);self.assertEqual(out['A']['anchor:0'],.9)
        self.assertAlmostEqual(out['A']['relation:0:1'],(1-INTENT_MIX)*.8)
        fallback,_=intent_matrix(s,clients,W,{'a':{0:1.}}, {'r1':.8}, ['unrelated','other'], [{},{}], ['unrelated','other'])
        self.assertEqual(fallback,W)
        self.assertGreaterEqual(out['A']['relation:0:0'],(1-INTENT_MIX)*.8)
        self.assertNotEqual(out['A']['relation:0:0'],.8)
        self.assertFalse(out['B']);self.assertFalse(out['C'])
        self.assertEqual(W['A']['relation:0:0'],.8)
    def test_path_support_max_no_single_owner_or_weak_path(self):
        s=Cloud().snap;W={'A':{'anchor:0':.9,'relation:0:0':.8},'B':{},'C':{}}
        p={'nodes':['a','p','o'],'relations':['r1','r2'],'intents':[0,1],'edge_scores':[.9,.8],'score':.6}
        seed=[(0,'a',1.)];intents=['supports protocol','specified by']
        out,paths,facts,count=augment_paths(W,[p,p],seed,s,intents)
        once=augment_paths(W,[p],seed,s,intents)[0]
        self.assertEqual(out,once);self.assertGreater(out['A']['relation:0:0'],.8)
        self.assertAlmostEqual(out['B']['relation:0:1'],PATH_GAIN*.6*.9)
        self.assertFalse(any(k.startswith('fact:') for r in out.values() for k in r))
        self.assertEqual(set(f.rid for f in facts),{'r1','r2'})
        self.assertEqual(augment_paths(W,[dict(p,score=.01)],seed,s,intents)[0],W)
        self.assertEqual(augment_paths(W,[dict(p,nodes=['a','p'],relations=['r1'],intents=[0],edge_scores=[.9])],seed,s,intents)[0],W)
        s.relations['r2']['owner_clients']=['A'];s.relations['r2']['local_edge_refs'][0]['client_id']='A'
        self.assertEqual(augment_paths(W,[p],seed,s,intents)[0],W)
        s.relations['r2']['owner_clients']=['B'];s.relations['r2']['local_edge_refs'][0]['client_id']='C'
        self.assertEqual(augment_paths(W,[p],seed,s,intents)[0],W)
    def test_strong_seed_bound(self):
        self.assertEqual(strong_seeds({'a':{0:.55},'b':{0:.8},'c':{0:1.}},Options(anchor_seeds=1)),[(0,'c',1.)])
