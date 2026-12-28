import asyncio
from types import SimpleNamespace
from bond_rag_core.schemas import QueryKeywords
from bond_rag_core.router import CoverageRouter, _sim_names
from bond_rag_core.config import RetrievalConfig

class FakeCloud:
    def __init__(self):
        self.s=SimpleNamespace(
            entities={'E1':{'canonical_name':'Alpha Film','aliases':[], 'owner_clients':['client-00'],
                            'local_refs':[{'client_id':'client-00','local_entity_id':'A','source_ids':['ck1']}], 'alignment_confidence':1.},
                      'E2':{'canonical_name':'Beta Film','aliases':[], 'owner_clients':['client-01'],
                            'local_refs':[{'client_id':'client-01','local_entity_id':'B','source_ids':['ck2']}], 'alignment_confidence':1.}},
            relations={'R1':{'relation':'directed by','keywords':'directed by', 'owner_clients':['client-00'],
                             'confidence':.9,'local_edge_refs':[{'client_id':'client-00','source_ids':['ck1']} ]},
                       'R2':{'relation':'directed by','keywords':'directed by', 'owner_clients':['client-01'],
                             'confidence':.9,'local_edge_refs':[{'client_id':'client-01','source_ids':['ck2']} ]}},
            entity_to_relations={'E1':['R1'],'E2':['R2']})
    async def load_snapshot(self):return self.s
    async def search_entities(self,q,top_k=5):
        name='E1' if 'alpha' in q.lower() else 'E2' if 'beta' in q.lower() else 'NA'
        return [{'id':name,'distance':.88}] if name!='NA' else []
    async def search_relations(self,q,top_k):return [{'id':'R1','distance':.9},{'id':'R2','distance':.9}]


def router():
    c=RetrievalConfig(min_clients=2,target_clients=2,max_clients=3)
    return CoverageRouter(FakeCloud(),c,[f'client-{i:02d}' for i in range(4)])


def profile():return QueryKeywords(['Alpha Film','Beta Film'],['directed by'])


def test_direct_coverage_two_clients():
    p=asyncio.run(router().plan('Who directed Alpha Film and Beta Film?',profile()))
    assert set(p.routed_clients)=={'client-00','client-01'}
    assert p.coverage>.9
    assert any(r.local_edge_refs for r in p.requests.values())


def test_all_mode_hits_tenants():
    p=asyncio.run(router().plan('Who directed Alpha Film and Beta Film?',profile(),'all'))
    assert len(p.requests)==4


def test_random_deterministic_and_independent_of_gold():
    a=asyncio.run(router().plan('Who directed Alpha Film?',profile(),'random',42))
    b=asyncio.run(router().plan('Who directed Alpha Film?',profile(),'random',42))
    assert a.routed_clients==b.routed_clients
    assert len(a.routed_clients)==2


def test_semantic_baseline_keeps_budget():
    a=asyncio.run(router().plan('Who directed Alpha Film?',profile(),'semantic'))
    assert len(a.routed_clients)==2


def test_bad_mode_rejected():
    import pytest
    with pytest.raises(ValueError):asyncio.run(router().plan('Q',profile(),'garbage'))


def test_name_match():
    assert _sim_names('Alpha Film','Alpha Film')==1.
    assert _sim_names('Alpha Film','unrelated description')==0.
