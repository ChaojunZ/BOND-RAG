from bond_rag_core.alignment import EntityAligner
from bond_rag_core.config import PublicationConfig
from bond_rag_core.schemas import EntityFingerprint

def fp(client,name,vec=None):
    return EntityFingerprint(client_id=client,local_entity_id=client+name,normalized_name=name.lower(),
      display_name=name,entity_type='PERSON',description_digest='hash',degree=2,
      neighbor_names=['named subject'],relation_terms=['related'],embedding=vec or [.6,.8],source_ids=[])

def test_same_entity_cross_client_united():
    a=EntityAligner(PublicationConfig())
    r=a.align([fp('c0','Avery Smith'),fp('c1','Avery Smith')])
    assert len(r.entities)==1
    assert len(r.boundary_local_ids['c0'])==1

def test_different_entity_not_merged():
    a=EntityAligner(PublicationConfig())
    r=a.align([fp('c0','Avery Smith'),fp('c1','Brenda Jones')])
    assert len(r.entities)==2

def test_same_client_not_force_merged():
    a=EntityAligner(PublicationConfig())
    r=a.align([fp('c0','Avery Smith'),fp('c0','Avery Smith')])
    assert len(r.entities)==2
