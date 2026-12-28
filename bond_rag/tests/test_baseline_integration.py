import asyncio,dataclasses,sys,unittest
from types import SimpleNamespace,ModuleType
from unittest.mock import AsyncMock,patch
import numpy as np
from bond_rag_core.router import RoutePlan
from bond_rag_core.schemas import EvidenceChunk,PathEvidenceRequest,QueryKeywords
from bond_rag.runner import query
from bond_rag.options import Options
from baselines.adapters import mkp_qa,resllm,publication

@dataclasses.dataclass
class QR:
    question:str
    answer:str
    evidence:list
    ranked_titles:list
    selected_clients:list
    metadata:dict

class BaselineIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self,method):
        ids=[f"client-{i:02d}" for i in range(3)]
        requests={c:PathEvidenceRequest("q",c,"p",[],[],[]) for c in ids}
        async def plan(*args):
            return RoutePlan(requests,ids,0.,1.,{})
        async def embed(texts,context=None):
            return np.asarray([[1.,0.] for _ in texts],dtype=np.float32)
        clients={
            c:SimpleNamespace(fetch_path_evidence=AsyncMock(return_value=[
                EvidenceChunk(c,"chunk-"+c,"doc-"+c,"hotpot://"+c,"evidence "+c,"local",1.)
            ]))
            for c in ids
        }
        conf=SimpleNamespace(
            retrieval=SimpleNamespace(target_clients=2,final_top_k=5,final_evidence_chunks=10,
                max_chunks_per_document=2,reader_max_tokens=128),
            data=SimpleNamespace(seed=43,num_clients=3))
        x=SimpleNamespace(c=conf,clients=clients,router=SimpleNamespace(plan=plan),embed=embed,
                          llm=SimpleNamespace(),_bond_no_answer=True)
        async def fuse_chunks(embed,question,chunks,*args,**kwargs):
            return [e.file_path.split("://",1)[1] for e in chunks],chunks,len(chunks)
        fake_system=ModuleType("bond_rag_core.system");fake_system.QueryResult=QR;fake_system.fuse_chunks=fuse_chunks
        if method=="mkp_qa":
            head={"head":{},"key":{"clients":ids}}
            with patch.dict(sys.modules,{"bond_rag_core.system":fake_system}), \
                 patch.object(mkp_qa,"probabilities",return_value={ids[0]:.9,ids[1]:.8,ids[2]:.1}), \
                 patch.object(mkp_qa,"gate",return_value=(ids[:2],{"entropy":.2})), \
                 patch.object(mkp_qa,"weighted_fuse",new=AsyncMock(side_effect=fuse_chunks)):
                pred,extra=await query(x,"question",QueryKeywords([],[]),method,Options(),checkpoint=head)
        else:
            reg={c:{"items":[{"title":c,"keywords":["test"],"vector":[1.,0.]}]} for c in ids}
            idx=publication.card_index(reg)
            with patch.dict(sys.modules,{"bond_rag_core.system":fake_system}), \
                 patch.object(publication,"query_cards",return_value=({c:c for c in ids},{},{c:1. for c in ids})), \
                 patch.object(resllm,"select",new=AsyncMock(return_value=(ids[:2],{c:.5 for c in ids},{"yes":.8}))):
                pred,extra=await query(x,"question",QueryKeywords([],[]),method,Options(),publication_index=idx)
        self.assertEqual(set(pred.selected_clients),set(ids[:2]))
        self.assertEqual(sum(c.fetch_path_evidence.await_count for c in clients.values()),2)
        self.assertEqual(extra["pool_chunks"],2)
        self.assertEqual(set(extra["policy_scores"]),set(ids))

    async def test_mkp_qa_selection_and_fusion(self):
        await self._run("mkp_qa")

    async def test_resllm_selection(self):
        await self._run("resllm")

if __name__=="__main__":unittest.main()
