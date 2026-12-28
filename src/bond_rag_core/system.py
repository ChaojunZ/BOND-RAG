from __future__ import annotations
import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from .config import SystemConfig
from .models import GenerationSettings, LocalSentenceEmbedding, build_qwen_llm
from .local_node import LocalLightRAGNode
from .cloud_graph import CloudGraphStore
from .publisher import BoundaryAwareGraphPublisher
from .analyzer import QueryAnalyzer
from .router import CoverageRouter
from .reader import read_answer
from .utils import json_dump, jsonl_read, token_jaccard, cosine_similarity, evidence_title as chunk_title
from .schemas import EvidenceChunk

log=logging.getLogger(__name__)


@dataclass
class QueryResult:
    question: str
    answer: str
    evidence: list[EvidenceChunk]
    ranked_titles: list[str]
    selected_clients: list[str]
    metadata: dict


async def fuse_chunks(embed, question:str, chunks:list[EvidenceChunk],top_k:int=5,
                      reader_chunks:int=10,max_per_doc:int=2):
    dedup={}
    for x in chunks:
        key=(x.client_id,x.chunk_id)
        if key not in dedup or x.score>dedup[key].score:dedup[key]=x
    values=list(dedup.values())
    if not values:return [],[],0
    vec=(await embed([question],context='query'))[0]
    pvec=await embed([e.content for e in values],context='document')
    for e,v in zip(values,pvec):
        title=chunk_title(e)

        sem=max(0.,cosine_similarity(vec,v))
        title_sem=token_jaccard(question,title) if title else 0.
        e.semantic_score=sem
        e.final_score=.78*sem+.10*title_sem+.08*max(0.,min(1.,e.pointer_confidence))+.04*e.score
    rank=sorted(values,key=lambda e:(-e.final_score,e.client_id,e.chunk_id))
    best_by_doc={}
    for e in rank:
        doc=chunk_title(e)
        if not doc: continue
        if doc not in best_by_doc:best_by_doc[doc]=e
    titles=list(best_by_doc)[:top_k]
    selected=[best_by_doc[t] for t in titles]
    counts=defaultdict(lambda:1)
    for e in rank:
        if len(selected)>=reader_chunks:break
        t=chunk_title(e)
        if t not in titles or e is best_by_doc[t]:continue
        if counts[t]>=max_per_doc:continue
        selected.append(e);counts[t]+=1
    return titles,selected,len(best_by_doc)


class BondFederation:
    def __init__(self,config:SystemConfig):
        self.c=config
        self.llm=build_qwen_llm(config.models,settings=GenerationSettings(
            config.models.max_new_tokens,config.models.max_input_tokens,config.models.temperature))
        self.emb_model=LocalSentenceEmbedding(config.models.embedding_model_path,
            batch_size=config.models.embedding_batch_size,
            max_length=config.models.embedding_max_length,
            query_prefix=config.models.query_prefix,
            trust_remote_code=config.models.trust_remote_code,
            device=config.models.embedding_device)
        self.embed=self.emb_model.as_lightrag_func()
        self.clients={}
        for i in range(config.data.num_clients):
            cid=f'client-{i:02d}'
            self.clients[cid]=LocalLightRAGNode(cid,Path(config.local_rag.working_root)/cid,
                llm_func=self.llm,embedding_func=self.embed,
                model_name=self.llm.model_name,llm_binding=self.llm.backend_name,
                llm_host=self.llm.host,config=config.local_rag)
        self.cloud=CloudGraphStore(config.retrieval.cloud_working_dir,embedding_func=self.embed,
                                   retrieval=config.retrieval,publication=config.publication)
        self.publisher=BoundaryAwareGraphPublisher(config.publication)
        self.analyzer=QueryAnalyzer(self.llm)
        self.router=CoverageRouter(self.cloud,config.retrieval,self.clients)
        self.ready=False

    async def initialize(self):
        if self.ready:return
        await self.llm.ensure_loaded()

        for client in self.clients.values():await client.initialize()
        await self.cloud.initialize()
        self.ready=True

    async def close(self):
        if self.ready:
            for client in self.clients.values():await client.close()
            await self.cloud.close();self.ready=False
        await self.llm.close()

    async def index_all(self):
        await self.initialize()
        prepared=Path(self.c.data.prepared_dir)
        sizes={}
        for cid,client in self.clients.items():
            size=await client.index_documents_file(prepared/f'{cid}.documents.jsonl')
            sizes[cid]=size
        return sizes

    async def build_cloud(self):
        await self.initialize()
        bundle=await self.publisher.publish(self.clients)
        stats=await self.cloud.build(bundle.alignment.entities,bundle.relations,bundle.alignment)
        stats.update({'published_fingerprints':len(bundle.fingerprints),
                      'published_relations':len(bundle.relations),
                      'shared_boundary_refs':sum(map(len,bundle.alignment.boundary_local_ids.values()))})
        json_dump(Path(self.c.retrieval.cloud_working_dir)/'build_stats.json',stats)
        return stats

    async def query(self,question:str,mode='routed',no_answer=False)->QueryResult:
        await self.initialize()
        t0=perf_counter()
        profile=await self.analyzer.analyze(question)
        t_analyzer=perf_counter()
        plan=await self.router.plan(question,profile,mode,self.c.data.seed)
        t_route=perf_counter()

        async def fetch(cid,req):
            t=perf_counter()
            rows=await self.clients[cid].fetch_path_evidence(req)
            return cid,rows,(perf_counter()-t)*1000
        fetched=await asyncio.gather(*(fetch(cid,req) for cid,req in plan.requests.items()))
        t_local=perf_counter()
        titles,evidence,pool_titles=await fuse_chunks(
            self.embed,question,[r for _c,rows,_t in fetched for r in rows],
            top_k=self.c.retrieval.final_top_k,
            reader_chunks=self.c.retrieval.final_evidence_chunks,
            max_per_doc=self.c.retrieval.max_chunks_per_document)
        t_fuse=perf_counter()
        answer='';parse_status='disabled'
        if not no_answer:
            reader=await read_answer(self.llm,question,evidence,self.c.retrieval.reader_max_tokens)
            answer=reader.answer;parse_status=reader.parse_status
        t_end=perf_counter()

        import json
        from dataclasses import asdict
        request_bytes=sum(len(json.dumps(asdict(req),ensure_ascii=False).encode('utf-8')) for req in plan.requests.values())
        response_bytes=sum(len(json.dumps([asdict(x) for x in rows],ensure_ascii=False).encode('utf-8')) for _c,rows,_t in fetched)
        return QueryResult(question,answer,evidence,titles,plan.routed_clients,
             {'mode':mode,'routed_clients':plan.routed_clients,'accessed_clients':list(plan.requests),
              'router_coverage':plan.coverage,'router_uncertainty':plan.uncertainty,
              'route_diagnostics':plan.diagnostic,'pool_unique_titles':pool_titles,
              'pool_titles':list(dict.fromkeys(chunk_title(x) for _c,rows,_t in fetched for x in rows if chunk_title(x))),
              'simulated_bytes':request_bytes+response_bytes,
              'simulated_request_bytes':request_bytes,'simulated_response_bytes':response_bytes,
              'message_count':2*len(plan.requests),
              'client_time_ms':{c:t for c,rows,t in fetched},
              'query_analysis_ms':(t_analyzer-t0)*1000,
              'cloud_routing_ms':(t_route-t_analyzer)*1000,
              'local_retrieval_wall_ms':(t_local-t_route)*1000,
              'fusion_ms':(t_fuse-t_local)*1000,
              'generation_ms':(t_end-t_fuse)*1000,
              'online_total_ms':(t_end-t0)*1000,'reader_parse_status':parse_status})
