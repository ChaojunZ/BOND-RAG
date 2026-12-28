from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

from lightrag import LightRAG, QueryParam
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.llm_roles import RoleLLMConfig

from .config import LocalRAGConfig, PublicationConfig
from .schemas import (
    EntityFingerprint,
    EvidenceChunk,
    PathEvidenceRequest,
    PublishedRelation,
)
from .utils import (
    chunks,
    jsonl_read,
    normalize_entity_name,
    normalize_relation_label,
    safe_float,
    split_graph_field,
    stable_hash,
)

logger = logging.getLogger(__name__)

async def _disabled_vlm(*_: Any, **__: Any) -> str:
    raise RuntimeError(
        "The HotpotQA BOND-RAG pipeline is text-only; the LightRAG VLM role is disabled."
    )


class LocalLightRAGNode:

    def __init__(
        self,
        client_id: str,
        working_dir: str | Path,
        *,
        llm_func,
        embedding_func,
        model_name: str,
        llm_binding: str,
        llm_host: str,
        config: LocalRAGConfig,
    ) -> None:
        self.client_id = client_id
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_func = embedding_func
        self.config = config


        role_purposes = {
            "extract": "entity_relation_extraction",
            "keyword": "keyword_extraction",
            "query": "lightrag_query_generation",
        }
        role_llm_configs = {
            role: RoleLLMConfig(


                func=None,
                kwargs={"bond_role": role},
                max_async=config.max_async_llm,
                metadata={
                    "binding": llm_binding,
                    "model": model_name,
                    "host": llm_host,
                    "purpose": purpose,
                },
            )
            for role, purpose in role_purposes.items()
        }
        role_llm_configs["vlm"] = RoleLLMConfig(
            func=_disabled_vlm,
            max_async=1,
            metadata={
                "binding": "disabled",
                "model": "none",
                "host": "none",
                "purpose": "hotpot_text_only",
            },
        )

        self.rag = LightRAG(
            working_dir=str(self.working_dir),
            workspace=client_id,
            llm_model_func=llm_func,
            llm_model_name=model_name,
            role_llm_configs=role_llm_configs,
            embedding_func=embedding_func,
            graph_storage="NetworkXStorage",
            vector_storage="NanoVectorDBStorage",
            kv_storage="JsonKVStorage",
            doc_status_storage="JsonDocStatusStorage",
            chunk_token_size=config.chunk_token_size,
            chunk_overlap_token_size=config.chunk_overlap_token_size,
            top_k=config.top_k,
            chunk_top_k=config.chunk_top_k,
            entity_extract_max_gleaning=config.entity_extract_max_gleaning,
            entity_extraction_use_json=config.entity_extraction_use_json,
            llm_model_max_async=config.max_async_llm,
            embedding_func_max_async=config.max_async_embedding,
            cosine_better_than_threshold=config.cosine_threshold,
            enable_llm_cache=True,
            addon_params={"language": "English"},
        )
        self._initialized = False

    async def initialize(self) -> None:
        if not self._initialized:
            await self.rag.initialize_storages()
            self._initialized = True

    async def close(self) -> None:
        if self._initialized:
            await self.rag.finalize_storages()
            self._initialized = False

    async def index_documents_file(self, documents_file: str | Path) -> int:
        rows = jsonl_read(documents_file)
        await self.initialize()
        indexed = 0
        for batch in chunks(rows, self.config.insert_batch_size):
            texts = [str(row["text"]) for row in batch]
            ids = [str(row["doc_id"]) for row in batch]
            file_paths = [f"hotpot://{row['title']}" for row in batch]
            await self.rag.ainsert(texts, ids=ids, file_paths=file_paths)
            indexed += len(batch)
            logger.info("%s indexed %d/%d documents", self.client_id, indexed, len(rows))
        return indexed

    async def _graph_snapshot(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        await self.initialize()
        nodes, edges = await asyncio.gather(
            self.rag.chunk_entity_relation_graph.get_all_nodes(),
            self.rag.chunk_entity_relation_graph.get_all_edges(),
        )
        return nodes, edges

    async def export_entity_fingerprints(
        self, publication: PublicationConfig
    ) -> list[EntityFingerprint]:
        nodes, edges = await self._graph_snapshot()
        neighbors: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for edge in edges:
            source = str(edge["source"])
            target = str(edge["target"])
            relation_text = str(edge.get("keywords") or edge.get("description") or "")
            neighbors[source].append((target, relation_text))
            neighbors[target].append((source, relation_text))

        contents: list[str] = []
        prepared: list[dict[str, Any]] = []
        for node in nodes:
            local_id = str(node["id"])
            display = local_id.strip('"')
            entity_type = str(node.get("entity_type") or "UNKNOWN")
            description = str(node.get("description") or "")
            linked = sorted(
                neighbors.get(local_id, []),
                key=lambda item: (normalize_entity_name(item[0]), item[1]),
            )[: publication.max_neighbors_per_entity]
            neighbor_names = [normalize_entity_name(item[0]) for item in linked]
            relation_terms = [normalize_relation_label(item[1]) for item in linked if item[1]]
            signature = (
                f"entity: {display}\ntype: {entity_type}\n"
                f"neighbors: {', '.join(neighbor_names)}\nrelations: {', '.join(relation_terms)}"
            )
            if publication.publish_descriptions and description:
                signature += f"\ndescription: {description}"
            contents.append(signature)
            prepared.append(
                {
                    "local_entity_id": local_id,
                    "display_name": display,
                    "normalized_name": normalize_entity_name(display),
                    "entity_type": entity_type,
                    "description_digest": stable_hash(description, "desc-"),
                    "degree": len(neighbors.get(local_id, [])),
                    "neighbor_names": neighbor_names,
                    "relation_terms": relation_terms,
                    "source_ids": split_graph_field(node.get("source_id"), GRAPH_FIELD_SEP),
                    "file_paths": split_graph_field(node.get("file_path"), GRAPH_FIELD_SEP),
                }
            )

        if not contents:
            return []
        embeddings = await self.embedding_func(contents, context="document")
        return [
            EntityFingerprint(
                client_id=self.client_id,
                embedding=embeddings[index].astype("float32").tolist(),
                **item,
            )
            for index, item in enumerate(prepared)
        ]

    async def publish_boundary_relations(
        self,
        boundary_local_entity_ids: set[str],
        publication: PublicationConfig,
    ) -> list[PublishedRelation]:
        if not boundary_local_entity_ids:
            return []
        _, edges = await self._graph_snapshot()
        adjacency: dict[str, set[str]] = defaultdict(set)
        edge_lookup: list[dict[str, Any]] = []
        for edge in edges:
            source, target = str(edge["source"]), str(edge["target"])
            adjacency[source].add(target)
            adjacency[target].add(source)
            edge_lookup.append(edge)

        selected_nodes = set(boundary_local_entity_ids)
        frontier = deque((node, 0) for node in boundary_local_entity_ids)
        visited = set(boundary_local_entity_ids)
        while frontier:
            node, depth = frontier.popleft()
            if depth >= publication.boundary_hops:
                continue
            for neighbor in adjacency.get(node, set()):
                selected_nodes.add(neighbor)
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append((neighbor, depth + 1))

        selected_edges = [
            edge
            for edge in edge_lookup
            if str(edge["source"]) in selected_nodes
            and str(edge["target"]) in selected_nodes
            and (
                str(edge["source"]) in boundary_local_entity_ids
                or str(edge["target"]) in boundary_local_entity_ids
                or publication.boundary_hops > 1
            )
        ]
        contents: list[str] = []
        prepared: list[dict[str, Any]] = []
        for edge in selected_edges:
            source = str(edge["source"])
            target = str(edge["target"])
            description = str(edge.get("description") or "")
            keywords = str(edge.get("keywords") or "")
            relation_label = normalize_relation_label(keywords or description)
            contents.append(
                f"source: {source}\ntarget: {target}\nrelation: {keywords}\ndescription: {description}"
            )
            prepared.append(
                {
                    "local_source_id": source,
                    "local_target_id": target,
                    "source_name": source.strip('"'),
                    "target_name": target.strip('"'),
                    "description": description,
                    "keywords": keywords,
                    "normalized_relation": relation_label,
                    "weight": safe_float(edge.get("weight"), 1.0),
                    "source_ids": split_graph_field(edge.get("source_id"), GRAPH_FIELD_SEP),
                    "file_paths": split_graph_field(edge.get("file_path"), GRAPH_FIELD_SEP),
                }
            )
        if not contents:
            return []
        embeddings = await self.embedding_func(contents, context="document")
        return [
            PublishedRelation(
                client_id=self.client_id,
                embedding=embeddings[index].astype("float32").tolist(),
                **item,
            )
            for index, item in enumerate(prepared)
        ]

    async def fetch_path_evidence(self, request: PathEvidenceRequest) -> list[EvidenceChunk]:
        await self.initialize()
        request_path_ids = request.all_path_ids
        chunk_to_paths: dict[str, set[str]] = defaultdict(set)
        chunk_to_relations: dict[str, set[str]] = defaultdict(set)
        chunk_pointer_confidence: dict[str, float] = defaultdict(float)
        relation_chunk_ids: list[str] = []

        for ref in request.local_edge_refs:
            if ref.get("client_id") != self.client_id:
                continue
            relation_id = str(ref.get("relation_id") or "")
            ref_confidence = float(
                ref.get("pointer_confidence", request.pointer_confidence)
            )
            for chunk_id in ref.get("source_ids", []):
                chunk_id = str(chunk_id)
                if not chunk_id:
                    continue
                if chunk_id not in relation_chunk_ids:
                    relation_chunk_ids.append(chunk_id)
                chunk_to_paths[chunk_id].update(
                    str(item) for item in ref.get("path_ids", request_path_ids) if item
                )
                chunk_pointer_confidence[chunk_id] = max(
                    chunk_pointer_confidence[chunk_id], ref_confidence
                )
                if relation_id:
                    chunk_to_relations[chunk_id].add(relation_id)

        entity_chunk_ids: list[str] = []
        entity_file_paths: dict[str, set[str]] = defaultdict(set)
        for ref in request.local_entity_refs:
            if ref.get("client_id") != self.client_id:
                continue
            source_ids = [str(item) for item in ref.get("source_ids", []) if item]
            file_paths = [str(item) for item in ref.get("file_paths", []) if item]
            ref_confidence = float(
                ref.get("alignment_confidence", request.pointer_confidence)
            )
            if not source_ids and ref.get("local_entity_id"):
                node = await self.rag.chunk_entity_relation_graph.get_node(
                    str(ref["local_entity_id"])
                )
                if node:
                    source_ids = split_graph_field(node.get("source_id"), GRAPH_FIELD_SEP)
                    file_paths = split_graph_field(node.get("file_path"), GRAPH_FIELD_SEP)
            for chunk_id in source_ids:
                if chunk_id not in entity_chunk_ids:
                    entity_chunk_ids.append(chunk_id)
                chunk_to_paths[chunk_id].update(
                    str(item) for item in ref.get("path_ids", request_path_ids) if item
                )
                chunk_pointer_confidence[chunk_id] = max(
                    chunk_pointer_confidence[chunk_id], ref_confidence
                )
                entity_file_paths[chunk_id].update(file_paths)

        evidence: dict[str, EvidenceChunk] = {}
        direct_doc_ids: set[str] = set()
        direct_file_paths: set[str] = set()
        document_relations: dict[tuple[str, str], set[str]] = defaultdict(set)

        async def add_direct(
            chunk_ids: list[str], source: str, limit: int | None = None
        ) -> None:
            if limit is not None:
                chunk_ids = chunk_ids[:limit]
            if not chunk_ids:
                return
            rows = await self.rag.text_chunks.get_by_ids(chunk_ids)
            for chunk_id, row in zip(chunk_ids, rows):
                if not row or not row.get("content"):
                    continue
                doc_id = str(row.get("full_doc_id") or "")
                file_path = str(row.get("file_path") or "")
                if not file_path and entity_file_paths.get(chunk_id):
                    file_path = sorted(entity_file_paths[chunk_id])[0]
                relation_ids = sorted(chunk_to_relations[chunk_id])
                confidence = max(
                    0.0,
                    min(
                        1.0,
                        chunk_pointer_confidence.get(
                            chunk_id, request.pointer_confidence
                        ),
                    ),
                )
                if doc_id:
                    direct_doc_ids.add(doc_id)
                if file_path:
                    direct_file_paths.add(file_path)
                document_relations[(doc_id, file_path)].update(relation_ids)
                prior = 0.56 + 0.42 * confidence
                if source == "cloud_entity_pointer":
                    prior -= 0.04
                item = EvidenceChunk(
                    client_id=self.client_id,
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    file_path=file_path,
                    content=str(row["content"]),
                    source=source,
                    score=max(0.0, min(1.0, prior)),
                    path_ids=sorted(chunk_to_paths[chunk_id] or set(request_path_ids)),
                    relation_ids=relation_ids,
                    pointer_confidence=confidence,
                )
                existing = evidence.get(chunk_id)
                if existing is None or item.score > existing.score:
                    evidence[chunk_id] = item
                else:
                    existing.path_ids = sorted(
                        set(existing.path_ids) | set(item.path_ids)
                    )
                    existing.relation_ids = sorted(
                        set(existing.relation_ids) | set(item.relation_ids)
                    )
                    existing.pointer_confidence = max(
                        existing.pointer_confidence, item.pointer_confidence
                    )


        direct_limit = max(1, request.max_chunks - max(1, request.unrestricted_fallback_chunks))
        await add_direct(
            relation_chunk_ids,
            "cloud_relation_pointer",
            limit=direct_limit,
        )
        remaining_direct = max(0, direct_limit - len(evidence))
        await add_direct(
            [item for item in entity_chunk_ids if item not in evidence],
            "cloud_entity_pointer",
            min(remaining_direct, max(0, request.entity_pointer_chunks)),
        )

        candidate_k = max(
            request.max_chunks * max(2, request.candidate_multiplier),
            self.config.chunk_top_k,
        )
        param = QueryParam(
            mode="hybrid",
            only_need_context=True,
            top_k=self.config.top_k,
            chunk_top_k=candidate_k,
            hl_keywords=request.relation_labels,
            ll_keywords=request.entity_names,
            enable_rerank=False,
        )
        result = await self.rag.aquery_data(request.query, param)
        pointer_confidence = max(
            request.pointer_confidence,
            max(chunk_pointer_confidence.values(), default=0.0),
        )
        strict_pointer = bool(
            direct_doc_ids or direct_file_paths
        ) and pointer_confidence >= request.pointer_strict_threshold
        unrestricted_budget = max(0, request.unrestricted_fallback_chunks)
        if not strict_pointer:
            unrestricted_budget = max(
                unrestricted_budget,
                max(1, request.fallback_expansion_chunks),
            )
        if pointer_confidence < request.pointer_soft_threshold:
            unrestricted_budget = max(
                unrestricted_budget,
                max(2, request.fallback_expansion_chunks),
            )
        if not request.allow_unrestricted_fallback:
            unrestricted_budget = 0

        same_document_added = 0
        unrestricted_added = 0
        pool_limit = max(request.max_chunks * 3, request.max_chunks + 2)
        for rank, row in enumerate(result.get("data", {}).get("chunks", [])):
            content = str(row.get("content") or "")
            if not content:
                continue
            chunk_id = str(row.get("chunk_id") or stable_hash(content, "chunk-"))
            if chunk_id in evidence:
                continue
            doc_id = str(row.get("full_doc_id") or "")
            file_path = str(row.get("file_path") or "")
            same_document = bool(
                (doc_id and doc_id in direct_doc_ids)
                or (file_path and file_path in direct_file_paths)
            )
            rank_score = max(0.0, 0.86 - rank * 0.018)
            if same_document:
                source = "local_same_document_expansion"
                relation_ids = sorted(
                    document_relations.get((doc_id, file_path), set())
                )
                confidence = pointer_confidence
                same_document_added += 1
                score = rank_score + 0.04 * confidence
            else:
                if unrestricted_added >= unrestricted_budget:
                    continue
                unrestricted_added += 1
                source = "local_lightrag_fallback"
                relation_ids = []
                confidence = 0.0
                score = rank_score

            evidence[chunk_id] = EvidenceChunk(
                client_id=self.client_id,
                chunk_id=chunk_id,
                doc_id=doc_id,
                file_path=file_path,
                content=content,
                source=source,
                score=max(0.0, min(1.0, score)),
                path_ids=list(request_path_ids),
                relation_ids=relation_ids,
                pointer_confidence=confidence,
            )
            if len(evidence) >= pool_limit:
                break


        return sorted(
            evidence.values(),
            key=lambda item: (-item.score, -item.pointer_confidence, item.chunk_id),
        )[:pool_limit]
