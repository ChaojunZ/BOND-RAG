from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import initialize_share_data

from .alignment import AlignmentResult
from .config import PublicationConfig, RetrievalConfig
from .schemas import CanonicalEntity, GlobalRelation, PublishedRelation
from .utils import cosine_similarity, mean_vectors, stable_hash, token_jaccard

logger = logging.getLogger(__name__)


def _jdump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _jload(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return default


@dataclass(slots=True)
class CloudGraphSnapshot:
    entities: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: dict[str, dict[str, Any]] = field(default_factory=dict)
    entity_to_relations: dict[str, list[str]] = field(default_factory=dict)


@dataclass(slots=True)
class _RelationCluster:
    source_global_id: str
    target_global_id: str
    members: list[PublishedRelation] = field(default_factory=list)

    @property
    def centroid(self) -> list[float]:
        return mean_vectors(item.embedding for item in self.members)

    @property
    def label(self) -> str:
        labels = [item.normalized_relation for item in self.members if item.normalized_relation]
        return max(labels, key=len, default="related")


class CloudGraphStore:

    def __init__(
        self,
        working_dir: str | Path,
        *,
        embedding_func,
        retrieval: RetrievalConfig,
        publication: PublicationConfig,
    ) -> None:
        initialize_share_data()
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_func = embedding_func
        self.retrieval = retrieval
        self.publication = publication
        global_config = {
            "working_dir": str(self.working_dir),
            "embedding_batch_num": 32,
            "max_graph_nodes": 200000,
            "vector_db_storage_cls_kwargs": {
                "cosine_better_than_threshold": retrieval.cloud_cosine_threshold
            },
        }
        self.graph = NetworkXStorage(
            namespace="cloud_global_graph",
            workspace="cloud",
            global_config=global_config,
            embedding_func=embedding_func,
        )
        self.entity_index = NanoVectorDBStorage(
            namespace="cloud_entities",
            workspace="cloud",
            global_config=global_config,
            embedding_func=embedding_func,
            meta_fields={"content", "global_id", "kind", "canonical_name"},
        )
        self.relation_index = NanoVectorDBStorage(
            namespace="cloud_relations",
            workspace="cloud",
            global_config=global_config,
            embedding_func=embedding_func,
            meta_fields={"content", "global_id", "kind", "source_global_id", "target_global_id", "relation"},
        )
        self._initialized = False
        self._snapshot: CloudGraphSnapshot | None = None

    async def initialize(self) -> None:
        if self._initialized:
            return
        await self.graph.initialize()
        await self.entity_index.initialize()
        await self.relation_index.initialize()
        self._initialized = True

    async def close(self) -> None:
        if not self._initialized:
            return
        await self.graph.finalize()
        await self.entity_index.finalize()
        await self.relation_index.finalize()
        self._initialized = False

    async def reset(self) -> None:
        await self.initialize()
        results = await asyncio.gather(
            self.graph.drop(), self.entity_index.drop(), self.relation_index.drop()
        )
        failures = [item for item in results if item.get("status") != "success"]
        if failures:
            raise RuntimeError(f"Failed to reset cloud stores: {failures}")
        self._snapshot = None

    def _cluster_relations(
        self,
        relations: list[PublishedRelation],
        alignment: AlignmentResult,
    ) -> list[_RelationCluster]:
        pair_groups: dict[tuple[str, str], list[PublishedRelation]] = defaultdict(list)
        for relation in relations:
            source = alignment.local_to_global.get((relation.client_id, relation.local_source_id))
            target = alignment.local_to_global.get((relation.client_id, relation.local_target_id))
            if not source or not target or source == target:
                continue
            pair = (
                (source, target)
                if self.publication.relation_directional_merge
                else tuple(sorted((source, target)))
            )
            pair_groups[pair].append(relation)

        clusters: list[_RelationCluster] = []
        for (source, target), members in sorted(pair_groups.items()):
            local_clusters: list[_RelationCluster] = []
            for relation in sorted(
                members,
                key=lambda item: (item.normalized_relation, item.client_id, item.local_source_id, item.local_target_id),
            ):
                best_cluster = None
                best_score = -1.0
                for cluster in local_clusters:
                    semantic = max(0.0, cosine_similarity(relation.embedding, cluster.centroid))
                    lexical = token_jaccard(relation.normalized_relation, cluster.label)
                    score = 0.70 * semantic + 0.30 * lexical
                    if score > best_score:
                        best_score = score
                        best_cluster = cluster
                if best_cluster is not None and best_score >= self.publication.relation_merge_threshold:
                    best_cluster.members.append(relation)
                else:
                    local_clusters.append(_RelationCluster(source, target, [relation]))
            clusters.extend(local_clusters)
        return clusters

    def _materialize_global_relations(
        self,
        published: list[PublishedRelation],
        alignment: AlignmentResult,
    ) -> list[GlobalRelation]:
        result: list[GlobalRelation] = []
        for cluster in self._cluster_relations(published, alignment):
            members = cluster.members
            local_refs: list[dict[str, Any]] = []
            evidence_refs: list[dict[str, Any]] = []
            endpoint_confidences: list[float] = []
            for item in members:
                source_conf = float(
                    alignment.local_confidence.get(
                        (item.client_id, item.local_source_id), 1.0
                    )
                )
                target_conf = float(
                    alignment.local_confidence.get(
                        (item.client_id, item.local_target_id), 1.0
                    )
                )
                endpoint_confidence = min(source_conf, target_conf)
                endpoint_confidences.append(endpoint_confidence)
                pointer_confidence = min(
                    1.0,
                    0.55
                    + 0.20 * endpoint_confidence
                    + 0.15 * min(1.0, max(0.0, float(item.weight)))
                    + 0.10 * int(bool(item.source_ids)),
                )
                local_refs.append(
                    {
                        "client_id": item.client_id,
                        "local_source_id": item.local_source_id,
                        "local_target_id": item.local_target_id,
                        "source_ids": item.source_ids,
                        "file_paths": item.file_paths,
                        "alignment_confidence": endpoint_confidence,
                        "pointer_confidence": pointer_confidence,
                    }
                )
                default_path = item.file_paths[0] if item.file_paths else ""
                for source_id in item.source_ids:
                    evidence_refs.append(
                        {
                            "client_id": item.client_id,
                            "chunk_id": source_id,
                            "file_path": default_path,
                            "pointer_confidence": pointer_confidence,
                        }
                    )

            identity = "|".join(
                [cluster.source_global_id, "->", cluster.target_global_id, cluster.label]
            )
            descriptions = [item.description for item in members if item.description]
            keywords = [item.keywords for item in members if item.keywords]
            owner_count = len({item.client_id for item in members})
            support_count = len(
                {(ref["client_id"], ref["chunk_id"]) for ref in evidence_refs}
            )
            alignment_confidence = sum(endpoint_confidences) / max(
                1, len(endpoint_confidences)
            )
            relation_confidence = min(
                1.0,
                0.36
                + 0.24 * alignment_confidence
                + 0.14 * min(1.0, owner_count / 2.0)
                + 0.12 * min(1.0, support_count / 3.0)
                + 0.14 * min(1.0, len(members) / 3.0),
            )
            result.append(
                GlobalRelation(
                    global_id=stable_hash(identity, "GR:"),
                    source_global_id=cluster.source_global_id,
                    target_global_id=cluster.target_global_id,
                    normalized_relation=cluster.label,
                    description=max(descriptions, key=len, default=cluster.label),
                    keywords=max(keywords, key=len, default=cluster.label),
                    owner_clients=sorted({item.client_id for item in members}),
                    local_edge_refs=local_refs,
                    evidence_refs=evidence_refs,
                    embedding=cluster.centroid,
                    support_count=support_count,
                    confidence=relation_confidence,
                    direction_confidence=1.0 if self.publication.relation_directional_merge else 0.70,
                )
            )
        return result

    async def build(
        self,
        entities: list[CanonicalEntity],
        published_relations: list[PublishedRelation],
        alignment: AlignmentResult,
    ) -> dict[str, int]:
        await self.initialize()
        await self.reset()
        relations = self._materialize_global_relations(published_relations, alignment)

        entity_nodes: list[tuple[str, dict[str, Any]]] = []
        entity_vectors: dict[str, dict[str, Any]] = {}
        for entity in entities:
            entity_nodes.append(
                (
                    entity.global_id,
                    {
                        "kind": "entity",
                        "canonical_name": entity.canonical_name,
                        "aliases_json": _jdump(entity.aliases),
                        "entity_types_json": _jdump(entity.entity_types),
                        "owner_clients_json": _jdump(entity.owner_clients),
                        "local_refs_json": _jdump(entity.local_refs),
                        "alignment_confidence": float(entity.alignment_confidence),
                    },
                )
            )
            entity_vectors[entity.global_id] = {
                "content": (
                    f"entity: {entity.canonical_name}\n"
                    f"aliases: {', '.join(entity.aliases)}\n"
                    f"types: {', '.join(entity.entity_types)}"
                ),
                "global_id": entity.global_id,
                "kind": "entity",
                "canonical_name": entity.canonical_name,
            }

        relation_nodes: list[tuple[str, dict[str, Any]]] = []
        connector_edges: list[tuple[str, str, dict[str, Any]]] = []
        relation_vectors: dict[str, dict[str, Any]] = {}
        entity_name_by_id = {entity.global_id: entity.canonical_name for entity in entities}
        for relation in relations:
            relation_nodes.append(
                (
                    relation.global_id,
                    {
                        "kind": "relation",
                        "source_global_id": relation.source_global_id,
                        "target_global_id": relation.target_global_id,
                        "relation": relation.normalized_relation,
                        "description": relation.description,
                        "keywords": relation.keywords,
                        "owner_clients_json": _jdump(relation.owner_clients),
                        "local_edge_refs_json": _jdump(relation.local_edge_refs),
                        "evidence_refs_json": _jdump(relation.evidence_refs),
                        "support_count": int(relation.support_count),
                        "confidence": float(relation.confidence),
                        "direction_confidence": float(relation.direction_confidence),
                        "version": int(relation.version),
                    },
                )
            )
            connector_edges.extend(
                [
                    (relation.source_global_id, relation.global_id, {"role": "source"}),
                    (relation.target_global_id, relation.global_id, {"role": "target"}),
                ]
            )
            relation_vectors[relation.global_id] = {
                "content": (
                    f"relation: {relation.normalized_relation}\n"
                    f"source: {entity_name_by_id.get(relation.source_global_id, relation.source_global_id)}\n"
                    f"target: {entity_name_by_id.get(relation.target_global_id, relation.target_global_id)}\n"
                    f"description: {relation.description}\nkeywords: {relation.keywords}"
                ),
                "global_id": relation.global_id,
                "kind": "relation",
                "source_global_id": relation.source_global_id,
                "target_global_id": relation.target_global_id,
                "relation": relation.normalized_relation,
            }

        await self.graph.upsert_nodes_batch(entity_nodes + relation_nodes)
        await self.graph.upsert_edges_batch(connector_edges)
        await self.entity_index.upsert(entity_vectors)
        await self.relation_index.upsert(relation_vectors)
        await self.graph.index_done_callback()
        await self.entity_index.index_done_callback()
        await self.relation_index.index_done_callback()
        self._snapshot = None
        logger.info("Built cloud graph with %d entities and %d relations", len(entities), len(relations))
        return {"entities": len(entities), "relations": len(relations), "connectors": len(connector_edges)}

    async def load_snapshot(self, force: bool = False) -> CloudGraphSnapshot:
        await self.initialize()
        if self._snapshot is not None and not force:
            return self._snapshot
        nodes = await self.graph.get_all_nodes()
        entities: dict[str, dict[str, Any]] = {}
        relations: dict[str, dict[str, Any]] = {}
        entity_to_relations: dict[str, list[str]] = defaultdict(list)
        for node in nodes:
            node_id = str(node["id"])
            if node.get("kind") == "entity":
                entities[node_id] = {
                    **node,
                    "aliases": _jload(node.get("aliases_json"), []),
                    "entity_types": _jload(node.get("entity_types_json"), []),
                    "owner_clients": _jload(node.get("owner_clients_json"), []),
                    "local_refs": _jload(node.get("local_refs_json"), []),
                    "alignment_confidence": float(node.get("alignment_confidence", 1.0)),
                }
            elif node.get("kind") == "relation":
                relation = {
                    **node,
                    "owner_clients": _jload(node.get("owner_clients_json"), []),
                    "local_edge_refs": _jload(node.get("local_edge_refs_json"), []),
                    "evidence_refs": _jload(node.get("evidence_refs_json"), []),
                    "support_count": int(node.get("support_count", 0)),
                    "confidence": float(node.get("confidence", 0.0)),
                    "direction_confidence": float(node.get("direction_confidence", 1.0)),
                }
                relations[node_id] = relation
                entity_to_relations[str(node["source_global_id"])].append(node_id)
                entity_to_relations[str(node["target_global_id"])].append(node_id)
        self._snapshot = CloudGraphSnapshot(entities, relations, dict(entity_to_relations))
        return self._snapshot

    async def search_entities(self, query: str, top_k: int) -> list[dict[str, Any]]:
        await self.initialize()
        return await self.entity_index.query(query, top_k=top_k)

    async def search_relations(self, query: str, top_k: int) -> list[dict[str, Any]]:
        await self.initialize()
        return await self.relation_index.query(query, top_k=top_k)
