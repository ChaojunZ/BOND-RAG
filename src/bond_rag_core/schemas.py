from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class HotpotDocument:
    doc_id: str
    title: str
    sentences: list[str]
    query_ids: list[str] = field(default_factory=list)
    supporting_query_ids: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        indexed = "\n".join(f"[{idx}] {sentence}" for idx, sentence in enumerate(self.sentences))
        return f"Title: {self.title}\n{indexed}"


@dataclass(slots=True)
class HotpotQuery:
    query_id: str
    question: str
    answer: str
    query_type: str
    level: str
    context_titles: list[str]
    supporting_facts: list[tuple[str, int]]
    support_titles: list[str]
    document_clients: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class EntityFingerprint:
    client_id: str
    local_entity_id: str
    normalized_name: str
    display_name: str
    entity_type: str
    description_digest: str
    degree: int
    neighbor_names: list[str]
    relation_terms: list[str]
    embedding: list[float]
    source_ids: list[str]
    file_paths: list[str] = field(default_factory=list)
    version: int = 1


@dataclass(slots=True)
class PublishedRelation:
    client_id: str
    local_source_id: str
    local_target_id: str
    source_name: str
    target_name: str
    description: str
    keywords: str
    normalized_relation: str
    embedding: list[float]
    weight: float
    source_ids: list[str]
    file_paths: list[str]
    version: int = 1


@dataclass(slots=True)
class CanonicalEntity:
    global_id: str
    canonical_name: str
    aliases: list[str]
    entity_types: list[str]
    owner_clients: list[str]
    local_refs: list[dict[str, Any]]
    embedding: list[float]
    alignment_confidence: float = 1.0
    descriptions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GlobalRelation:
    global_id: str
    source_global_id: str
    target_global_id: str
    normalized_relation: str
    description: str
    keywords: str
    owner_clients: list[str]
    local_edge_refs: list[dict[str, Any]]
    evidence_refs: list[dict[str, str]]
    embedding: list[float]
    support_count: int
    confidence: float
    direction_confidence: float = 1.0
    version: int = 2


@dataclass(slots=True)
class QueryKeywords:

    low_level: list[str]
    high_level: list[str]
    answer_type: str = "UNKNOWN"
    question_mode: str = "FACTOID"


@dataclass(slots=True)
class PathEvidenceRequest:
    query: str
    client_id: str
    path_id: str
    entity_names: list[str]
    relation_labels: list[str]
    local_edge_refs: list[dict[str, Any]]
    local_entity_refs: list[dict[str, Any]] = field(default_factory=list)
    max_chunks: int = 4
    fallback_expansion_chunks: int = 2
    entity_pointer_chunks: int = 2
    path_ids: list[str] = field(default_factory=list)
    pointer_confidence: float = 0.0
    allow_unrestricted_fallback: bool = True
    unrestricted_fallback_chunks: int = 1
    pointer_strict_threshold: float = 0.82
    pointer_soft_threshold: float = 0.55
    candidate_multiplier: int = 4

    @property
    def all_path_ids(self) -> list[str]:
        values = [self.path_id, *self.path_ids]
        return list(dict.fromkeys(item for item in values if item))


@dataclass(slots=True)
class EvidenceChunk:
    client_id: str
    chunk_id: str
    doc_id: str
    file_path: str
    content: str
    source: str
    score: float
    path_ids: list[str] = field(default_factory=list)
    relation_ids: list[str] = field(default_factory=list)
    pointer_confidence: float = 0.0
    semantic_score: float = 0.0
    routing_score: float = 0.0
    final_score: float = 0.0


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value
