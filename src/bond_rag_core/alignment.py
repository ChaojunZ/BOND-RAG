from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from rapidfuzz.fuzz import ratio

from .config import PublicationConfig
from .schemas import CanonicalEntity, EntityFingerprint
from .utils import cosine_similarity, mean_vectors, normalize_entity_name, stable_hash, token_jaccard


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass(slots=True)
class AlignmentResult:
    entities: list[CanonicalEntity]
    local_to_global: dict[tuple[str, str], str]
    boundary_local_ids: dict[str, set[str]]
    local_confidence: dict[tuple[str, str], float]


class EntityAligner:

    def __init__(self, config: PublicationConfig) -> None:
        self.config = config

    @staticmethod
    def _alias_forms(value: str) -> set[str]:
        raw = str(value or "").strip()
        normalized = normalize_entity_name(raw)
        forms = {normalized} if normalized else set()


        without_suffix = normalize_entity_name(
            raw.rsplit("(", 1)[0].strip() if raw.endswith(")") and "(" in raw else raw
        )
        if without_suffix:
            forms.add(without_suffix)
        tokens = [token for token in normalized.split() if token]
        if len(tokens) >= 2:
            acronym = "".join(token[0] for token in tokens if token[0].isalnum())
            if len(acronym) >= 2:
                forms.add(acronym)
        return forms

    def score(self, a: EntityFingerprint, b: EntityFingerprint) -> float:
        a_forms = self._alias_forms(a.display_name) | self._alias_forms(a.normalized_name)
        b_forms = self._alias_forms(b.display_name) | self._alias_forms(b.normalized_name)
        name_score = max(
            (ratio(left, right) / 100.0 for left in a_forms for right in b_forms),
            default=0.0,
        )
        embedding_score = max(0.0, cosine_similarity(a.embedding, b.embedding))
        a_type = a.entity_type.casefold().strip()
        b_type = b.entity_type.casefold().strip()
        unknown = {"", "unknown", "other"}
        if a_type == b_type:
            type_score = 1.0
        elif a_type in unknown or b_type in unknown:
            type_score = 0.70
        else:
            type_score = 0.10
        neighborhood_score = token_jaccard(
            " ".join(a.neighbor_names + a.relation_terms),
            " ".join(b.neighbor_names + b.relation_terms),
        )
        source_overlap = token_jaccard(" ".join(a.file_paths), " ".join(b.file_paths))
        return min(
            1.0,
            0.44 * name_score
            + 0.30 * embedding_score
            + 0.10 * type_score
            + 0.12 * neighborhood_score
            + 0.04 * source_overlap,
        )

    @staticmethod
    def _cluster_members(uf: UnionFind, size: int, root: int) -> list[int]:
        return [index for index in range(size) if uf.find(index) == root]

    def _consistent_merge(
        self,
        uf: UnionFind,
        rows: list[EntityFingerprint],
        left: int,
        right: int,
    ) -> bool:
        left_members = self._cluster_members(uf, len(rows), uf.find(left))
        right_members = self._cluster_members(uf, len(rows), uf.find(right))
        left_clients = {rows[index].client_id for index in left_members}
        right_clients = {rows[index].client_id for index in right_members}


        if left_clients & right_clients:
            return False
        cross_scores = [
            self.score(rows[a], rows[b]) for a in left_members for b in right_members
        ]
        return bool(cross_scores) and min(cross_scores) >= self.config.alignment_cluster_floor

    def align(self, fingerprints: Iterable[EntityFingerprint]) -> AlignmentResult:
        rows = list(fingerprints)
        uf = UnionFind(len(rows))
        exact_groups: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            for form in self._alias_forms(row.display_name) | self._alias_forms(row.normalized_name):
                if form:
                    exact_groups[form].append(index)

        for indices in exact_groups.values():
            for left, right in combinations(sorted(set(indices)), 2):
                a, b = rows[left], rows[right]
                if a.client_id == b.client_id:
                    continue
                a_type = a.entity_type.casefold().strip()
                b_type = b.entity_type.casefold().strip()
                type_compatible = (
                    a_type == b_type
                    or a_type in {"", "unknown", "other"}
                    or b_type in {"", "unknown", "other"}
                )
                neighborhood = token_jaccard(
                    " ".join(a.neighbor_names + a.relation_terms),
                    " ".join(b.neighbor_names + b.relation_terms),
                )
                semantic = cosine_similarity(a.embedding, b.embedding)
                if type_compatible or (semantic >= 0.90 and neighborhood >= 0.35):
                    if self._consistent_merge(uf, rows, left, right):
                        uf.union(left, right)


        blocks: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(rows):
            name = row.normalized_name.strip()
            tokens = name.split()
            if len(name) <= self.config.exact_name_only_for_short_names:
                continue
            keys = {"prefix:" + name[:4]}
            if tokens and len(tokens[0]) >= 4:
                keys.add("first:" + tokens[0][:4])
            if tokens and len(tokens[-1]) >= 4:
                keys.add("last:" + tokens[-1][:4])
            for key in keys:
                blocks[key].append(idx)
        possible: set[tuple[int, int]] = set()
        for indices in blocks.values():

            if len(indices) > 512:
                continue
            for left, right in combinations(indices, 2):
                if rows[left].client_id != rows[right].client_id:
                    possible.add((left, right))
        best_partner: dict[int, tuple[float, int]] = {}
        candidates: list[tuple[float, int, int]] = []
        for left, right in sorted(possible):
            a, b = rows[left], rows[right]
            if uf.find(left) == uf.find(right):
                continue
            name_score = ratio(a.normalized_name, b.normalized_name) / 100.0
            if (name_score < self.config.alignment_name_floor
                and not (self._alias_forms(a.display_name) & self._alias_forms(b.display_name))):
                continue
            score = self.score(a, b)
            if score >= self.config.alignment_threshold:
                candidates.append((score, left, right))
                if score > best_partner.get(left, (-1.0, -1))[0]:
                    best_partner[left] = (score, right)
                if score > best_partner.get(right, (-1.0, -1))[0]:
                    best_partner[right] = (score, left)

        for score, left, right in sorted(candidates, reverse=True):
            if self.config.alignment_mutual_nn:
                if best_partner.get(left, (-1.0, -1))[1] != right:
                    continue
                if best_partner.get(right, (-1.0, -1))[1] != left:
                    continue
            if self._consistent_merge(uf, rows, left, right):
                uf.union(left, right)

        clusters: dict[int, list[EntityFingerprint]] = defaultdict(list)
        for index, row in enumerate(rows):
            clusters[uf.find(index)].append(row)

        canonical_entities: list[CanonicalEntity] = []
        local_to_global: dict[tuple[str, str], str] = {}
        local_confidence: dict[tuple[str, str], float] = {}
        boundary_local_ids: dict[str, set[str]] = defaultdict(set)

        for cluster in clusters.values():
            representative = sorted(
                cluster,
                key=lambda row: (-row.degree, -len(row.display_name), row.display_name.casefold()),
            )[0]
            canonical_key = "|".join(sorted(f"{r.client_id}:{r.local_entity_id}" for r in cluster))
            global_id = stable_hash(canonical_key, "GE:")
            owners = sorted({row.client_id for row in cluster})
            cross_scores = [
                self.score(a, b)
                for a, b in combinations(cluster, 2)
                if a.client_id != b.client_id
            ]
            cluster_confidence = (
                min(cross_scores) if cross_scores else 1.0
            )
            local_refs = []
            for row in sorted(cluster, key=lambda item: (item.client_id, item.local_entity_id)):
                if len(cluster) == 1:
                    row_confidence = 1.0
                else:
                    row_scores = [
                        self.score(row, other)
                        for other in cluster
                        if other.client_id != row.client_id
                    ]
                    row_confidence = max(row_scores, default=cluster_confidence)
                local_confidence[(row.client_id, row.local_entity_id)] = row_confidence
                local_refs.append(
                    {
                        "client_id": row.client_id,
                        "local_entity_id": row.local_entity_id,
                        "source_ids": list(row.source_ids),
                        "file_paths": list(row.file_paths),
                        "alignment_confidence": float(row_confidence),
                    }
                )

            entity = CanonicalEntity(
                global_id=global_id,
                canonical_name=representative.display_name,
                aliases=sorted({row.display_name for row in cluster}),
                entity_types=sorted({row.entity_type for row in cluster}),
                owner_clients=owners,
                local_refs=local_refs,
                embedding=mean_vectors(row.embedding for row in cluster),
                alignment_confidence=float(cluster_confidence),
                descriptions=sorted({row.description_digest for row in cluster}),
            )
            canonical_entities.append(entity)
            for row in cluster:
                local_to_global[(row.client_id, row.local_entity_id)] = global_id
                if len(owners) > 1 and (
                    cluster_confidence >= self.config.boundary_confidence_floor
                    or self.config.publish_uncertain_boundaries
                ):
                    boundary_local_ids[row.client_id].add(row.local_entity_id)

        canonical_entities.sort(key=lambda item: item.global_id)
        return AlignmentResult(
            canonical_entities,
            local_to_global,
            dict(boundary_local_ids),
            local_confidence,
        )
