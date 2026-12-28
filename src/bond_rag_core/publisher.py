from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .alignment import AlignmentResult, EntityAligner
from .config import PublicationConfig
from .local_node import LocalLightRAGNode
from .schemas import EntityFingerprint, PublishedRelation


@dataclass(slots=True)
class PublicationBundle:
    fingerprints: list[EntityFingerprint]
    alignment: AlignmentResult
    relations: list[PublishedRelation]


class BoundaryAwareGraphPublisher:

    def __init__(self, config: PublicationConfig) -> None:
        self.config = config
        self.aligner = EntityAligner(config)

    async def publish(self, clients: dict[str, LocalLightRAGNode]) -> PublicationBundle:
        fingerprint_batches = await asyncio.gather(
            *(client.export_entity_fingerprints(self.config) for client in clients.values())
        )
        fingerprints = [item for batch in fingerprint_batches for item in batch]
        alignment = self.aligner.align(fingerprints)
        relation_batches = await asyncio.gather(
            *(
                client.publish_boundary_relations(
                    alignment.boundary_local_ids.get(client_id, set()), self.config
                )
                for client_id, client in clients.items()
            )
        )
        relations = [item for batch in relation_batches for item in batch]
        return PublicationBundle(fingerprints, alignment, relations)
