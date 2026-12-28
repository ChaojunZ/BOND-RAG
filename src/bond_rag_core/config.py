from __future__ import annotations
from dataclasses import dataclass, field, fields
from pathlib import Path
import os
import yaml

@dataclass
class ModelConfig:
    qwen_api_base: str = 'http://127.0.0.1:8000/v1'
    qwen_model_name: str = 'Qwen/Qwen2.5-7B-Instruct'
    qwen_api_key: str = ''
    qwen_request_timeout: float = 600
    qwen_connect_timeout: float = 10
    qwen_max_retries: int = 2
    qwen_max_concurrency: int = 2
    max_new_tokens: int = 768
    max_input_tokens: int = 8192
    temperature: float = 0
    embedding_model_path: str = 'models/bge-m3'
    embedding_device: str = 'cuda:0'
    embedding_batch_size: int = 8
    embedding_max_length: int = 512
    trust_remote_code: bool = False
    query_prefix: str = ''

@dataclass
class DataConfig:
    hotpot_input: str = 'data/raw/hotpot_dev_distractor_v1.json'
    prepared_dir: str = 'data/hotpot300_random_10clients'
    num_queries: int = 300
    seed: int = 42
    num_clients: int = 10
    partition: str = 'random'

@dataclass
class LocalRAGConfig:
    working_root: str = 'runs/hotpot300/clients'
    chunk_token_size: int = 700
    chunk_overlap_token_size: int = 80
    top_k: int = 16
    chunk_top_k: int = 20
    entity_extract_max_gleaning: int = 0
    entity_extraction_use_json: bool = True
    max_async_llm: int = 2
    max_async_embedding: int = 1
    insert_batch_size: int = 4
    client_index_concurrency: int = 1
    cosine_threshold: float = 0.18

@dataclass
class PublicationConfig:
    boundary_hops: int = 1
    max_neighbors_per_entity: int = 32
    publish_descriptions: bool = False
    alignment_threshold: float = 0.80
    alignment_name_floor: float = 0.64
    relation_merge_threshold: float = 0.80
    exact_name_only_for_short_names: int = 3
    alignment_mutual_nn: bool = True
    alignment_cluster_floor: float = 0.70
    boundary_confidence_floor: float = 0.66
    publish_uncertain_boundaries: bool = True
    relation_directional_merge: bool = True

@dataclass
class RetrievalConfig:
    cloud_working_dir: str = 'runs/hotpot300/cloud'
    cloud_cosine_threshold: float = 0.12
    anchor_top_k: int = 10
    relation_top_k: int = 32
    max_clients: int = 3
    min_clients: int = 2
    target_clients: int = 2
    route_uncertainty_threshold: float = 0.40
    max_chunks_per_client: int = 6
    final_top_k: int = 5
    final_evidence_chunks: int = 10
    max_chunks_per_document: int = 2
    unrestricted_fallback_chunks: int = 2
    fallback_expansion_chunks: int = 2
    entity_pointer_chunks: int = 2
    local_candidate_multiplier: int = 5
    pointer_strict_threshold: float = 0.82
    pointer_soft_threshold: float = 0.55
    reader_max_tokens: int = 160

@dataclass
class SystemConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    local_rag: LocalRAGConfig = field(default_factory=LocalRAGConfig)
    publication: PublicationConfig = field(default_factory=PublicationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    project_root: str = field(default='', init=False)
    config_path: str = field(default='', init=False)


def _load_section(cls, raw: dict | None):
    raw = raw or {}
    known = {f.name for f in fields(cls) if f.init}
    extra = set(raw)-known
    if extra:
        raise ValueError(f'Unknown {cls.__name__} settings: {sorted(extra)}')
    return cls(**raw)


def load_config(path: str | Path) -> SystemConfig:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if set(raw)-{'models','data','local_rag','publication','retrieval'}:
        raise ValueError('Unknown config section')
    c = SystemConfig(**{name:_load_section(cls, raw.get(name)) for name,cls in [
        ('models',ModelConfig),('data',DataConfig),('local_rag',LocalRAGConfig),
        ('publication',PublicationConfig),('retrieval',RetrievalConfig)]})
    root = path.parent.parent if path.parent.name=='configs' else path.parent
    c.project_root=str(root)
    c.config_path=str(path)
    for obj,key in [(c.data,'hotpot_input'),(c.data,'prepared_dir'),
                    (c.local_rag,'working_root'),(c.retrieval,'cloud_working_dir'),
                    (c.models,'embedding_model_path')]:
        raw_path=os.path.expandvars(str(getattr(obj,key)))
        if key=='embedding_model_path' and raw_path not in ('',) and '/' in raw_path and not raw_path.startswith(('./','../','/','models/')):

            continue
        expanded=Path(raw_path).expanduser()
        if not expanded.is_absolute(): expanded=root/expanded
        setattr(obj,key,str(expanded.resolve()))
    if c.data.num_clients<2 or c.retrieval.max_clients>c.data.num_clients:
        raise ValueError('Invalid client budget')
    if c.retrieval.min_clients>c.retrieval.target_clients or c.retrieval.target_clients>c.retrieval.max_clients:
        raise ValueError('min_clients <= target_clients <= max_clients required')
    if c.data.partition not in ('random','support_cut'):
        raise ValueError('partition must be random or support_cut')
    return c
