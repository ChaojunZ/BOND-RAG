from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def hash_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def normalize(x):
    x = np.asarray(x, np.float32)
    if not x.size: return x
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def cosine_matrix(a,b):
    a = normalize(np.asarray(a,np.float32))
    b = normalize(np.asarray(b,np.float32))
    return a @ b.T


def top_b(scores, n):
    return sorted(scores, key=lambda x:(-float(scores[x]), x))[:n]


def records_jsonl(path):
    path = Path(path)
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False,indent=2,default=str),encoding='utf8')
    tmp.replace(path)


def index_dir(config, override=None):
    if override: return Path(override)
    return Path(config.project_root)/'runs'/'baselines'/Path(config.data.prepared_dir).name


def budget(config, b=None):
    v=config.retrieval.target_clients if b is None else int(b)
    if not 1<=v<=config.data.num_clients:raise ValueError('Invalid budget B')
    return v


def safe_ids(config):
    return [f'client-{i:02d}' for i in range(config.data.num_clients)]


def partition_records(config):
    root=Path(config.data.prepared_dir)
    return {c:records_jsonl(root/f'{c}.documents.jsonl') for c in safe_ids(config)}


def validate_test_disjoint(test_queries,train_queries):
    tests={q['query_id'] for q in test_queries}
    train={q['query_id'] for q in train_queries}
    overlap=tests&train
    if overlap:raise ValueError(f'TRAIN/TEST LEAKAGE: {len(overlap)} overlapping query IDs, first={sorted(overlap)[:3]}')
    if not train:raise ValueError('Empty training queries')
