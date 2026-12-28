from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def stable_hash(text: str, prefix: str = "", length: int = 20) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}{digest}"


def normalize_entity_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = value.strip().strip('"\'`“”‘’')
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
    return value.casefold().strip()


def normalize_relation_label(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    value = re.sub(r"[^\w\s-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    stop = {
        "the", "a", "an", "of", "to", "and", "or", "is", "are", "was", "were",
        "in", "on", "at", "for", "with", "by", "from", "as", "that", "this",
    }
    tokens = [token for token in value.split() if token not in stop]
    return " ".join(tokens[:24])


def split_graph_field(value: str | None, marker: str) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in str(value).split(marker) if item.strip()]


def cosine_similarity(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float32)
    bv = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(av, bv) / denom)


def mean_vectors(vectors: Iterable[Sequence[float]]) -> list[float]:
    rows = [np.asarray(v, dtype=np.float32) for v in vectors]
    if not rows:
        return []
    result = np.mean(np.stack(rows, axis=0), axis=0)
    norm = np.linalg.norm(result)
    if norm > 1e-12:
        result = result / norm
    return result.astype(np.float32).tolist()


def token_jaccard(a: str, b: str) -> float:
    sa = set(normalize_relation_label(a).split())
    sb = set(normalize_relation_label(b).split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size <= 0:
        raise ValueError("size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def json_dump(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload):
        payload = asdict(payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def json_load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl_write(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def jsonl_read(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def evidence_title(chunk) -> str:
    fp=str(chunk.file_path or '').strip()
    if fp.startswith('hotpot://'):return fp.removeprefix('hotpot://').strip()
    if fp and '/' not in fp:return fp
    for line in str(chunk.content or '').splitlines()[:2]:
        if line.casefold().startswith('title:'):
            return line.split(':',1)[1].strip()
    return ''
