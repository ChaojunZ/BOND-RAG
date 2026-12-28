from __future__ import annotations
import hashlib, json, math
from pathlib import Path
from baselines.core import normalize, top_b


def signature():
    root=Path(__file__).parent
    files=[p for p in sorted(root.glob("*.py")) if p.name != "__init__.py"]
    payload={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def norm_question(q):
    return " ".join(str(q).casefold().split())


def strict_train(tests,train):
    ids={str(t["query_id"]) for t in tests}
    texts={norm_question(t["question"]) for t in tests}
    seen=set();seen_text=set()
    for t in train:
        i=str(t["query_id"]);s=norm_question(t["question"])
        if not s or not i or i in ids or s in texts or i in seen or s in seen_text:
            raise ValueError("Training/evaluation overlap or duplicate/empty training query")
        seen.add(i);seen_text.add(s)
    if len(train)<20:
        raise ValueError("Need at least 20 distinct non-evaluation training questions")


def ordered_ids(scores,b):
    if not 1<=b<=len(scores) or not all(math.isfinite(float(s)) for s in scores.values()):
        raise ValueError("Invalid budget/scores")
    return top_b(scores,b)
