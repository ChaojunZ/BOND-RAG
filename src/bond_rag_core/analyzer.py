from __future__ import annotations

import logging
import re
from typing import Any

from .schemas import QueryKeywords
from .utils import normalize_entity_name

from .models import QwenLLM

logger = logging.getLogger(__name__)


class QueryAnalyzer:

    _GENERIC_ANCHORS = {
        "actor", "actress", "artist", "author", "band", "book", "city",
        "composer", "country", "creator", "director", "event", "film",
        "group", "language", "location", "movie", "name", "novel", "park",
        "person", "place", "school", "series", "singer", "song", "state",
        "team", "work", "year", "rock band", "drama film", "miniseries",
        "radar station", "western shore", "character", "occupation",
    }

    _RELATION_TERMS = (
        "also known as", "born", "capital", "chose its name", "composed",
        "created", "creator", "designated", "directed", "featured",
        "founded", "included", "inspired", "located", "member", "opened",
        "played", "recorded", "related", "released", "set in", "shared",
        "starred", "written", "wrote",
    )

    def __init__(self, llm: "QwenLLM") -> None:
        self.llm = llm

    async def analyze(self, query: str) -> QueryKeywords:
        prompt = f"""Analyze the question for graph retrieval.
Return one JSON object with exactly these fields:
- low_level_keywords: concrete named entities or exact concepts that should anchor graph search.
- high_level_keywords: short relation intents required to connect the anchors to the answer.
- answer_type: one coarse type from PERSON, LOCATION, ORGANIZATION, DATE, NUMBER, WORK, EVENT, GROUP, BOOLEAN, OTHER, UNKNOWN.
- question_mode: one of FACTOID, BOOLEAN, COMPARISON.
Do not answer the question. Copy complete names and titles from the question.
Do not use generic words such as actor, artist, film, creator, country or year
as anchors when a concrete name or title is present.
Question: {query}"""
        try:
            payload = await self.llm.json(prompt, role="query_analyzer")
            low = self._clean(payload.get("low_level_keywords"))
            high = self._clean(payload.get("high_level_keywords"))
            answer_type = self._answer_type(payload.get("answer_type"))
            question_mode = self._question_mode(payload.get("question_mode"), query)
        except Exception as exc:
            logger.warning("Keyword analysis failed, using deterministic fallback: %s", exc)
            low, high, answer_type, question_mode = self._fallback(query)

        low = self._prioritize_anchors(query, low)
        high = self._prioritize_relations(query, high, low)
        if not low:
            low = [query]
        if not high:
            high = [query]
        return QueryKeywords(
            low_level=low[:12],
            high_level=high[:12],
            answer_type=answer_type,
            question_mode=question_mode,
        )

    @staticmethod
    def _clean(value: Any) -> list[str]:
        if isinstance(value, str):
            value = re.split(r"[,;\n]+", value)
        if not isinstance(value, list):
            return []
        return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))

    @classmethod
    def _is_generic_anchor(cls, value: str) -> bool:
        normalized = normalize_entity_name(value)
        tokens = normalized.split()
        if normalized in cls._GENERIC_ANCHORS:
            return True
        if not tokens or tokens[-1] not in cls._GENERIC_ANCHORS:
            return False
        capitalized = len(
            re.findall(r"\b[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ’'.-]*", value)
        )
        return len(tokens) <= 2 or capitalized < max(1, len(tokens) - 1)

    @classmethod
    def _anchor_specificity(cls, value: str, query: str = "") -> float:
        normalized = normalize_entity_name(value)
        if not normalized:
            return 0.0
        if cls._is_generic_anchor(value):
            return 0.15

        tokens = normalized.split()
        score = 0.52
        score += min(0.24, 0.08 * max(0, len(tokens) - 1))
        if re.search(r"[A-ZÀ-ÖØ-Þ]", value):
            score += 0.10
        if re.search(r"\d", value):
            score += 0.05
        if query and re.search(rf"[\"“”']{re.escape(value)}[\"“”']", query, re.I):
            score += 0.12
        if len(normalized) >= 12:
            score += 0.05
        return min(1.0, score)

    @classmethod
    def _deterministic_anchors(cls, query: str) -> list[str]:
        quoted = re.findall(r'["“”]([^"“”]{2,80})["“”]', query)
        capitalized = re.findall(
            r"\b[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ’'.-]*"
            r"(?:\s+(?:(?:of|the|&)\s+)?"
            r"[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ’'.-]*){1,5}",
            query,
        )
        blocked = {
            "what", "which", "who", "where", "when", "why", "how", "the",
            "were", "was", "are", "is", "do", "does", "did", "out", "in",
            "this",
        }
        result: list[str] = []
        for item in [*quoted, *capitalized]:
            item = item.strip(" ,.?\t\n")
            first = normalize_entity_name(item).split()[:1]
            if item and first and first[0] not in blocked:
                result.append(item)
        return result

    @classmethod
    def _prioritize_anchors(cls, query: str, values: list[str]) -> list[str]:
        candidates = [*values, *cls._deterministic_anchors(query)]
        dedup: dict[str, tuple[float, int, str]] = {}
        for index, value in enumerate(candidates):
            value = str(value).strip(" ,.?\t\n")
            normalized = normalize_entity_name(value)
            if not normalized:
                continue
            score = cls._anchor_specificity(value, query)
            current = dedup.get(normalized)
            if current is None or score > current[0]:
                dedup[normalized] = (score, index, value)

        rows = sorted(dedup.values(), key=lambda item: (-item[0], item[1], item[2].casefold()))
        has_specific = any(score >= 0.65 for score, _, _ in rows)
        if has_specific:
            rows = [row for row in rows if row[0] >= 0.35]
        return [value for _, _, value in rows]

    @classmethod
    def _prioritize_relations(
        cls,
        query: str,
        values: list[str],
        anchors: list[str],
    ) -> list[str]:
        lower = query.casefold()
        candidates = list(values)
        candidates.extend(term for term in cls._RELATION_TERMS if term in lower)
        candidates.extend(anchor for anchor in anchors if cls._is_generic_anchor(anchor))
        result: list[str] = []
        seen: set[str] = set()
        for value in candidates:
            value = re.sub(r"\s+", " ", str(value)).strip()
            key = value.casefold()
            if value and key not in seen:
                seen.add(key)
                result.append(value)
        return result

    @staticmethod
    def _answer_type(value: Any) -> str:
        allowed = {
            "PERSON", "LOCATION", "ORGANIZATION", "DATE", "NUMBER", "WORK",
            "EVENT", "GROUP", "BOOLEAN", "OTHER", "UNKNOWN",
        }
        result = str(value or "UNKNOWN").strip().upper()
        return result if result in allowed else "UNKNOWN"

    @classmethod
    def _question_mode(cls, value: Any, query: str) -> str:
        deterministic = cls._deterministic_question_mode(query)
        if deterministic is not None:
            return deterministic
        result = str(value or "").strip().upper()
        return result if result in {"FACTOID", "BOOLEAN", "COMPARISON"} else "FACTOID"

    @staticmethod
    def _deterministic_question_mode(query: str) -> str | None:
        lower = re.sub(r"\s+", " ", query.casefold()).strip()
        if re.match(
            r"^(are|is|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
            lower,
        ):
            return "BOOLEAN"
        patterns = (
            r"\bwhich\b.*\bor\b",
            r"\bwhich\b.*\b(first|earlier|later|older|younger)\b",
            r"\bwhich\b.*\b(more|less|higher|lower|greater|smaller)\b",
            r"\bwhich of\b",
            r"\bout of\b.*\bwhich\b",
            r"\bbetween\b.*\band\b.*\bwhich\b",
            r"\bwho came first\b",
            r"\bwhat came first\b",
        )
        if any(re.search(pattern, lower) for pattern in patterns):
            return "COMPARISON"
        if re.match(r"^(who|what|where|when|why|how|which|whose|whom)\b", lower):
            return "FACTOID"
        return None

    @classmethod
    def _fallback(cls, query: str) -> tuple[list[str], list[str], str, str]:
        entities = cls._deterministic_anchors(query)
        lower = query.casefold()
        relations = [term for term in cls._RELATION_TERMS if term in lower]
        mode = cls._question_mode(None, query)
        answer_type = "BOOLEAN" if mode == "BOOLEAN" else "UNKNOWN"
        if re.search(r"\bwhen\b|\bwhat year\b|\bwhat date\b", lower):
            answer_type = "DATE"
        elif re.search(r"\bwhere\b|\bwhich country\b|\bwhat country\b", lower):
            answer_type = "LOCATION"
        elif re.search(r"\bwho\b|\bwhose\b", lower):
            answer_type = "PERSON"
        elif re.search(r"\bhow many\b", lower):
            answer_type = "NUMBER"
        return entities, relations or [query], answer_type, mode

