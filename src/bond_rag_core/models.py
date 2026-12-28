from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx
import numpy as np
import torch

from lightrag.utils import EmbeddingFunc

if TYPE_CHECKING:
    from .config import ModelConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GenerationSettings:
    max_new_tokens: int = 768
    max_input_tokens: int = 24576
    temperature: float = 0.0


@runtime_checkable
class QwenLLM(Protocol):
    backend_name: str
    model_name: str
    host: str

    @property
    def role_call_counts(self) -> dict[str, int]: ...

    async def ensure_loaded(self) -> None: ...

    async def close(self) -> None: ...

    async def __call__(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str: ...

    async def json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        role: str = "json",
    ) -> dict[str, Any]: ...


class _RoleCounterMixin:
    def __init__(self) -> None:
        self._role_call_counts: dict[str, int] = {}

    @property
    def role_call_counts(self) -> dict[str, int]:
        return dict(self._role_call_counts)

    def _record_role(self, role: str, prompt: str) -> None:
        self._role_call_counts[role] = self._role_call_counts.get(role, 0) + 1
        if self._role_call_counts[role] == 1:
            logger.info(
                "Qwen role '%s' invoked for the first time (prompt_chars=%d)",
                role,
                len(prompt),
            )

    async def json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        role: str = "json",
    ) -> dict[str, Any]:
        raw = await self(
            prompt,
            system_prompt=system_prompt,
            response_format={"type": "json_object"},
            bond_role=role,
        )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            from json_repair import repair_json

            payload = repair_json(raw, return_objects=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Qwen did not return a JSON object: {raw[:500]}")
        return payload


class VLLMQwenLLM(_RoleCounterMixin):

    backend_name = "vllm"

    def __init__(
        self,
        api_base: str,
        model_name: str,
        *,
        api_key: str = "",
        request_timeout: float = 600.0,
        connect_timeout: float = 10.0,
        max_retries: int = 2,
        max_concurrency: int = 2,
        settings: GenerationSettings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__()
        base = api_base.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError(
                "qwen_api_base must be an HTTP URL, for example "
                "http://127.0.0.1:8000/v1"
            )
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")].rstrip("/")
        model = model_name.strip()
        if not model:
            raise ValueError("qwen_model_name cannot be empty")

        self.api_base = base
        self.host = base
        self.model_name = model
        self.api_key = api_key.strip()
        self.request_timeout = float(request_timeout)
        self.connect_timeout = float(connect_timeout)
        self.max_retries = max(0, int(max_retries))
        self.max_concurrency = max(1, int(max_concurrency))
        self.settings = settings or GenerationSettings()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._ready = False
        self._ready_lock = asyncio.Lock()
        self._request_semaphore = asyncio.Semaphore(self.max_concurrency)

    def __copy__(self) -> "VLLMQwenLLM":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "VLLMQwenLLM":
        memo[id(self)] = self
        return self

    @property
    def chat_completions_url(self) -> str:
        return f"{self.api_base}/chat/completions"

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            api_key = os.path.expandvars(self.api_key)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            self._client = httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(
                    timeout=self.request_timeout,
                    connect=self.connect_timeout,
                ),
                transport=self._transport,
                limits=httpx.Limits(
                    max_connections=max(4, self.max_concurrency * 2),
                    max_keepalive_connections=max(2, self.max_concurrency),
                ),
            )
        return self._client

    async def ensure_loaded(self) -> None:
        if self._ready:
            return
        async with self._ready_lock:
            if self._ready:
                return
            logger.info(
                "Connecting to vLLM Qwen: url=%s, model=%s",
                self.chat_completions_url,
                self.model_name,
            )
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Reply with exactly OK"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            }
            try:
                response = await self._ensure_client().post(
                    self.chat_completions_url,
                    json=payload,
                )
                response.raise_for_status()
                self._extract_content(response.json())
            except httpx.ConnectError as exc:
                raise RuntimeError(
                    "Cannot connect to vLLM. Start the Qwen server first and check: "
                    f"{self.chat_completions_url}"
                ) from exc
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    "vLLM rejected the configured model or request: "
                    f"HTTP {exc.response.status_code}: {exc.response.text[:800]}"
                ) from exc
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"vLLM preflight failed: {exc}") from exc
            self._ready = True
            logger.info(
                "vLLM Qwen is ready: url=%s, model=%s, max_concurrency=%d",
                self.chat_completions_url,
                self.model_name,
                self.max_concurrency,
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._ready = False

    async def __call__(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        role = str(kwargs.pop("bond_role", "direct"))
        kwargs.pop("hashing_kv", None)
        kwargs.pop("_priority", None)
        self._record_role(role, prompt)
        await self.ensure_loaded()

        messages: list[dict[str, str]] = []
        system_parts: list[str] = []
        if system_prompt:
            system_parts.append(system_prompt)
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            system_parts.append(
                "Return exactly one valid JSON object without Markdown fences or extra text."
            )
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})
        for item in history_messages or []:
            if isinstance(item, dict) and item.get("content"):
                messages.append(
                    {
                        "role": str(item.get("role", "user")),
                        "content": str(item["content"]),
                    }
                )
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(
                kwargs.pop(
                    "max_tokens",
                    kwargs.pop("max_new_tokens", self.settings.max_new_tokens),
                )
            ),
            "temperature": float(kwargs.pop("temperature", self.settings.temperature)),
            "top_p": float(kwargs.pop("top_p", 0.9)),
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        async with self._request_semaphore:
            return await self._post_with_retry(payload, role=role)

    async def _post_with_retry(self, payload: dict[str, Any], *, role: str) -> str:
        client = self._ensure_client()
        last_error: Exception | None = None
        json_fallback_used = False
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post(self.chat_completions_url, json=payload)
                if (
                    response.status_code in {400, 422}
                    and "response_format" in payload
                    and not json_fallback_used
                ):
                    json_fallback_used = True
                    payload = dict(payload)
                    payload.pop("response_format", None)
                    response = await client.post(self.chat_completions_url, json=payload)
                response.raise_for_status()
                return self._extract_content(response.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise RuntimeError(
                        "vLLM request failed: "
                        f"HTTP {exc.response.status_code}: {exc.response.text[:1000]}"
                    ) from exc
                last_error = exc
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"Invalid vLLM response: {exc}") from exc

            if attempt < self.max_retries:
                delay = min(8.0, 1.5 * (2**attempt))
                logger.warning(
                    "vLLM request failed for role=%s (%d/%d): %s; retrying in %.1fs",
                    role,
                    attempt + 1,
                    self.max_retries + 1,
                    last_error,
                    delay,
                )
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"vLLM request failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _extract_content(payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"missing choices: {str(payload)[:500]}")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("choices[0] is not an object")
        message = choice.get("message")
        content: Any = message.get("content") if isinstance(message, dict) else None
        if content is None:
            content = choice.get("text")
        if isinstance(content, list):
            content = "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"empty assistant content: {str(payload)[:500]}")
        return content.strip()


class LocalSentenceEmbedding:

    def __init__(
        self,
        model_path: str,
        *,
        batch_size: int = 16,
        max_length: int = 512,
        query_prefix: str = "",
        trust_remote_code: bool = True,
        device: str = "auto",
    ) -> None:
        self.model_path = model_path
        self.batch_size = max(1, int(batch_size))
        self.max_length = max_length
        self.query_prefix = query_prefix
        requested_device = device.strip() if device else "auto"
        if requested_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Embedding device {requested_device!r} was requested, but CUDA is unavailable"
                )
            if ":" in requested_device:
                try:
                    device_index = int(requested_device.rsplit(":", 1)[1])
                except ValueError as exc:
                    raise ValueError(f"Invalid embedding_device: {requested_device!r}") from exc
                if device_index < 0 or device_index >= torch.cuda.device_count():
                    raise RuntimeError(
                        "Configured embedding_device is not visible to this process: "
                        f"device={requested_device}, visible_cuda_devices={torch.cuda.device_count()}"
                    )
        constructor_device = None if requested_device == "auto" else requested_device
        logger.info(
            "Loading embedding model: path=%s, requested_device=%s, batch_size=%d",
            model_path,
            requested_device,
            self.batch_size,
        )
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_path,
            trust_remote_code=trust_remote_code,
            device=constructor_device,
        )
        self.model.max_seq_length = max_length
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.device = str(self.model.device)
        self._lock = asyncio.Lock()
        logger.info(
            "Loaded embedding model: path=%s, device=%s, dimension=%d",
            model_path,
            self.device,
            self.dimension,
        )

    def __copy__(self) -> "LocalSentenceEmbedding":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "LocalSentenceEmbedding":
        memo[id(self)] = self
        return self

    def _encode_sync(self, texts: list[str]) -> np.ndarray:
        batch_size = self.batch_size
        while True:
            try:
                vectors = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                if batch_size < self.batch_size:
                    self.batch_size = batch_size
                return np.asarray(vectors, dtype=np.float32)
            except torch.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                next_batch = max(1, batch_size // 2)
                logger.warning(
                    "Embedding CUDA OOM on %s; reducing batch_size from %d to %d and retrying",
                    self.device,
                    batch_size,
                    next_batch,
                )
                batch_size = next_batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    async def encode(self, texts: list[str], context: str = "document", **_: Any) -> np.ndarray:
        materialized = list(texts)
        if context == "query" and self.query_prefix:
            materialized = [self.query_prefix + text for text in materialized]
        if not materialized:
            return np.empty((0, self.dimension), dtype=np.float32)
        async with self._lock:
            return await asyncio.to_thread(self._encode_sync, materialized)

    def as_lightrag_func(self) -> EmbeddingFunc:
        return EmbeddingFunc(
            embedding_dim=self.dimension,
            max_token_size=self.max_length,
            model_name=self.model_path,
            supports_asymmetric=True,
            func=self.encode,
        )


def build_qwen_llm(
    config: "ModelConfig",
    *,
    settings: GenerationSettings | None = None,
) -> QwenLLM:
    return VLLMQwenLLM(
        config.qwen_api_base,
        config.qwen_model_name,
        api_key=config.qwen_api_key,
        request_timeout=config.qwen_request_timeout,
        connect_timeout=config.qwen_connect_timeout,
        max_retries=config.qwen_max_retries,
        max_concurrency=config.qwen_max_concurrency,
        settings=settings,
    )
