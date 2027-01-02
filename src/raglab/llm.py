"""LLM provider layer: one small interface, an Anthropic implementation and a fake.

The rest of the package only needs two calls: free text (answer generation)
and JSON matching a schema (listwise reranking). Add a provider by implementing
``LLMProvider`` and registering it in ``PROVIDERS``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from raglab.settings import get_settings

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"


class LLMError(RuntimeError):
    pass


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> str: ...

    def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096
    ) -> dict[str, Any]: ...


class AnthropicProvider:
    """Claude through the official ``anthropic`` SDK.

    Credentials come from the environment (``ANTHROPIC_API_KEY`` or an
    ``ant auth login`` profile). Server-side refusal fallbacks are on by
    default; set ``ANTHROPIC_FALLBACKS=off`` to send plain requests.
    """

    name = "anthropic"

    def __init__(
        self, model: str = "", effort: str = "medium", fallbacks: bool = True, client: Any = None
    ) -> None:
        self.model = model or DEFAULT_ANTHROPIC_MODEL
        self.effort = effort
        self.fallbacks = fallbacks
        # Running token totals across calls, so experiments can report what they cost.
        self.usage: dict[str, int] = {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        if client is None:
            import anthropic  # imported lazily: the SDK is slow to import and unused offline

            # The SDK gives up connecting after 5 s and retries twice, so one slow
            # moment on a busy network can end a long benchmark run. Wait up to 30 s to
            # connect and retry up to five times instead.
            client = anthropic.Anthropic(
                timeout=anthropic.Timeout(600.0, connect=30.0), max_retries=5
            )
        self.client = client

    def _create(self, system: str, prompt: str, max_tokens: int, output_config: dict[str, Any]):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }
        if self.fallbacks:
            response = self.client.beta.messages.create(
                **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        else:
            response = self.client.messages.create(**kwargs)
        self._count(getattr(response, "usage", None))
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError(f"the model declined the request (category: {category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("the response hit max_tokens before finishing")
        if response.stop_reason == "schema_enforcement_failed":
            # Newer models can end with this instead of JSON that fits the schema.
            raise LLMError("the response did not match the JSON schema")
        return response

    def _count(self, usage: Any) -> None:
        self.usage["requests"] += 1
        if usage is None:
            return
        for field in self.usage:
            if field != "requests":
                self.usage[field] += int(getattr(usage, field, 0) or 0)

    @staticmethod
    def _text(response: Any) -> str:
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> str:
        response = self._create(system, prompt, max_tokens, {"effort": self.effort})
        return self._text(response)

    def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096
    ) -> dict[str, Any]:
        output_config = {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}}
        response = self._create(system, prompt, max_tokens, output_config)
        return json.loads(self._text(response))


class CachedProvider:
    """Wraps a provider and keeps every successful answer on disk, one file per request.

    A long paid evaluation that stops part-way (a spending limit, a network
    error, a closed laptop) can then be rerun and pays only for the requests it
    has not made yet; a finished one can be rerun for free. The key covers what
    changes the answer: provider, model, effort, fallbacks, system prompt,
    prompt and JSON schema. A call that raises is never stored.
    """

    def __init__(self, provider: LLMProvider, cache_dir: str | Path) -> None:
        self.provider = provider
        self.name = provider.name
        self.cache_dir = Path(cache_dir)
        self.hits = 0

    @property
    def model(self) -> str:
        return getattr(self.provider, "model", "")

    @property
    def effort(self) -> str:
        return getattr(self.provider, "effort", "")

    @property
    def usage(self) -> dict[str, int]:
        """The wrapped provider's API usage, plus how many answers came from the cache."""
        return {**getattr(self.provider, "usage", {}), "cached_responses": self.hits}

    def _key(self, kind: str, system: str, prompt: str, schema: dict[str, Any] | None) -> str:
        identity = {
            "kind": kind,
            "provider": self.provider.name,
            "model": getattr(self.provider, "model", ""),
            "effort": getattr(self.provider, "effort", ""),
            "fallbacks": getattr(self.provider, "fallbacks", None),
            "system": system,
            "prompt": prompt,
            "schema": schema,
        }
        blob = json.dumps(identity, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cached(self, key: str, call: Callable[[], Any]) -> Any:
        path = self._path(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(entry, dict) and "response" in entry:
                self.hits += 1
                return entry["response"]
        except (OSError, ValueError):
            pass  # missing or unreadable entry: ask the model again
        response = call()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        record = {"model": getattr(self.provider, "model", ""), "response": response}
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written entry
        return response

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> str:
        key = self._key("text", system, prompt, None)
        return self._cached(key, lambda: self.provider.complete(system, prompt, max_tokens))

    def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096
    ) -> dict[str, Any]:
        key = self._key("json", system, prompt, schema)
        return self._cached(
            key, lambda: self.provider.complete_json(system, prompt, schema, max_tokens)
        )


_PASSAGE_LINE = re.compile(r"^\[(\d+)\]\s+(.*)$", re.MULTILINE)
_QUESTION_LINE = re.compile(r"^(?:Question|Query):\s*(.*)$", re.MULTILINE)
_WORD = re.compile(r"[a-z0-9]+")


class FakeProvider:
    """Deterministic, offline stand-in for tests and demos. It calls no model.

    It understands this package's own prompt layout (``Question:`` plus
    ``[n] passage`` lines): ``complete`` returns the first sentence of passage
    [1] with a citation, and ``complete_json`` ranks passages by word overlap
    with the question. Pass ``responder`` to script any other behaviour.
    """

    name = "fake"

    def __init__(self, responder: Callable[[str, str], str] | None = None) -> None:
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _parse(prompt: str) -> tuple[str, dict[int, str]]:
        q = _QUESTION_LINE.search(prompt)
        passages = {int(n): text for n, text in _PASSAGE_LINE.findall(prompt)}
        return (q.group(1) if q else ""), passages

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> str:
        self.calls.append((system, prompt))
        if self.responder:
            return self.responder(system, prompt)
        _, passages = self._parse(prompt)
        if not passages:
            return "I don't know. The documents don't cover this."
        first = passages[min(passages)]
        sentence = re.split(r"(?<=[.!?])\s", first, maxsplit=1)[0]
        return f"{sentence} [{min(passages)}]"

    def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096
    ) -> dict[str, Any]:
        self.calls.append((system, prompt))
        if self.responder:
            return json.loads(self.responder(system, prompt))
        question, passages = self._parse(prompt)
        q_words = set(_WORD.findall(question.lower()))

        def overlap(n: int) -> int:
            return len(q_words & set(_WORD.findall(passages[n].lower())))

        return {"ranking": sorted(passages, key=lambda n: (-overlap(n), n))}


PROVIDERS: dict[str, Callable[[], LLMProvider]] = {
    "fake": FakeProvider,
}


def get_provider(name: str | None = None) -> LLMProvider:
    settings = get_settings()
    name = (name or settings.llm_provider).lower()
    if name == "anthropic":
        provider = AnthropicProvider(
            model=settings.llm_model,
            effort=settings.llm_effort,
            fallbacks=settings.anthropic_fallbacks,
        )
        if settings.llm_cache:
            return CachedProvider(provider, settings.llm_cache_dir)
        return provider
    if name in PROVIDERS:
        return PROVIDERS[name]()
    raise ValueError(f"unknown LLM provider {name!r}; choose anthropic or {', '.join(PROVIDERS)}")
