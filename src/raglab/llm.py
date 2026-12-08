"""LLM provider layer: one small interface, an Anthropic implementation and a fake.

The rest of the package only needs two calls: free text (answer generation)
and JSON matching a schema (listwise reranking). Add a provider by implementing
``LLMProvider`` and registering it in ``PROVIDERS``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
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

            client = anthropic.Anthropic()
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
        return AnthropicProvider(
            model=settings.llm_model,
            effort=settings.llm_effort,
            fallbacks=settings.anthropic_fallbacks,
        )
    if name in PROVIDERS:
        return PROVIDERS[name]()
    raise ValueError(f"unknown LLM provider {name!r}; choose anthropic or {', '.join(PROVIDERS)}")
