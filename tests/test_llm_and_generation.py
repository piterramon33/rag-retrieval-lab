import json
from types import SimpleNamespace

import pytest

from raglab.embeddings import HashingEmbedder
from raglab.generation import RAGPipeline, build_prompt, generate_answer
from raglab.llm import AnthropicProvider, CachedProvider, FakeProvider, LLMError, get_provider
from raglab.rerankers import LLMReranker, get_reranker
from raglab.retriever import RetrievalConfig, Retriever
from raglab.types import Chunk, Hit


def hit(doc_id: str, text: str) -> Hit:
    return Hit(doc_id=doc_id, chunk=Chunk(f"{doc_id}#0", doc_id, text), score=1.0)


def test_fake_answer_cites_first_passage():
    hits = [hit("a", "E21 means the motor is too hot. Let it cool."), hit("b", "Unrelated.")]
    answer = generate_answer("What is E21?", hits, FakeProvider())
    assert answer.text == "E21 means the motor is too hot. [1]"
    assert answer.cited == [1]
    assert answer.cited_sources[0].doc_id == "a"


def test_citations_outside_range_are_ignored():
    provider = FakeProvider(responder=lambda s, p: "Yes [2] and [7] and [2] again [1].")
    answer = generate_answer("q", [hit("a", "x"), hit("b", "y")], provider)
    assert answer.cited == [2, 1]


def test_prompt_numbers_passages_and_flattens_whitespace():
    prompt = build_prompt("Why?", [hit("a", "line one\n\nline two")])
    assert "Question: Why?" in prompt
    assert "[1] line one line two" in prompt


def test_llm_reranker_uses_model_order_and_keeps_missing_passages():
    provider = FakeProvider(responder=lambda s, p: json.dumps({"ranking": [3, 1, 3, 99]}))
    scores = LLMReranker(provider).score("q", ["p1", "p2", "p3", "p4"])
    order = sorted(range(4), key=lambda i: -scores[i])
    assert order == [2, 0, 1, 3]  # model order first, then the rest in input order


def test_fake_llm_reranker_ranks_by_overlap():
    reranker = LLMReranker(FakeProvider())
    scores = reranker.score("motor overheating", ["battery care", "the motor is overheating"])
    assert scores[1] > scores[0]


def test_get_provider_and_reranker_names():
    assert get_provider("fake").name == "fake"
    assert get_reranker("llm").name == "llm:fake"
    assert get_reranker("none") is None
    with pytest.raises(ValueError):
        get_provider("nope")
    with pytest.raises(ValueError):
        get_reranker("nope")


def test_pipeline_end_to_end_with_fakes(sample):
    retriever = Retriever(
        sample.documents,
        RetrievalConfig(mode="hybrid", embedding_model="hashing", reranker="lexical"),
        embedder=HashingEmbedder(),
        cache_embeddings=False,
    )
    pipeline = RAGPipeline(sample.documents, provider=FakeProvider(), retriever=retriever)
    answer, result = pipeline.ask("What does error E33 mean?", k=3)
    assert result.hits[0].doc_id == "d05"
    assert answer.cited == [1]


# --- Anthropic provider request shape (stub client, no network) -------------


class StubMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def stub_client(text="ok", stop_reason="end_turn"):
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
    )
    plain, beta = StubMessages(response), StubMessages(response)
    return SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta)), plain, beta


def test_anthropic_request_uses_fallbacks_effort_and_default_model():
    client, plain, beta = stub_client("Answer [1]")
    provider = AnthropicProvider(client=client)
    assert provider.complete("sys", "prompt") == "Answer [1]"
    sent = beta.kwargs
    assert plain.kwargs is None
    assert sent["model"] == "claude-opus-5-5"
    assert sent["fallbacks"] == "default"
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["output_config"] == {"effort": "medium"}
    assert "temperature" not in sent and "thinking" not in sent


def test_anthropic_json_uses_structured_output_without_fallbacks():
    client, plain, beta = stub_client('{"ranking": [2, 1]}')
    provider = AnthropicProvider(client=client, fallbacks=False, model="claude-sonnet-5-5")
    out = provider.complete_json("sys", "prompt", {"type": "object"})
    assert out == {"ranking": [2, 1]}
    assert beta.kwargs is None
    assert plain.kwargs["model"] == "claude-sonnet-5-5"
    assert plain.kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_anthropic_bad_stop_reasons_raise(stop_reason):
    client, _, _ = stub_client(stop_reason=stop_reason)
    with pytest.raises(LLMError):
        AnthropicProvider(client=client).complete("s", "p")


def test_cross_encoder_batches_by_length_but_returns_input_order():
    from raglab.rerankers import CrossEncoderReranker

    class StubModel:
        def __init__(self):
            self.seen = []

        def rerank(self, query, docs, batch_size=64):
            self.seen = list(docs)
            return [float(len(d)) for d in docs]  # score = clipped length

    reranker = CrossEncoderReranker("stub", max_words=3)
    reranker._model = StubModel()
    passages = ["a b c d e f", "x", "p q"]
    scores = reranker.score("q", passages)
    assert reranker._model.seen == ["x", "p q", "a b c"]  # sorted by length, clipped to 3 words
    assert scores == [5.0, 1.0, 3.0]  # mapped back to input order


def test_anthropic_provider_totals_token_usage():
    client, _, beta = stub_client('{"ranking": [1]}')
    beta.response.usage = SimpleNamespace(
        input_tokens=1200, output_tokens=80, cache_read_input_tokens=None
    )
    provider = AnthropicProvider(client=client)
    provider.complete_json("s", "p", {"type": "object"})
    provider.complete_json("s", "p", {"type": "object"})
    assert provider.usage["requests"] == 2
    assert provider.usage["input_tokens"] == 2400
    assert provider.usage["output_tokens"] == 160
    assert provider.usage["cache_read_input_tokens"] == 0


def test_llm_reranker_keeps_first_stage_order_when_a_call_fails():
    class Refusing:
        name = "refusing"

        def complete_json(self, system, prompt, schema, max_tokens=4096):
            raise LLMError("the model declined the request (category: None)")

    reranker = LLMReranker(Refusing())
    assert reranker.score("q", ["a", "b", "c"]) == [3.0, 2.0, 1.0]
    assert reranker.stats() == {"calls": 1, "failures": 1}


def test_llm_reranker_stats_include_provider_usage():
    client, _, _ = stub_client('{"ranking": [2, 1]}')
    reranker = LLMReranker(AnthropicProvider(client=client))
    assert reranker.score("q", ["a", "b"]) == [1.0, 2.0]
    stats = reranker.stats()
    assert stats["calls"] == 1 and stats["failures"] == 0 and stats["requests"] == 1


# --- Response cache -----------------------------------------------------------


class CountingProvider:
    """Answers with a fixed ranking and counts the calls that reach it."""

    name = "counting"

    def __init__(self, model="m1", effort="medium", fail_first=0):
        self.model, self.effort = model, effort
        self.calls = 0
        self.fail_first = fail_first

    def complete(self, system, prompt, max_tokens=4096):
        self.calls += 1
        return f"answer to {prompt}"

    def complete_json(self, system, prompt, schema, max_tokens=4096):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise LLMError("transient")
        return {"ranking": [2, 1]}


def test_cache_answers_a_rerun_without_calling_the_model(tmp_path):
    inner = CountingProvider()
    first = LLMReranker(CachedProvider(inner, tmp_path))
    assert first.score("q", ["a", "b"]) == [1.0, 2.0]
    # A new process after a crash: same requests, same directory.
    rerun = LLMReranker(CachedProvider(inner, tmp_path))
    assert rerun.score("q", ["a", "b"]) == [1.0, 2.0]
    assert rerun.score("other q", ["a", "b"]) == [1.0, 2.0]
    assert inner.calls == 2  # only the new query reached the model
    stats = rerun.stats()
    assert stats["calls"] == 2 and stats["cached_responses"] == 1


def test_cache_key_covers_model_effort_and_kind(tmp_path):
    a, b, c = CountingProvider("m1"), CountingProvider("m2"), CountingProvider("m1", "high")
    for provider in (a, b, c):
        CachedProvider(provider, tmp_path).complete_json("s", "p", {"type": "object"})
    assert (a.calls, b.calls, c.calls) == (1, 1, 1)
    cached = CachedProvider(a, tmp_path)
    assert cached.complete("s", "p") == "answer to p"  # text and JSON are stored apart
    assert a.calls == 2


def test_cache_never_stores_a_failed_call(tmp_path):
    inner = CountingProvider(fail_first=1)
    cached = CachedProvider(inner, tmp_path)
    with pytest.raises(LLMError):
        cached.complete_json("s", "p", {})
    assert cached.complete_json("s", "p", {}) == {"ranking": [2, 1]}
    assert inner.calls == 2 and cached.hits == 0
    assert not list(tmp_path.rglob("*.tmp"))


def test_cache_ignores_an_unreadable_entry(tmp_path):
    inner = CountingProvider()
    cached = CachedProvider(inner, tmp_path)
    cached.complete_json("s", "p", {})
    (entry,) = tmp_path.rglob("*.json")
    entry.write_text("{not json", encoding="utf-8")
    assert cached.complete_json("s", "p", {}) == {"ranking": [2, 1]}
    assert inner.calls == 2


def test_get_provider_caches_anthropic_unless_turned_off(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("RAGLAB_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LLM_CACHE", raising=False)
    provider = get_provider("anthropic")
    assert isinstance(provider, CachedProvider)
    assert provider.cache_dir == tmp_path / "llm"
    monkeypatch.setenv("LLM_CACHE", "off")
    assert isinstance(get_provider("anthropic"), AnthropicProvider)


def test_llm_reranker_stats_name_the_model(tmp_path):
    client, _, _ = stub_client()
    provider = CachedProvider(
        AnthropicProvider(model="claude-haiku-5-5", effort="low", client=client), tmp_path
    )
    stats = LLMReranker(provider).stats()
    assert stats["model"] == "claude-haiku-5-5"
    assert stats["effort"] == "low"
