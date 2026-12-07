from pathlib import Path

import pytest

from raglab.datasets import Dataset, load_dataset
from raglab.types import Document

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    """No network, no real models, no writes outside tmp: every test uses fakes."""
    monkeypatch.setenv("RAGLAB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("EMBEDDING_MODEL", "hashing")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def sample() -> Dataset:
    return load_dataset(SAMPLE)


@pytest.fixture
def tiny_docs() -> list[Document]:
    return [
        Document("a", "The battery charges in four hours with the supplied charger."),
        Document("b", "Error E21 means the motor is overheating on a long climb."),
        Document("c", "Wash the bike with a soft brush; never use a pressure washer."),
        Document("d", "Tyre pressure for the cargo bike is 1.8 to 2.4 bar."),
    ]
