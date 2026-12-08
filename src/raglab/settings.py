"""Runtime settings read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines, existing env vars win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_effort: str
    anthropic_fallbacks: bool
    llm_cache: bool
    embedding_model: str
    reranker_model: str
    cache_dir: Path

    @property
    def model_cache_dir(self) -> Path:
        return self.cache_dir / "models"

    @property
    def embedding_cache_dir(self) -> Path:
        return self.cache_dir / "embeddings"

    @property
    def llm_cache_dir(self) -> Path:
        return self.cache_dir / "llm"


def get_settings() -> Settings:
    _load_dotenv()
    cache = os.environ.get("RAGLAB_CACHE_DIR") or str(Path.home() / ".cache" / "raglab")
    return Settings(
        llm_provider=os.environ.get("LLM_PROVIDER", "anthropic").strip().lower(),
        llm_model=os.environ.get("LLM_MODEL", "").strip(),
        llm_effort=os.environ.get("LLM_EFFORT", "medium").strip().lower(),
        anthropic_fallbacks=os.environ.get("ANTHROPIC_FALLBACKS", "default").strip().lower()
        != "off",
        llm_cache=os.environ.get("LLM_CACHE", "on").strip().lower() != "off",
        embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        reranker_model=os.environ.get("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2").strip(),
        cache_dir=Path(cache).expanduser(),
    )
