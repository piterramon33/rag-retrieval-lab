"""Evaluation datasets in the BEIR layout.

A dataset directory holds::

    corpus.jsonl    {"_id": ..., "title": ..., "text": ...}  one per line
    queries.jsonl   {"_id": ..., "text": ...}
    qrels/<split>.tsv   query-id <TAB> corpus-id <TAB> score   (with a header row)

``data/sample`` ships with the repo. ``download_beir`` fetches a public BEIR
dataset from the Hugging Face mirror (``BeIR/<name>`` and ``BeIR/<name>-qrels``)
and writes it in the same layout.
"""

from __future__ import annotations

import csv
import json
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from raglab.types import Document

HF_BASE = "https://huggingface.co/datasets/BeIR"


@dataclass
class Dataset:
    name: str
    documents: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]

    @property
    def judged_queries(self) -> dict[str, str]:
        """Queries with at least one relevant document. Others cannot be scored."""
        return {
            qid: text
            for qid, text in self.queries.items()
            if any(g > 0 for g in self.qrels.get(qid, {}).values())
        }


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_dataset(path: str | Path, split: str = "test", name: str | None = None) -> Dataset:
    root = Path(path)
    documents = [
        Document(doc_id=str(r["_id"]), text=r.get("text", ""), title=r.get("title", "") or "")
        for r in _read_jsonl(root / "corpus.jsonl")
    ]
    queries = {str(r["_id"]): r["text"] for r in _read_jsonl(root / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or row[0] in ("query-id", "query_id", "qid"):
                continue
            qrels[str(row[0])][str(row[1])] = int(float(row[2]))
    split_queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return Dataset(
        name=name or root.name, documents=documents, queries=split_queries, qrels=dict(qrels)
    )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "rag-retrieval-lab"})
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as fh:
        while chunk := response.read(1 << 16):
            fh.write(chunk)


def _parquet_to_jsonl(parquet: Path, out: Path, fields: tuple[str, ...]) -> int:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "Reading BEIR parquet files needs pyarrow: uv sync --extra bench"
        ) from exc
    table = pq.read_table(parquet)
    rows = table.to_pylist()
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({f: row.get(f, "") for f in fields}, ensure_ascii=False) + "\n")
    return len(rows)


def download_beir(name: str, target: str | Path = "data/beir", split: str = "test") -> Path:
    """Download BEIR dataset ``name`` (e.g. ``scifact``, ``nfcorpus``, ``fiqa``)."""
    root = Path(target) / name
    if (root / "corpus.jsonl").is_file() and (root / "qrels" / f"{split}.tsv").is_file():
        return root
    raw = root / "_raw"
    corpus_pq = raw / "corpus.parquet"
    queries_pq = raw / "queries.parquet"
    _download(f"{HF_BASE}/{name}/resolve/main/corpus/corpus-00000-of-00001.parquet", corpus_pq)
    _download(f"{HF_BASE}/{name}/resolve/main/queries/queries-00000-of-00001.parquet", queries_pq)
    _download(f"{HF_BASE}/{name}-qrels/resolve/main/{split}.tsv", root / "qrels" / f"{split}.tsv")
    _parquet_to_jsonl(corpus_pq, root / "corpus.jsonl", ("_id", "title", "text"))
    _parquet_to_jsonl(queries_pq, root / "queries.jsonl", ("_id", "text"))
    for f in raw.iterdir():
        f.unlink()
    raw.rmdir()
    return root
