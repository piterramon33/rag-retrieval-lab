"""Run a grid of retrieval setups over one dataset and compare them.

An experiment is a YAML file::

    name: scifact
    dataset: {beir: scifact, split: test}      # or {path: data/sample}
    k_values: [1, 3, 5, 10, 100]
    primary_metric: ndcg@10
    baseline: dense
    defaults: {embedding_model: BAAI/bge-small-en-v1.5, candidates: 100}
    runs:
      - {name: bm25, mode: bm25}
      - {name: dense, mode: dense}
      - {name: hybrid, mode: hybrid}
      - {name: hybrid+ce, mode: hybrid, reranker: cross-encoder, rerank_depth: 50}

Every run is scored on the same queries. Each run is compared with the
baseline on every reported metric using a paired randomization test and a
bootstrap confidence interval, and per-stage latency is recorded per query.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field, model_validator

from raglab.datasets import Dataset, download_beir, load_dataset
from raglab.embeddings import Embedder, get_embedder
from raglab.metrics import score_query
from raglab.rerankers import Reranker, get_reranker
from raglab.retriever import RetrievalConfig, Retriever
from raglab.stats import compare


class DatasetSpec(BaseModel):
    path: str | None = None
    beir: str | None = None
    split: str = "test"

    @model_validator(mode="after")
    def _one_source(self) -> DatasetSpec:
        if bool(self.path) == bool(self.beir):
            raise ValueError("set exactly one of dataset.path or dataset.beir")
        return self

    def load(self) -> Dataset:
        if self.beir:
            return load_dataset(download_beir(self.beir, split=self.split), self.split, self.beir)
        assert self.path is not None
        return load_dataset(self.path, self.split)


class RunSpec(RetrievalConfig):
    name: str


class ExperimentConfig(BaseModel):
    name: str
    dataset: DatasetSpec
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    primary_metric: str = "ndcg@10"
    report_metrics: list[str] = Field(
        default_factory=lambda: ["ndcg@10", "recall@10", "mrr@10", "map@10"]
    )
    baseline: str | None = None
    max_queries: int | None = None
    seed: int = 0
    runs: list[RunSpec]

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        names = [r.name for r in self.runs]
        if len(set(names)) != len(names):
            raise ValueError("run names must be unique")
        if self.baseline and self.baseline not in names:
            raise ValueError(f"baseline {self.baseline!r} is not a run name")
        for metric in [self.primary_metric, *self.report_metrics]:
            _, _, k = metric.partition("@")
            if not k or int(k) not in self.k_values:
                raise ValueError(f"metric {metric!r} needs its cutoff in k_values")
        return self

    @property
    def baseline_name(self) -> str:
        return self.baseline or self.runs[0].name

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        defaults = raw.pop("defaults", {}) or {}
        raw["runs"] = [{**defaults, **run} for run in raw.get("runs", [])]
        return cls.model_validate(raw)


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def _query_order(dataset: Dataset, max_queries: int | None) -> list[tuple[str, str]]:
    queries = sorted(dataset.judged_queries.items())
    return queries[:max_queries] if max_queries else queries


def run_experiment(
    config: ExperimentConfig,
    dataset: Dataset | None = None,
    *,
    embedders: dict[str, Embedder] | None = None,
    rerankers: dict[str, Reranker | None] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Score every run; return a JSON-serialisable result dict."""
    dataset = dataset or config.dataset.load()
    queries = _query_order(dataset, config.max_queries)
    if not queries:
        raise ValueError("no judged queries to evaluate")
    embedders = dict(embedders or {})
    rerankers = dict(rerankers or {})

    runs_out: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, list[float]]] = {}
    for spec in config.runs:
        retrieval = RetrievalConfig(**spec.model_dump(exclude={"name"}))
        embedder = None
        if retrieval.mode != "bm25":
            if retrieval.embedding_model not in embedders:
                embedders[retrieval.embedding_model] = get_embedder(retrieval.embedding_model)
            embedder = embedders[retrieval.embedding_model]
        if retrieval.reranker not in rerankers:
            rerankers[retrieval.reranker] = get_reranker(retrieval.reranker)
        reranker = rerankers[retrieval.reranker]

        start = time.perf_counter()
        retriever = Retriever(dataset.documents, retrieval, embedder=embedder, reranker=reranker)
        build_s = time.perf_counter() - start
        retriever.search(queries[0][1])  # warm-up: model load stays out of latency numbers
        if progress:
            progress(spec.name, 0, len(queries))  # models loaded, scoring starts

        scores: dict[str, list[float]] = {}
        timings: dict[str, list[float]] = {}
        max_k = max(config.k_values)
        for i, (qid, text) in enumerate(queries):
            result = retriever.search(text, k=max(max_k, retrieval.candidates))
            for metric, value in score_query(
                result.doc_ids, dataset.qrels[qid], config.k_values
            ).items():
                scores.setdefault(metric, []).append(value)
            for stage, ms in result.timings_ms.items():
                timings.setdefault(stage, []).append(ms)
            if progress:
                progress(spec.name, i + 1, len(queries))
        per_query[spec.name] = scores
        runs_out.append(
            {
                "name": spec.name,
                "description": retrieval.describe(),
                "config": retrieval.model_dump(),
                "metrics": {m: float(np.mean(v)) for m, v in scores.items()},
                "latency_ms": {
                    stage: {"p50": _percentile(v, 50), "p95": _percentile(v, 95)}
                    for stage, v in timings.items()
                },
                "build_seconds": build_s,
                "n_chunks": len(retriever.chunks),
            }
        )
        if hasattr(reranker, "stats"):
            # LLM rerankers: calls, failed calls (first-stage order kept) and token usage.
            runs_out[-1]["reranker_stats"] = reranker.stats()

    base = per_query[config.baseline_name]
    for run in runs_out:
        run["vs_baseline"] = {}
        if run["name"] == config.baseline_name:
            continue
        for metric in dict.fromkeys([config.primary_metric, *config.report_metrics]):
            c = compare(
                np.array(base[metric]), np.array(per_query[run["name"]][metric]), config.seed
            )
            run["vs_baseline"][metric] = {
                "mean_diff": c.mean_diff,
                "ci95": [c.ci_low, c.ci_high],
                "p_value": c.p_value,
                "wins": c.wins,
                "losses": c.losses,
                "ties": c.ties,
            }

    return {
        "experiment": config.name,
        "dataset": {
            "name": dataset.name,
            "split": config.dataset.split,
            "documents": len(dataset.documents),
            "queries_scored": len(queries),
        },
        "primary_metric": config.primary_metric,
        "report_metrics": config.report_metrics,
        "baseline": config.baseline_name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "machine": platform.machine()},
        "runs": runs_out,
        "per_query": {
            name: {
                "query_ids": [q for q, _ in queries],
                config.primary_metric: s[config.primary_metric],
            }
            for name, s in per_query.items()
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    primary = result["primary_metric"]
    metrics: list[str] = list(dict.fromkeys([primary, *result["report_metrics"]]))
    ds = result["dataset"]
    lines = [
        f"# {result['experiment']}",
        "",
        f"Dataset **{ds['name']}** ({ds['split']} split): {ds['documents']:,} documents, "
        f"{ds['queries_scored']:,} judged queries. Baseline: **{result['baseline']}**.",
        "",
        "| Run | Setup | " + " | ".join(metrics) + f" | Δ {primary} vs baseline [95% CI] | p | "
        "W/L | p50 ms | p95 ms |",
        "|---|---|" + "---:|" * len(metrics) + "---|---:|---|---:|---:|",
    ]
    best = max(r["metrics"][primary] for r in result["runs"])
    for run in result["runs"]:
        cells = []
        for m in metrics:
            value = f"{run['metrics'][m]:.4f}"
            cells.append(f"**{value}**" if m == primary and run["metrics"][m] == best else value)
        cmp = run["vs_baseline"].get(primary)
        if cmp:
            delta = f"{cmp['mean_diff']:+.4f} [{cmp['ci95'][0]:+.4f}, {cmp['ci95'][1]:+.4f}]"
            p = f"{cmp['p_value']:.4f}" + (" *" if cmp["p_value"] < 0.05 else "")
            wl = f"{cmp['wins']}/{cmp['losses']}"
        else:
            delta, p, wl = "baseline", "", ""
        lat = run["latency_ms"]["total"]
        lines.append(
            f"| {run['name']} | {run['description']} | "
            + " | ".join(cells)
            + f" | {delta} | {p} | {wl} | {lat['p50']:.1f} | {lat['p95']:.1f} |"
        )
    lines += [
        "",
        "`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query "
        f"{primary}. W/L counts queries where the run beat / lost to the baseline. Latency is "
        "per query, end to end, after a warm-up query, on CPU.",
        "",
        "## Latency by stage (p50 ms)",
        "",
    ]
    stages = list(dict.fromkeys(s for r in result["runs"] for s in r["latency_ms"] if s != "total"))
    lines.append("| Run | " + " | ".join(stages) + " |")
    lines.append("|---|" + "---:|" * len(stages))
    for run in result["runs"]:
        vals = [
            f"{run['latency_ms'][s]['p50']:.2f}" if s in run["latency_ms"] else "-" for s in stages
        ]
        lines.append(f"| {run['name']} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def write_results(result: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = result["experiment"]
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return json_path, md_path
