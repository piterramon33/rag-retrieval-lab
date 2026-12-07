"""Command line: ``raglab search | ask | eval | download``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from raglab.datasets import download_beir, load_dataset
from raglab.experiment import ExperimentConfig, render_markdown, run_experiment, write_results
from raglab.generation import RAGPipeline
from raglab.llm import LLMError, get_provider
from raglab.retriever import RetrievalConfig, Retriever
from raglab.settings import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()

DocsOpt = Annotated[Path, typer.Option("--data", "-d", help="dataset dir with corpus.jsonl")]
ModeOpt = Annotated[str, typer.Option("--mode", "-m", help="dense | bm25 | hybrid")]
RerankOpt = Annotated[
    str, typer.Option("--reranker", "-r", help="none | lexical | cross-encoder[:model] | llm")
]
EmbedOpt = Annotated[
    str | None, typer.Option("--embedding-model", "-e", help="fastembed model id or 'hashing'")
]


def _config(
    mode: str, reranker: str, embedding_model: str | None, chunk_size: int
) -> RetrievalConfig:
    return RetrievalConfig(
        mode=mode,  # type: ignore[arg-type]
        reranker=reranker,
        embedding_model=embedding_model or get_settings().embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=min(20, chunk_size // 4),
    )


@app.command()
def search(
    query: str,
    data: DocsOpt = Path("data/sample"),
    mode: ModeOpt = "hybrid",
    reranker: RerankOpt = "cross-encoder",
    embedding_model: EmbedOpt = None,
    chunk_size: Annotated[int, typer.Option(help="words per chunk, 0 = whole docs")] = 0,
    k: Annotated[int, typer.Option("--k", "-k", help="results to show")] = 5,
) -> None:
    """Show the ranked documents and every stage's score for one query."""
    dataset = load_dataset(data)
    retriever = Retriever(dataset.documents, _config(mode, reranker, embedding_model, chunk_size))
    retriever.warm_up()  # model loading stays out of the latency shown
    result = retriever.search(query, k=k)
    table = Table(title=f"{retriever.config.describe()}  ({result.timings_ms['total']:.0f} ms)")
    table.add_column("#", justify="right")
    table.add_column("doc")
    table.add_column("scores")
    table.add_column("passage", overflow="fold")
    for i, hit in enumerate(result.hits, start=1):
        scores = " ".join(f"{k}={v:.3f}" for k, v in hit.stage_scores.items())
        table.add_row(str(i), hit.doc_id, scores, hit.chunk.text[:220])
    console.print(table)


@app.command()
def ask(
    question: str,
    data: DocsOpt = Path("data/sample"),
    mode: ModeOpt = "hybrid",
    reranker: RerankOpt = "cross-encoder",
    embedding_model: EmbedOpt = None,
    provider: Annotated[str | None, typer.Option(help="anthropic | fake")] = None,
    k: Annotated[int, typer.Option("--k", "-k", help="results to show")] = 5,
) -> None:
    """Answer a question from the documents, with numbered citations."""
    dataset = load_dataset(data)
    pipeline = RAGPipeline(
        dataset.documents,
        _config(mode, reranker, embedding_model, 0),
        provider=get_provider(provider),
    )
    try:
        answer, _ = pipeline.ask(question, k=k)
    except LLMError as exc:
        console.print(f"[red]LLM error:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print(Markdown(answer.text))
    console.print()
    for n, hit in enumerate(answer.sources, start=1):
        mark = "[bold green]cited[/bold green]" if n in answer.cited else "[dim]not cited[/dim]"
        console.print(f"[{n}] {hit.doc_id} {mark}: {hit.chunk.text[:160]}")


@app.command("eval")
def eval_cmd(
    config: Annotated[Path, typer.Argument(help="experiment YAML")],
    out: Annotated[Path, typer.Option(help="results directory")] = Path("results"),
    max_queries: Annotated[int | None, typer.Option(help="score only the first N queries")] = None,
) -> None:
    """Run every setup in an experiment file and write results/<name>.{json,md}."""
    cfg = ExperimentConfig.from_yaml(config)
    if max_queries:
        cfg.max_queries = max_queries
    with Progress(
        TextColumn("{task.description:<24}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as bar:
        tasks: dict[str, int] = {}

        def progress(run: str, done: int, total: int) -> None:
            if run not in tasks:
                tasks[run] = bar.add_task(run, total=total)
            bar.update(tasks[run], completed=done)

        result = run_experiment(cfg, progress=progress)
    json_path, md_path = write_results(result, out)
    console.print(Markdown(render_markdown(result)))
    console.print(f"\nWrote {json_path} and {md_path}")


@app.command()
def download(
    name: Annotated[str, typer.Argument(help="BEIR dataset, e.g. scifact, nfcorpus, fiqa")],
    target: Path = Path("data/beir"),
    split: str = "test",
) -> None:
    """Download a BEIR dataset from the Hugging Face mirror (needs the `bench` extra)."""
    path = download_beir(name, target, split)
    ds = load_dataset(path, split)
    console.print(
        json.dumps(
            {"path": str(path), "documents": len(ds.documents), "queries": len(ds.judged_queries)}
        )
    )


if __name__ == "__main__":
    app()
