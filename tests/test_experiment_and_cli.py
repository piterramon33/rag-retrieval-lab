import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from raglab.cli import ProgressLog, app
from raglab.experiment import ExperimentConfig, render_markdown, run_experiment, write_results

SAMPLE = str(Path(__file__).resolve().parents[1] / "data" / "sample")

YAML = f"""
name: fake-grid
dataset: {{path: "{SAMPLE.replace(chr(92), "/")}"}}
k_values: [1, 5, 10]
primary_metric: ndcg@10
report_metrics: [ndcg@10, recall@10, mrr@10]
baseline: dense
defaults: {{embedding_model: hashing, candidates: 20}}
runs:
  - {{name: bm25, mode: bm25}}
  - {{name: dense, mode: dense}}
  - {{name: hybrid, mode: hybrid}}
  - {{name: hybrid+lexical, mode: hybrid, reranker: lexical, rerank_depth: 10}}
"""


@pytest.fixture
def config_file(tmp_path) -> Path:
    path = tmp_path / "exp.yaml"
    path.write_text(YAML, encoding="utf-8")
    return path


def test_experiment_runs_and_compares(config_file, tmp_path):
    cfg = ExperimentConfig.from_yaml(config_file)
    assert cfg.runs[0].candidates == 20  # defaults merged
    result = run_experiment(cfg)
    assert result["dataset"]["queries_scored"] == 24
    names = [r["name"] for r in result["runs"]]
    assert names == ["bm25", "dense", "hybrid", "hybrid+lexical"]
    for run in result["runs"]:
        assert 0.0 <= run["metrics"]["ndcg@10"] <= 1.0
        assert run["latency_ms"]["total"]["p95"] >= run["latency_ms"]["total"]["p50"]
    dense = next(r for r in result["runs"] if r["name"] == "dense")
    hybrid = next(r for r in result["runs"] if r["name"] == "hybrid")
    assert dense["vs_baseline"] == {}
    cmp = hybrid["vs_baseline"]["ndcg@10"]
    assert cmp["wins"] + cmp["losses"] + cmp["ties"] == 24
    assert cmp["ci95"][0] <= cmp["mean_diff"] <= cmp["ci95"][1]

    json_path, md_path = write_results(result, tmp_path / "out")
    assert json.loads(json_path.read_text())["experiment"] == "fake-grid"
    md = md_path.read_text(encoding="utf-8")
    assert "| hybrid+lexical |" in md and "Latency by stage" in md
    assert render_markdown(result) == md


def test_experiment_config_validation(config_file):
    raw = config_file.read_text()
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                "name": "x",
                "dataset": {"path": SAMPLE},
                "baseline": "missing",
                "runs": [{"name": "a"}],
            }
        )
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                "name": "x",
                "dataset": {"path": SAMPLE},
                "primary_metric": "ndcg@7",
                "runs": [{"name": "a"}],
            }
        )
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"name": "x", "dataset": {}, "runs": [{"name": "a"}]})
    assert "runs" in raw


runner = CliRunner()


def test_cli_search():
    result = runner.invoke(
        app,
        ["search", "E33 torque sensor", "-d", SAMPLE, "-e", "hashing", "-r", "lexical", "-k", "3"],
    )
    assert result.exit_code == 0, result.output
    assert "d05" in result.output


def test_cli_ask_with_fake_provider():
    result = runner.invoke(
        app,
        [
            "ask",
            "What does E21 mean?",
            "-d",
            SAMPLE,
            "-e",
            "hashing",
            "-r",
            "none",
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "[1]" in result.output and "cited" in result.output


def test_cli_eval(config_file, tmp_path):
    out = tmp_path / "results"
    result = runner.invoke(app, ["eval", str(config_file), "--out", str(out), "--max-queries", "5"])
    assert result.exit_code == 0, result.output
    data = json.loads((out / "fake-grid.json").read_text())
    assert data["dataset"]["queries_scored"] == 5


def test_cli_eval_logs_progress_lines_when_not_a_terminal(config_file, tmp_path):
    args = ["eval", str(config_file), "--out", str(tmp_path), "--max-queries", "5"]
    result = runner.invoke(app, [*args, "--log-every", "2"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    dense = [line for line in lines if line.startswith("dense:")]
    assert dense[0] == "dense: scoring 5 queries"
    assert [line.split()[1] for line in dense[1:]] == ["2/5", "4/5", "5/5"]
    assert "eta" in dense[1] and "s/query" in dense[-1]


def test_progress_log_estimates_remaining_time():
    lines: list[str] = []
    now = [100.0]
    log = ProgressLog(lines.append, every=10, clock=lambda: now[0])
    log("rerank", 0, 300)
    for done in range(1, 31):
        now[0] += 40.0  # 40 s per query
        log("rerank", done, 300)
    assert lines[0] == "rerank: scoring 300 queries"
    assert len(lines) == 4  # start + 10, 20, 30
    assert lines[-1].startswith("rerank: 30/300 queries  elapsed 20m00s  eta 3h00m (~")
