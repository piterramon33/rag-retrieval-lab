"""Which relevance grades does each first stage put in its NFCorpus top 20?

Local only. Rebuilds the dense and weighted-hybrid retrievers from the cached
embeddings, takes each query's top 20, and compares the grade-1 and grade-2
abstracts in it with the per-query gap between the two Claude runs.
Run from the repo root: uv run python scripts/nfcorpus_grades.py
"""

import json

import numpy as np

from raglab.embeddings import get_embedder
from raglab.experiment import ExperimentConfig
from raglab.retriever import RetrievalConfig, Retriever

cfg = ExperimentConfig.from_yaml("configs/nfcorpus-first-stage.yaml")
ds = cfg.dataset.load()
emb = get_embedder("BAAI/bge-small-en-v1.5")
top20 = {}
for spec in cfg.runs:
    r = Retriever(ds.documents, RetrievalConfig(**spec.model_dump(exclude={"name"})), embedder=emb)
    top20[spec.name] = {
        qid: r.search(text, k=100).doc_ids[:20] for qid, text in ds.judged_queries.items()
    }


def per_query(path, run):
    with open(path) as fh:
        p = json.load(fh)["per_query"][run]
    return dict(zip(p["query_ids"], p["ndcg@10"], strict=True))


claude_dense = per_query("results/nfcorpus-dense-llm.json", "dense+llm")
claude_hybrid = per_query("results/nfcorpus-llm.json", "hybrid-weighted+llm")
ids = sorted(claude_dense)


def counts(run, qid):
    q = ds.qrels[qid]
    g = [q.get(d, 0) for d in top20[run][qid]]
    return sum(x == 1 for x in g), sum(x == 2 for x in g)


d1 = np.array([counts("hybrid-weighted", q)[0] - counts("dense", q)[0] for q in ids])
d2 = np.array([counts("hybrid-weighted", q)[1] - counts("dense", q)[1] for q in ids])
gain = d1 + 2 * d2  # linear gain, as nDCG here uses
dc = np.array([claude_hybrid[q] - claude_dense[q] for q in ids])

print("queries", len(ids))
print("extra grade-1 in hybrid top 20, total:", int(d1.sum()), " grade-2:", int(d2.sum()))
for name, x in [
    ("count gap (any grade)", d1 + d2),
    ("grade-2 gap", d2),
    ("gain gap (1*g1 + 2*g2)", gain),
]:
    print(f"corr with Claude gap, {name}: {np.corrcoef(x, dc)[0, 1]:.3f}")
cnt = d1 + d2
for label, m in [("hybrid more relevant", cnt > 0), ("dense more relevant", cnt < 0)]:
    print(
        f"{label}: {int(m.sum())} queries, mean extra grade-1 {abs(d1[m].mean()):.2f},"
        f" net grade-2 gap {d2[m].mean():+.2f}, Claude gap {dc[m].mean():+.3f}"
    )
same_count = cnt == 0
for label, m in [
    ("same count, hybrid more grade-2", same_count & (d2 > 0)),
    ("same count, dense more grade-2", same_count & (d2 < 0)),
]:
    gap = f"{dc[m].mean():+.3f}" if m.any() else "n/a"
    print(f"{label}: {int(m.sum())} queries, Claude gap {gap}")
