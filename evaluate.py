"""Offline retrieval evaluation: BM25 vs dense vs hybrid.

Relevance is judged automatically from catalogue attributes (product type, colour,
gender, price), so no hand-labelling is needed. Each test query states what a
correct product looks like. Metrics:
- precision@5: share of the top 5 results that are relevant
- hit@5: share of queries with at least one relevant result in the top 5
- MRR: how high the first relevant result ranks, on average

Run:  python evaluate.py   (writes eval_results.md)
"""
from __future__ import annotations

import json
from pathlib import Path

from shopassist.search import Catalog

QUERIES_FILE = Path(__file__).parent / "eval_queries.json"


def is_relevant(product: dict, rule: dict) -> bool:
    if "article_type" in rule and product["article_type"] not in rule["article_type"]:
        return False
    if "colour" in rule and product["colour"] != rule["colour"]:
        return False
    if "gender" in rule and product["gender"] not in rule["gender"]:
        return False
    if "max_price" in rule and product["price"] > rule["max_price"]:
        return False
    return True


def evaluate(catalog: Catalog, queries: list[dict], k: int = 5) -> dict[str, dict]:
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        precisions, hits, rrs = [], [], []
        for q in queries:
            found = catalog.search(q["query"], k=k, mode=mode)
            rel = [is_relevant(p, q["relevant_if"]) for p in found]
            precisions.append(sum(rel) / k)
            hits.append(1.0 if any(rel) else 0.0)
            rrs.append(next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0))
        n = len(queries)
        results[mode] = {"precision@5": sum(precisions) / n, "hit@5": sum(hits) / n,
                         "MRR": sum(rrs) / n}
    return results


def to_markdown(results: dict[str, dict], n_queries: int) -> str:
    lines = [f"# Retrieval evaluation ({n_queries} queries)", "",
             "| Retriever | precision@5 | hit@5 | MRR |", "| --- | --- | --- | --- |"]
    for mode, m in results.items():
        lines.append(f"| {mode} | {m['precision@5']:.2f} | {m['hit@5']:.2f} | {m['MRR']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    queries = json.loads(QUERIES_FILE.read_text())
    results = evaluate(Catalog(), queries)
    md = to_markdown(results, len(queries))
    Path("eval_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
