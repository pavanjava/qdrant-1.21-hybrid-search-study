import csv
import logging

import numpy as np

from src.context import Context
from src.latency import LatencyStats
from src.quality import QualityMetrics
from src.searcher import Searcher

log = logging.getLogger(__name__)


class Runner:
    """Runs a named search over all queries; scores, times and saves it."""

    def __init__(self, context: Context):
        settings = context.settings
        self.context = context
        self.searcher = Searcher(context.store.client, settings.collection, settings.candidates)
        self.quality = QualityMetrics(settings.bootstrap_samples, settings.seed)
        self.latency = LatencyStats(settings.repeats)
        loader = context.loader()
        self.qrels = loader.qrels()
        self.queries = loader.queries()
        self.doc_ids = [d["doc_id"] for d in self.limited(loader.documents())]
        self.dense = {f: context.cache.load_dense(f"dense_{f}") for f in ("text", "narrative")}
        self.sparse = {f: context.cache.load_sparse(f"sparse_{f}") for f in ("text", "narrative")}
        self.runs: dict[str, dict] = {}

    def limited(self, documents: list[dict]) -> list[dict]:
        return documents[: self.context.settings.doc_limit or None]

    def vectors(self, field: str = "narrative") -> dict[str, tuple]:
        """query id -> (dense list, sparse vector)."""
        from qdrant_client import models
        return {q["query_id"]: (self.dense[field][i].tolist(), models.SparseVector(
                    indices=self.sparse[field][i][0].tolist(), values=self.sparse[field][i][1].tolist()))
                for i, q in enumerate(self.queries)}

    def run(self, name: str, search, field: str = "narrative") -> dict:
        """search(dense_vector, sparse_vector) -> hits."""
        with self.context.step(f"run {name}", queries=len(self.queries)):
            searches = {q: (lambda v=v: search(*v)) for q, v in self.vectors(field).items()}
            hits, latency = self.latency.measure(searches)
            record = self.score(name, hits)
            record["latency"] = latency
            log.info("  %-34s ndcg@10=%.4f recall@100=%.4f mrr@10=%.4f p50=%.1fms p95=%.1fms", name,
                     record["mean"]["ndcg@10"], record["mean"]["recall@100"], record["mean"]["mrr@10"],
                     latency["p50_ms"], latency["p95_ms"])
        return record

    def score(self, name: str, hits: dict) -> dict:
        ranked = {q: [self.doc_ids[h.id] for h in found] for q, found in hits.items()}
        per_query = {q: self.quality.evaluate(ranked[q], self.qrels[q]) for q in ranked}
        mean = {k: float(np.mean([m[k] for m in per_query.values()])) for k in next(iter(per_query.values()))}
        self.runs[name] = {"ranked": ranked, "per_query": per_query}
        self.context.writer.save(f"run_{name}", {
            "results": {q: [[self.doc_ids[h.id], h.score] for h in found] for q, found in hits.items()},
            "per_query": per_query})
        return {"name": name, "mean": mean}

    def compare(self, base: str, other: str) -> dict:
        a, b = self.runs[base], self.runs[other]
        return {
            "baseline": base,
            "overlap@10": float(np.mean([self.quality.overlap(a["ranked"][q], b["ranked"][q]) for q in a["ranked"]])),
            "lost": self.quality.lost(a["ranked"], b["ranked"], self.qrels),
            "difference": {m: self.quality.paired_difference(
                [a["per_query"][q][m] for q in a["ranked"]], [b["per_query"][q][m] for q in a["ranked"]])
                for m in ("ndcg@10", "recall@100", "mrr@10")},
        }

    def save_summary(self, records: list[dict], **extra) -> None:
        self.context.writer.save("summary", {"runs": records, **extra})
        rows = [{"run": r["name"], **r["mean"], **r.get("latency", {}),
                 "overlap@10": r.get("versus", {}).get("overlap@10")} for r in records]
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with open(self.context.writer.folder / "summary.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            writer.writerows(rows)
