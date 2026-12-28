import math

import numpy as np


class QualityMetrics:
    """Retrieval quality against human judgements (relevance >= 1) and paired bootstrap."""

    def __init__(self, samples: int = 10_000, seed: int = 42):
        self.samples, self.seed = samples, seed

    def evaluate(self, ranked: list[str], judged: dict[str, int]) -> dict[str, float]:
        relevant = {d for d, r in judged.items() if r >= 1}
        hits = [d in relevant for d in ranked]
        first = next((i for i, hit in enumerate(hits[:10]) if hit), None)
        precisions = [sum(hits[: i + 1]) / (i + 1) for i, hit in enumerate(hits[:100]) if hit]
        return {
            "ndcg@10": self._ndcg(ranked, judged, 10),
            "ndcg@100": self._ndcg(ranked, judged, 100),
            "mrr@10": 0.0 if first is None else 1 / (first + 1),
            "map@100": sum(precisions) / len(relevant) if relevant else 0.0,
            "precision@10": sum(hits[:10]) / 10,
            "recall@10": sum(hits[:10]) / len(relevant) if relevant else 0.0,
            "recall@100": sum(hits[:100]) / len(relevant) if relevant else 0.0,
            "hit@1": float(any(hits[:1])),
            "hit@10": float(any(hits[:10])),
            "judged@10": sum(d in judged for d in ranked[:10]) / 10,
        }

    @staticmethod
    def _ndcg(ranked, judged, k) -> float:
        def dcg(gains):
            return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

        ideal = dcg(sorted((max(r, 0) for r in judged.values()), reverse=True)[:k])
        return dcg([max(judged.get(d, 0), 0) for d in ranked[:k]]) / ideal if ideal else 0.0

    @staticmethod
    def overlap(base: list[str], other: list[str], k: int = 10) -> float:
        return len(set(base[:k]) & set(other[:k])) / max(len(base[:k]), 1)

    @staticmethod
    def label(doc: str, judged: dict[str, int]) -> str:
        if doc not in judged:
            return "unjudged"
        return "relevant" if judged[doc] >= 1 else "not_relevant"

    def lost(self, base: dict, other: dict, qrels: dict) -> dict:
        """Documents in the baseline top 10 that left it, by judgement, with bootstrap CI over queries."""
        labels = ("relevant", "not_relevant", "unjudged")
        rows = np.zeros((len(base), 3))
        for i, query in enumerate(base):
            for doc in set(base[query][:10]) - set(other[query][:10]):
                rows[i, labels.index(self.label(doc, qrels[query]))] += 1
        totals, total = rows.sum(axis=0), rows.sum()
        result = {"lost_documents": int(total), "queries_with_loss": int((rows.sum(axis=1) > 0).sum())}
        picks = np.random.default_rng(self.seed).integers(0, len(base), (self.samples, len(base)))
        sampled = rows[picks].sum(axis=1)
        for i, name in enumerate(labels):
            result[name] = int(totals[i])
            result[f"{name}_share"] = float(totals[i] / total) if total else None
            with np.errstate(invalid="ignore"):
                shares = sampled[:, i] / sampled.sum(axis=1)
            result[f"{name}_share_ci95"] = np.nanpercentile(shares, [2.5, 97.5]).tolist() if total else None
        return result

    def paired_difference(self, base: list[float], other: list[float]) -> dict:
        difference = np.asarray(other) - np.asarray(base)
        picks = np.random.default_rng(self.seed).integers(0, len(difference), (self.samples, len(difference)))
        low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
        return {"mean": float(difference.mean()), "ci95": [float(low), float(high)],
                "queries_better": int((difference > 0).sum()), "queries_worse": int((difference < 0).sum())}


if __name__ == "__main__":
    q = QualityMetrics(samples=200)
    m = q.evaluate(["x", "a", "b"], {"a": 2, "b": 1, "x": 0, "c": 1})
    ideal = 2 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(m["ndcg@10"], (2 / math.log2(3) + 1 / math.log2(4)) / ideal)
    assert m["mrr@10"] == 0.5 and math.isclose(m["recall@10"], 2 / 3) and m["judged@10"] == 0.3
    assert math.isclose(m["map@100"], (1 / 2 + 2 / 3) / 3) and m["hit@1"] == 0
    lost = q.lost({"1": ["a", "x", "z"]}, {"1": ["b"]}, {"1": {"a": 1, "x": 0}})
    assert (lost["relevant"], lost["not_relevant"], lost["unjudged"]) == (1, 1, 1)
    print("quality self-check passed")
