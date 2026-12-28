from dataclasses import dataclass

from qdrant_client import QdrantClient, models


@dataclass
class Hit:
    id: int
    score: float
    branches: list | None = None


class Searcher:
    """Sparse, dense and hybrid queries with a fixed tie order (score, then id)."""

    def __init__(self, client: QdrantClient, collection: str, candidates: int):
        self.client, self.collection, self.candidates = client, collection, candidates

    def sparse(self, terms, cap: int | None = None, limit: int | None = None) -> list[Hit]:
        return self._query(query=terms, using="sparse", limit=limit, search_params=self._sparse_params(cap))

    def dense(self, vector, oversampling: float, limit: int | None = None) -> list[Hit]:
        return self._query(query=vector, using="dense", limit=limit,
                           search_params=self._dense_params(oversampling))

    def exact_dense(self, vector) -> list[Hit]:
        params = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
        return self._query(query=vector, using="dense", search_params=params)

    def hybrid(self, vector, terms, oversampling: float, cap: int | None = None,
               with_branches: bool = False) -> list[Hit]:
        """Branch order in the response: sparse, then dense."""
        prefetch = [
            models.Prefetch(query=terms, using="sparse", limit=self.candidates, params=self._sparse_params(cap)),
            models.Prefetch(query=vector, using="dense", limit=self.candidates,
                            params=self._dense_params(oversampling)),
        ]
        return self._query(prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
                           with_prefetch_scores=with_branches)

    def _query(self, limit: int | None = None, **request) -> list[Hit]:
        points = self.client.query_points(self.collection, limit=limit or self.candidates,
                                          with_payload=False, **request).points
        hits = [Hit(p.id, p.score, [b.score if b else None for b in p.prefetch] if p.prefetch else None)
                for p in points]
        return sorted(hits, key=lambda h: (-h.score, h.id))

    @staticmethod
    def _sparse_params(cap):
        return models.SearchParams(max_sparse_dims=cap) if cap else None

    @staticmethod
    def _dense_params(oversampling):
        return models.SearchParams(
            quantization=models.QuantizationSearchParams(rescore=True, oversampling=oversampling))
