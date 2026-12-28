import logging
import time

import numpy as np

log = logging.getLogger(__name__)


class LatencyStats:
    """Times one search per query: warm-up pass, then repeated passes."""

    def __init__(self, repeats: int):
        self.repeats = repeats

    def measure(self, searches: dict, warmup: bool = True) -> tuple[dict, dict]:
        if warmup:
            for search in searches.values():
                search()
        results, milliseconds = {}, []
        for _ in range(self.repeats):
            for query, search in searches.items():
                started = time.perf_counter()
                results[query] = search()
                milliseconds.append((time.perf_counter() - started) * 1000)
        return results, self.summary(milliseconds)

    @staticmethod
    def summary(milliseconds: list[float]) -> dict:
        values = np.asarray(milliseconds)
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        return {"samples": len(values), "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
                "mean_ms": float(values.mean()), "min_ms": float(values.min()), "max_ms": float(values.max()),
                "queries_per_second": float(1000 / values.mean())}
