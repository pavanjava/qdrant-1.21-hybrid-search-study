import logging
import time

from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)


class QdrantStore:
    """Creates, fills and drops this experiment's collections; never touches any other."""

    def __init__(self, url: str, api_key: str, prefix: str):
        self.client = QdrantClient(url=url, api_key=api_key, timeout=300)
        self.prefix = prefix

    def server_version(self) -> str:
        version = self.client.info().version
        if not version.startswith("1.21."):
            raise RuntimeError(f"Qdrant 1.21.x required, server reports {version}")
        return version

    def name(self, suffix: str) -> str:
        return f"{self.prefix}{suffix}"

    def drop(self, name: str) -> None:
        if not name.startswith(self.prefix):
            raise ValueError(f"refusing to delete {name}: not prefixed {self.prefix}")
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
            log.info("dropped collection %s", name)

    def create(self, name: str, dim: int, segments: int, indexing_threshold: int = 10_000) -> None:
        self.drop(name)
        self.client.create_collection(
            name,
            shard_number=1,
            vectors_config={"dense": models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
                memory=models.Memory.COLD,
                quantization_config=models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(
                    bits=models.TurboQuantBitSize.BITS2, memory=models.Memory.PINNED)),
            )},
            sparse_vectors_config={"sparse": models.SparseVectorParams(index=models.SparseIndexParams())},
            optimizers_config=models.OptimizersConfigDiff(
                default_segment_number=segments, indexing_threshold=indexing_threshold),
            rescoring_strategy=models.RescoringStrategy.BY_SEGMENT,
        )
        log.info("created %s: dense %dd cosine cold + turbo bits2, sparse, %d segments", name, dim, segments)

    def upload(self, name, ids, dense, sparse, payloads, batch_size, step) -> None:
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            self.client.upsert(name, wait=True, points=[
                models.PointStruct(id=ids[i], payload=payloads[i], vector={
                    "dense": dense[i].tolist(),
                    "sparse": models.SparseVector(indices=sparse[i][0].tolist(), values=sparse[i][1].tolist()),
                }) for i in range(start, stop)])
            step.progress(stop, len(ids))

    def wait_green(self, name: str, timeout: float = 7200, settle: int = 5, accept=("green",)):
        """Ready several polls in a row, since optimizers start a moment after upload."""
        started, ready, logged = time.perf_counter(), 0, 0.0
        while ready < settle:
            info = self.client.get_collection(name)
            ready = ready + 1 if info.status.value in accept else 0
            elapsed = time.perf_counter() - started
            if elapsed - logged >= 10 or ready == settle:
                logged = elapsed
                log.info("  %s status=%s segments=%s points=%s indexed=%s waited=%.0fs", name,
                         info.status.value, info.segments_count, info.points_count,
                         info.indexed_vectors_count, elapsed)
            if elapsed > timeout:
                raise TimeoutError(f"{name} not ready after {timeout:.0f}s")
            time.sleep(1)
        return info

    def freeze(self, name: str) -> None:
        self.client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(max_optimization_threads=0))
        log.info("froze optimizer on %s", name)

    def set_rescoring(self, name: str, strategy: str) -> None:
        wanted = models.RescoringStrategy(strategy)
        self.client.update_collection(name, rescoring_strategy=wanted)
        actual = self.client.get_collection(name).config.rescoring_strategy
        if actual != wanted:
            raise RuntimeError(f"rescoring_strategy not applied: wanted {wanted}, read back {actual}")
        log.info("rescoring_strategy=%s on %s", strategy, name)

    def wait_server(self, timeout: float = 600) -> None:
        started = time.perf_counter()
        while True:
            try:
                self.client.get_collections()
                return
            except Exception as error:
                if time.perf_counter() - started > timeout:
                    raise TimeoutError(f"Qdrant did not come back: {error}") from error
                time.sleep(1)
