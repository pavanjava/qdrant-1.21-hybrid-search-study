import logging
import platform
import random
import shutil
from collections import Counter
from importlib.metadata import version

import numpy as np
from qdrant_client import models

from settings import Settings
from src.data_loader import DatasetLoader
from src.dense_encoder import DenseEncoder
from src.qdrant_store import QdrantStore
from src.resources import ResourceMonitor
from src.results import ResultWriter
from src.sparse_encoder import SparseEncoder
from src.step import Step
from src.vector_cache import VectorCache

log = logging.getLogger(__name__)


class VerifyPhase:
    """P0: check versions, data, models and every 1.21 parameter on a sample."""

    NAME = "p0"
    EXPECTED = {"documents": 171_332, "queries": 50, "judgements": 66_336}
    PACKAGES = ("qdrant-client", "sentence-transformers", "transformers", "torch", "ir_datasets", "numpy")

    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key, settings.collection_prefix)
        self.monitor = ResourceMonitor(settings.qdrant_container)
        self.cache = VectorCache(settings.cache_dir / "sample")
        self.writer = ResultWriter(settings.results_dir, self.NAME)
        self.report: dict = {}

    def run(self) -> None:
        self.check_versions()
        documents, queries = self.check_dataset()
        dense, sparse = self.load_models()
        sample = random.Random(self.settings.seed).sample(documents, self.settings.sample_size)
        vectors = self.encode_sample(dense, sparse, sample, queries)
        self.project_full_run(len(documents))
        self.check_qdrant_features(sample, *vectors)
        self.report["peak_process_ram_bytes"] = self.monitor.peak_ram_bytes()
        self.writer.save("verify", self.report)

    def step(self, name: str, **details) -> Step:
        return Step(self.NAME, name, **details)

    def check_versions(self) -> None:
        with self.step("check versions"):
            self.report["versions"] = {
                "qdrant_server": self.store.server_version(),
                "python": platform.python_version(),
                **{p: version(p) for p in self.PACKAGES},
            }
            log.info("versions %s", self.report["versions"])

    def check_dataset(self):
        with self.step("load dataset", dataset=self.settings.dataset) as step:
            loader = DatasetLoader(self.settings.dataset)
            documents, queries, qrels = loader.documents(), loader.queries(), loader.qrels()
        counts = {"documents": len(documents), "queries": len(queries),
                  "judgements": sum(map(len, qrels.values()))}
        labels = Counter(r for judged in qrels.values() for r in judged.values())
        log.info("counts %s | judgement labels %s", counts, dict(sorted(labels.items())))
        if counts != self.EXPECTED:
            raise ValueError(f"dataset counts differ from spec: {counts} != {self.EXPECTED}")
        for key in ("text", "narrative"):
            if not all(q.get(key) for q in queries):
                raise ValueError(f"some queries have no '{key}' field")
        self.report["dataset"] = {
            **counts, "judgement_labels": dict(labels), "load_seconds": step.seconds,
            "empty_titles": sum(not d["title"] for d in documents),
            "empty_abstracts": sum(not d["abstract"] for d in documents),
            "disk_bytes": self.monitor.folder_bytes(self.settings.cache_dir / "ir_datasets"),
        }
        log.info("dataset %s", self.report["dataset"])
        return documents, queries

    def load_models(self):
        s = self.settings
        with self.step("load dense model", model=s.dense_model, device=s.device) as dense_step:
            dense = DenseEncoder(s.dense_model, s.device, s.dense_dtype, s.dense_batch_size, s.long_doc_tokens)
        with self.step("load sparse model", model=s.sparse_model, device=s.device) as sparse_step:
            sparse = SparseEncoder(s.sparse_model, s.device, s.sparse_batch_size)
        self.report["models"] = {
            "dense_load_seconds": dense_step.seconds, "sparse_load_seconds": sparse_step.seconds,
            "dense_weight_bytes": self.weight_bytes(s.dense_model),
            "sparse_weight_bytes": self.weight_bytes(s.sparse_model),
        }
        log.info("models %s", self.report["models"])
        return dense, sparse

    @staticmethod
    def weight_bytes(model: str) -> int:
        from huggingface_hub import scan_cache_dir
        return next(r.size_on_disk for r in scan_cache_dir().repos if r.repo_id == model)

    def encode_sample(self, dense, sparse, sample, queries):
        texts = [q["narrative"] for q in queries]
        with self.step("encode sample dense", documents=len(sample)) as dense_step:
            dense_docs = dense.documents(sample)
        with self.step("encode sample sparse", documents=len(sample)) as sparse_step:
            sparse_docs = sparse.documents(sample)
        with self.step("encode narrative queries", queries=len(texts)) as query_step:
            dense_queries, sparse_queries = dense.queries(texts), sparse.queries(texts)
        tokens = sparse.token_counts(sample)
        dim = dense_docs.shape[1]
        if dim != 768:
            raise ValueError(f"expected 768 dense dimensions, got {dim}")
        self.report["sample"] = {
            "documents": len(sample),
            "dense_seconds": dense_step.seconds, "dense_docs_per_second": len(sample) / dense_step.seconds,
            "sparse_seconds": sparse_step.seconds, "sparse_docs_per_second": len(sample) / sparse_step.seconds,
            "query_encode_seconds_both_models": query_step.seconds,
            "dense_cache_bytes": self.cache.save_dense("dense", dense_docs),
            "sparse_cache_bytes": self.cache.save_sparse("sparse", sparse_docs),
            "document_tokens": self.spread(tokens),
            "documents_over_token_limit": sum(t > sparse.max_tokens for t in tokens),
            "document_nonzeros": self.spread([len(i) for i, _ in sparse_docs]),
            "narrative_query_nonzeros": self.spread([len(i) for i, _ in sparse_queries]),
        }
        log.info("sample %s", self.report["sample"])
        return dense_docs, sparse_docs, dense_queries, sparse_queries

    @staticmethod
    def spread(values: list[int]) -> dict:
        return {"min": int(min(values)), "median": float(np.median(values)), "max": int(max(values))}

    def project_full_run(self, total: int) -> None:
        sample = self.report["sample"]
        scale = total / sample["documents"]
        self.report["projection"] = {
            "note": "extrapolated from the sample, not measured",
            "dense_encode_minutes": sample["dense_seconds"] * scale / 60,
            "sparse_encode_minutes": sample["sparse_seconds"] * scale / 60,
            "dense_cache_bytes": int(sample["dense_cache_bytes"] * scale),
            "sparse_cache_bytes": int(sample["sparse_cache_bytes"] * scale),
            "free_disk_bytes": shutil.disk_usage(self.settings.cache_dir).free,
        }
        log.info("projection %s", self.report["projection"])

    def check_qdrant_features(self, sample, dense, sparse, dense_queries, sparse_queries) -> None:
        name = self.store.name("p0")
        with self.step("create and fill sample collection", collection=name) as step:
            self.store.create(name, dense.shape[1], self.settings.segments, indexing_threshold=100)
            self.store.upload(name, list(range(len(sample))), dense, sparse,
                              [{"doc_id": d["doc_id"], "title": d["title"]} for d in sample],
                              self.settings.upload_batch_size, step)
            info = self.store.wait_green(name)
        try:
            vector = dense_queries[0].tolist()
            longest = int(np.argmax([len(i) for i, _ in sparse_queries]))
            terms = models.SparseVector(indices=sparse_queries[longest][0].tolist(),
                                        values=sparse_queries[longest][1].tolist())
            self.check_storage_config(info)
            self.check_rescoring(name, vector)
            self.check_sparse_cut(name, terms)
            self.check_prefetch_scores(name, vector, terms)
            self.measure_collection(name, info)
        finally:
            self.store.drop(name)

    def require(self, check: str, passed: bool, detail: str = "") -> None:
        self.report.setdefault("checks", {})[check] = passed
        log.info("CHECK %-45s %s %s", check, "PASS" if passed else "FAIL", detail)
        if not passed:
            raise ValueError(f"unsupported or ignored by the server: {check} {detail}")

    def check_storage_config(self, info) -> None:
        dense = info.config.params.vectors["dense"]
        turbo = dense.quantization_config.turbo
        self.require("dense originals memory=cold", dense.memory == models.Memory.COLD)
        self.require("turboquant bits2 pinned in RAM",
                     turbo.bits == models.TurboQuantBitSize.BITS2 and turbo.memory == models.Memory.PINNED)
        self.require("one shard", info.config.params.shard_number == 1)

    def check_rescoring(self, name: str, vector: list[float]) -> None:
        for strategy in (models.RescoringStrategy.BY_SHARD, models.RescoringStrategy.BY_SEGMENT):
            with self.step("patch rescoring", strategy=strategy.value):
                self.store.client.update_collection(name, rescoring_strategy=strategy)
                stored = self.store.client.get_collection(name).config
                actual = getattr(stored, "rescoring_strategy", None)
                self.require(f"rescoring_strategy={strategy.value} stored", actual == strategy, f"read back {actual}")
                params = models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0))
                found = self.store.client.query_points(name, query=vector, using="dense",
                                                       search_params=params, limit=10).points
                self.require(f"dense search under {strategy.value}", len(found) == 10)
        exact = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
        found = self.store.client.query_points(name, query=vector, using="dense", search_params=exact, limit=10).points
        self.require("exact dense search, quantization ignored", len(found) == 10)

    def search_sparse(self, name: str, terms, cap: int | None, limit: int = 20):
        params = models.SearchParams(max_sparse_dims=cap) if cap else None
        points = self.store.client.query_points(name, query=terms, using="sparse",
                                                search_params=params, limit=limit).points
        return [(p.id, round(p.score, 4)) for p in points]

    def check_sparse_cut(self, name: str, terms) -> None:
        full, cut = self.search_sparse(name, terms, None), self.search_sparse(name, terms, 1)
        self.require("max_sparse_dims changes results", full != cut,
                     f"query has {len(terms.indices)} terms; uncut top={full[0]} cap=1 top={cut[0]}")

    def check_prefetch_scores(self, name: str, vector, terms) -> None:
        def hybrid(cap):
            params = models.SearchParams(max_sparse_dims=cap) if cap else None
            return self.store.client.query_points(
                name,
                prefetch=[models.Prefetch(query=terms, using="sparse", limit=20, params=params),
                          models.Prefetch(query=vector, using="dense", limit=20)],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=40, with_prefetch_scores=True).points

        points = hybrid(None)
        self.require("with_prefetch_scores returns two entries",
                     all(p.prefetch and len(p.prefetch) == 2 for p in points))
        self.require("absent from a branch gives null",
                     any(entry is None for p in points for entry in p.prefetch))
        alone = dict(self.search_sparse(name, terms, None))
        inside = {p.id: round(p.prefetch[0].score, 4) for p in points if p.prefetch[0]}
        self.require("prefetch score equals standalone score", inside == alone)
        cut = {p.id: round(p.prefetch[0].score, 4) for p in hybrid(1) if p.prefetch[0]}
        self.require("max_sparse_dims applies inside a prefetch", cut != inside)

    def measure_collection(self, name: str, info) -> None:
        with self.step("measure collection on disk", collection=name):
            files = self.monitor.collection_files(name)
            for path, (allocated, apparent) in sorted(files.items()):
                log.debug("file %s allocated=%d apparent=%d", path, allocated, apparent)
            self.report["sample_collection"] = {
                "points": info.points_count, "segments": info.segments_count,
                "indexed_vectors": info.indexed_vectors_count,
                "allocated_bytes": sum(a for a, _ in files.values()),
                "apparent_bytes": sum(a for _, a in files.values()),
                "allocated_bytes_by_component": self.monitor.components(files),
                "container_ram_bytes_all_collections": self.monitor.container_ram_bytes(),
                "files": sorted(files),
            }
            log.info("collection %s", {k: v for k, v in self.report["sample_collection"].items() if k != "files"})
