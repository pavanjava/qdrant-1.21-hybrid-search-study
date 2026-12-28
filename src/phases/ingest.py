import json
import logging
import time

import numpy as np
import torch

from settings import Settings
from src.context import Context
from src.dense_encoder import DenseEncoder
from src.sparse_encoder import SparseEncoder

log = logging.getLogger(__name__)


class IngestPhase:
    """P1: encode the corpus and queries once, then build and freeze the collection."""

    NAME = "p1"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.context = Context(settings, self.NAME)
        self.cache = self.context.cache
        self.timings_path = settings.vector_dir / "timings.json"
        self.timings = json.loads(self.timings_path.read_text()) if self.timings_path.exists() else {}

    def run(self) -> None:
        with self.context.step("load dataset") as step:
            loader = self.context.loader()
            documents = loader.documents()[: self.settings.doc_limit or None]
            queries = loader.queries()
        self.timings["dataset_load"] = step.seconds
        chunks = [documents[i:i + self.settings.chunk_size]
                  for i in range(0, len(documents), self.settings.chunk_size)]
        self.encode_dense(chunks, queries)
        self.encode_sparse(chunks, queries)
        self.build(documents, len(chunks))
        self.report(documents, len(chunks))

    def record(self, key: str, seconds: float) -> None:
        self.timings[key] = seconds
        self.timings_path.write_text(json.dumps(self.timings, indent=1))

    def encode_chunks(self, kind: str, chunks, encode, save) -> None:
        total = sum(map(len, chunks))
        done = encoded = 0
        with self.context.step(f"encode {kind} documents", documents=total, chunks=len(chunks)):
            started = time.perf_counter()
            for number, chunk in enumerate(chunks):
                name = f"{kind}_docs_{number:04d}"
                done += len(chunk)
                if self.cache.has(name) and name in self.timings:
                    continue
                began = time.perf_counter()
                save(name, encode(chunk))
                self.record(name, time.perf_counter() - began)
                torch.mps.empty_cache()
                encoded += len(chunk)
                rate = encoded / (time.perf_counter() - started)
                log.info("[p1] %s %d/%d (%.1f%%) %.1f docs/s eta=%.0f min", kind, done, total,
                         100 * done / total, rate, (total - done) / rate / 60)

    def encode_queries(self, kind: str, encoder, queries, save) -> None:
        for field in ("text", "narrative"):
            texts = [q[field] for q in queries]
            encoder.queries(texts[:2])
            vectors, milliseconds = [], []
            for text in texts:
                began = time.perf_counter()
                vectors.append(encoder.queries([text])[0])
                milliseconds.append((time.perf_counter() - began) * 1000)
            save(f"{kind}_{field}", vectors)
            self.record(f"query_ms_{kind}_{field}", float(np.mean(milliseconds)))
            log.info("[p1] %s %s queries: mean encode %.1f ms", kind, field, np.mean(milliseconds))

    def encode_dense(self, chunks, queries) -> None:
        s = self.settings
        if self.complete("dense", chunks) and self.complete("dtokens", chunks):
            return
        with self.context.step("load dense model", model=s.dense_model) as step:
            encoder = DenseEncoder(s.dense_model, s.device, s.dense_dtype, s.dense_batch_size, s.long_doc_tokens)
        self.record("dense_model_load", step.seconds)
        self.encode_chunks("dtokens", chunks, encoder.token_counts,
                           lambda name, counts: self.cache.save_dense(name, np.asarray(counts)))
        self.encode_chunks("dense", chunks, encoder.documents, self.cache.save_dense)
        self.encode_queries("dense", encoder, queries,
                            lambda name, v: self.cache.save_dense(name, np.stack(v)))

    def encode_sparse(self, chunks, queries) -> None:
        s = self.settings
        if self.complete("sparse", chunks) and self.complete("tokens", chunks):
            return
        with self.context.step("load sparse model", model=s.sparse_model) as step:
            encoder = SparseEncoder(s.sparse_model, s.device, s.sparse_batch_size)
        self.record("sparse_model_load", step.seconds)
        self.encode_chunks("sparse", chunks, encoder.documents, self.cache.save_sparse)
        self.encode_chunks("tokens", chunks, encoder.token_counts,
                           lambda name, counts: self.cache.save_dense(name, np.asarray(counts)))
        self.record("sparse_token_limit", encoder.max_tokens)
        self.encode_queries("sparse", encoder, queries, self.cache.save_sparse)

    def complete(self, kind: str, chunks) -> bool:
        names = [f"{kind}_docs_{n:04d}" for n in range(len(chunks))]
        queries = [] if kind.endswith("tokens") else [f"{kind}_text", f"{kind}_narrative"]
        done = all(self.cache.has(n) for n in names + queries) and all(n in self.timings for n in names)
        if done:
            log.info("[p1] %s vectors already cached, skipping", kind)
        return done

    def build(self, documents, chunk_count: int) -> None:
        store, name = self.context.store, self.settings.collection
        store.server_version()
        marker = self.settings.vector_dir / "collection.json"
        if marker.exists() and store.client.collection_exists(name) \
                and store.client.count(name).count == len(documents):
            log.info("[p1] collection %s already built, skipping upload", name)
            return
        dense = np.concatenate([self.cache.load_dense(f"dense_docs_{n:04d}") for n in range(chunk_count)])
        sparse = [row for n in range(chunk_count) for row in self.cache.load_sparse(f"sparse_docs_{n:04d}")]
        tokens = np.concatenate([self.cache.load_dense(f"tokens_docs_{n:04d}") for n in range(chunk_count)])
        if not len(dense) == len(sparse) == len(tokens) == len(documents):
            raise ValueError(f"cache size mismatch: {len(dense)} {len(sparse)} {len(tokens)} {len(documents)}")
        store.create(name, dense.shape[1], self.settings.segments)
        payloads = [{"doc_id": d["doc_id"], "title": d["title"], "granite_tokens": int(t)}
                    for d, t in zip(documents, tokens)]
        with self.context.step("upload points", points=len(documents)) as upload:
            store.upload(name, range(len(documents)), dense, sparse, payloads,
                         self.settings.upload_batch_size, upload)
        with self.context.step("wait for indexing") as indexing:
            info = store.wait_green(name, settle=30)
        store.freeze(name)
        marker.write_text(json.dumps({"upload_seconds": upload.seconds, "indexing_seconds": indexing.seconds,
                                      "points": info.points_count, "segments": info.segments_count}))

    def report(self, documents, chunk_count: int) -> None:
        store, monitor, s = self.context.store, self.context.monitor, self.settings
        build = json.loads((s.vector_dir / "collection.json").read_text())
        info = store.client.get_collection(s.collection)
        tokens = np.concatenate([self.cache.load_dense(f"tokens_docs_{n:04d}") for n in range(chunk_count)])
        document_terms = np.concatenate([np.diff(np.load(self.cache.path(f"sparse_docs_{n:04d}"))["indptr"])
                                         for n in range(chunk_count)])
        dense_tokens = np.concatenate([self.cache.load_dense(f"dtokens_docs_{n:04d}") for n in range(chunk_count)])
        query_terms = [len(i) for i, _ in self.cache.load_sparse("sparse_narrative")]

        def spread(values):
            return {"min": int(np.min(values)), "median": float(np.median(values)), "max": int(np.max(values))}

        def seconds(kind):
            return sum(self.timings[f"{kind}_docs_{n:04d}"] for n in range(chunk_count))

        def cache_bytes(kind):
            return sum(self.cache.path(f"{kind}_docs_{n:04d}").stat().st_size for n in range(chunk_count))

        with self.context.step("measure disk and memory"):
            files = monitor.collection_files(s.collection)
            total = sum(a for a, _ in files.values())
            encode_dense, encode_sparse = seconds("dense"), seconds("sparse")
            summary = {
                "points": info.points_count, "segments": info.segments_count,
                "status": info.status.value, "indexed_vectors": info.indexed_vectors_count,
                "ingestion_seconds": {
                    "dataset_load": self.timings["dataset_load"],
                    "dense_model_load": self.timings["dense_model_load"],
                    "sparse_model_load": self.timings["sparse_model_load"],
                    "dense_encode": encode_dense, "sparse_encode": encode_sparse,
                    "upload": build["upload_seconds"], "indexing_wait": build["indexing_seconds"],
                    "total": sum([self.timings["dataset_load"], self.timings["dense_model_load"],
                                  self.timings["sparse_model_load"], encode_dense, encode_sparse,
                                  build["upload_seconds"], build["indexing_seconds"]]),
                },
                "throughput_per_second": {
                    "dense_encode_docs": len(documents) / encode_dense,
                    "sparse_encode_docs": len(documents) / encode_sparse,
                    "upload_points": len(documents) / build["upload_seconds"],
                },
                "query_encode_ms": {k[9:]: v for k, v in self.timings.items() if k.startswith("query_ms_")},
                "disk_bytes": {
                    "dataset": monitor.folder_bytes(s.cache_dir / "ir_datasets"),
                    "dense_model": self.weight_bytes(s.dense_model),
                    "sparse_model": self.weight_bytes(s.sparse_model),
                    "dense_vector_cache": cache_bytes("dense"), "sparse_vector_cache": cache_bytes("sparse"),
                    "collection_allocated": total,
                    "collection_apparent": sum(a for _, a in files.values()),
                    "collection_per_document": total / len(documents),
                    "collection_by_component": monitor.components(files),
                },
                "memory_bytes": {"peak_process": monitor.peak_ram_bytes(),
                                 "container_all_collections": monitor.container_ram_bytes()},
                "corpus": {
                    "documents": len(documents), "tokens": spread(tokens),
                    "dense_tokens": spread(dense_tokens),
                    "dense_encoded_on_cpu": int((dense_tokens > s.long_doc_tokens).sum()),
                    "dense_over_model_context": int((dense_tokens > s.dense_context_tokens).sum()),
                    "over_token_limit": int((tokens > self.timings["sparse_token_limit"]).sum()),
                    "empty_abstracts": sum(not d["abstract"] for d in documents),
                    "document_nonzeros": spread(document_terms),
                    "narrative_query_nonzeros": spread(query_terms),
                },
            }
        log.info("[p1] summary %s", json.dumps(summary))
        self.context.writer.save("summary", summary)

    @staticmethod
    def weight_bytes(model: str) -> int:
        from huggingface_hub import scan_cache_dir
        return next(r.size_on_disk for r in scan_cache_dir().repos if r.repo_id == model)
