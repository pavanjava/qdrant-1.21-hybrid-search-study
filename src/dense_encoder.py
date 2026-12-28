import logging

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.backoff import Backoff

log = logging.getLogger(__name__)


class DenseEncoder:
    """EmbeddingGemma-2 through sentence-transformers, text modality only."""

    QUERY_PROMPT = "SearchQuery"

    def __init__(self, model: str, device: str, dtype: str, batch_size: int, long_doc_tokens: int = 2048):
        self.backoff = Backoff(batch_size)
        self.device, self.long_doc_tokens = device, long_doc_tokens
        self.model = SentenceTransformer(
            model, device=device,
            model_kwargs={"dtype": getattr(torch, dtype)},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
        log.info("dense model ready: dim=%s max_tokens=%s dtype=%s query_prompt=%r",
                 self.model.get_embedding_dimension(), self.model.max_seq_length, dtype,
                 self.model.prompts[self.QUERY_PROMPT])

    def documents(self, docs: list[dict]) -> np.ndarray:
        """Very long documents do not fit GPU memory; they are encoded whole on the CPU, one at a time."""
        texts, counts = self._texts(docs), self.token_counts(docs)
        short = [i for i, n in enumerate(counts) if n <= self.long_doc_tokens]
        vectors = np.empty((len(docs), self.model.get_embedding_dimension()), np.float32)
        if short:
            vectors[short] = self._encode([texts[i] for i in short], prompt="")
        for i, n in enumerate(counts):
            if n > self.long_doc_tokens:
                log.info("long document %s: %d tokens, encoding on CPU", docs[i]["doc_id"], n)
                vectors[i] = self._encode([texts[i]], device="cpu", prompt="")[0]
        return vectors

    def token_counts(self, docs: list[dict]) -> list[int]:
        encoded = self.model.tokenizer(self._texts(docs), truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    @staticmethod
    def _texts(docs: list[dict]) -> list[str]:
        return [f"title: {d['title'] or 'none'} | text: {d['abstract']}" for d in docs]

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name=self.QUERY_PROMPT)

    def _encode(self, texts: list[str], device: str | None = None, **prompt) -> np.ndarray:
        vectors = self.backoff.run(lambda size: self.model.encode(
            texts, batch_size=size, device=device or self.device, convert_to_numpy=True,
            show_progress_bar=False, **prompt)).astype(np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("dense embeddings contain NaN or inf")
        return vectors
