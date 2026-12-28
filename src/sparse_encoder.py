import logging

import numpy as np
from sentence_transformers import SparseEncoder as STSparseEncoder

from src.backoff import Backoff

log = logging.getLogger(__name__)


class SparseEncoder:
    """Granite 30M sparse, natural output: no cap on active dimensions."""

    def __init__(self, model: str, device: str, batch_size: int):
        self.backoff = Backoff(batch_size)
        self.model = STSparseEncoder(model, device=device)
        self.max_tokens = self.model.max_seq_length
        log.info("sparse model ready: max_tokens=%s max_active_dims=%s",
                 self.max_tokens, self.model.max_active_dims)

    def documents(self, docs: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
        return self._split(self.backoff.run(
            lambda size: self.model.encode_document(self.texts(docs), **self._options(size))))

    def queries(self, texts: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        return self._split(self.backoff.run(lambda size: self.model.encode_query(texts, **self._options(size))))

    def token_counts(self, docs: list[dict]) -> list[int]:
        encoded = self.model.tokenizer(self.texts(docs), truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    @staticmethod
    def texts(docs: list[dict]) -> list[str]:
        return [f"{d['title']} {d['abstract']}".strip() for d in docs]

    @staticmethod
    def _options(batch_size: int) -> dict:
        return {"batch_size": batch_size, "convert_to_tensor": True,
                "save_to_cpu": True, "show_progress_bar": False}

    @staticmethod
    def _split(matrix) -> list[tuple[np.ndarray, np.ndarray]]:
        matrix = matrix.coalesce()
        rows, columns = matrix.indices().numpy()
        values = matrix.values().float().numpy()
        cuts = np.searchsorted(rows, np.arange(1, matrix.shape[0]))
        return list(zip(np.split(columns, cuts), np.split(values, cuts)))
