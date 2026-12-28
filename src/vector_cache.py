import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class VectorCache:
    """Dense and sparse vectors on disk; written atomically so partial files never count."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.folder / f"{name}.npz"

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def save_dense(self, name: str, vectors: np.ndarray) -> int:
        return self._save(name, vectors=vectors)

    def load_dense(self, name: str) -> np.ndarray:
        return np.load(self.path(name))["vectors"]

    def save_sparse(self, name: str, rows: list[tuple[np.ndarray, np.ndarray]]) -> int:
        return self._save(
            name,
            indptr=np.cumsum([0] + [len(i) for i, _ in rows]),
            indices=np.concatenate([i for i, _ in rows]).astype(np.int32),
            values=np.concatenate([v for _, v in rows]).astype(np.float32),
        )

    def load_sparse(self, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
        data = np.load(self.path(name))
        cuts = data["indptr"][1:-1]
        return list(zip(np.split(data["indices"], cuts), np.split(data["values"], cuts)))

    def _save(self, name: str, **arrays) -> int:
        temp = self.folder / f"{name}.tmp.npz"
        np.savez(temp, **arrays)
        temp.replace(self.path(name))
        size = self.path(name).stat().st_size
        log.info("cached %s (%.2f MB)", self.path(name).name, size / 1e6)
        return size
