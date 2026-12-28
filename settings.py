"""All settings, read from .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent


@dataclass(frozen=True)
class Settings:
    """Typed view of .env; a missing key fails at startup."""

    qdrant_url: str
    qdrant_api_key: str = field(repr=False)
    qdrant_container: str
    collection_prefix: str
    dataset: str
    dense_model: str
    sparse_model: str
    device: str
    dense_dtype: str
    dense_batch_size: int
    sparse_batch_size: int
    upload_batch_size: int
    segments: int
    sample_size: int
    seed: int
    log_level: str
    ir_datasets_home: str
    run_tag: str
    doc_limit: int
    chunk_size: int
    candidates: int
    rank_depth: int
    oversampling: float
    oversampling_sweep: str
    sparse_caps: str
    repeats: int
    cold_trials: int
    bootstrap_samples: int
    sanity_ndcg: float
    sanity_tolerance: float
    long_doc_tokens: int
    dense_context_tokens: int

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        missing = [n.upper() for n in cls.__dataclass_fields__ if not os.getenv(n.upper())]
        if missing:
            raise SystemExit(f"Missing in .env: {', '.join(missing)} (see .env.example)")
        os.environ["IR_DATASETS_HOME"] = str(ROOT / os.environ["IR_DATASETS_HOME"])
        return cls(**{n: f.type(os.environ[n.upper()]) for n, f in cls.__dataclass_fields__.items()})

    @property
    def cache_dir(self) -> Path:
        return ROOT / "cache"

    @property
    def vector_dir(self) -> Path:
        return self.cache_dir / self.run_tag

    @property
    def collection(self) -> str:
        return f"{self.collection_prefix}{self.run_tag}"

    @property
    def results_dir(self) -> Path:
        return ROOT / "results" / ("" if self.run_tag == "main" else self.run_tag)

    @property
    def log_dir(self) -> Path:
        return ROOT / "logs"
