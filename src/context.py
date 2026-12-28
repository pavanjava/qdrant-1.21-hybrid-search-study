from settings import Settings
from src.data_loader import DatasetLoader
from src.qdrant_store import QdrantStore
from src.resources import ResourceMonitor
from src.results import ResultWriter
from src.step import Step
from src.vector_cache import VectorCache


class Context:
    """What every phase needs, built once."""

    def __init__(self, settings: Settings, phase: str):
        self.settings, self.phase = settings, phase
        self.store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key, settings.collection_prefix)
        self.monitor = ResourceMonitor(settings.qdrant_container)
        self.cache = VectorCache(settings.vector_dir)
        self.writer = ResultWriter(settings.results_dir, phase)

    def step(self, name: str, **details) -> Step:
        return Step(self.phase, name, **details)

    def loader(self) -> DatasetLoader:
        return DatasetLoader(self.settings.dataset)
