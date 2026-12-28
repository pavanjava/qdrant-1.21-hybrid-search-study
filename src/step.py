import logging
import time

from src.errors import ExperimentError

log = logging.getLogger(__name__)


class Step:
    """Logs the start, progress, duration and failure of one unit of work."""

    def __init__(self, phase: str, name: str, **details):
        self.phase, self.name, self.details = phase, name, details
        self.seconds = 0.0

    def __enter__(self) -> "Step":
        extra = " ".join(f"{k}={v}" for k, v in self.details.items())
        log.info("[%s] START %s %s", self.phase, self.name, extra)
        self.started = self.logged = time.perf_counter()
        return self

    def progress(self, done: int, total: int, every: float = 10.0) -> None:
        now = time.perf_counter()
        if done < total and now - self.logged < every:
            return
        self.logged = now
        elapsed = now - self.started
        rate = done / elapsed if elapsed else 0.0
        log.info("[%s]   %s %d/%d (%.1f%%) %.1f/s elapsed=%.0fs",
                 self.phase, self.name, done, total, 100 * done / total, rate, elapsed)

    def __exit__(self, kind, error, trace) -> bool:
        self.seconds = time.perf_counter() - self.started
        if error is None:
            log.info("[%s] DONE  %s in %.2fs", self.phase, self.name, self.seconds)
            return False
        log.error("[%s] FAIL  %s after %.2fs: %r", self.phase, self.name, self.seconds, error)
        if isinstance(error, ExperimentError) or not isinstance(error, Exception):
            return False
        raise ExperimentError(self.phase, self.name, f"{type(error).__name__}: {error}") from error
