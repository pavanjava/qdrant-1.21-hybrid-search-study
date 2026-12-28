import logging
import time
from pathlib import Path


class LogSetup:
    """Console and file logging with the same detail."""

    @staticmethod
    def configure(log_dir: Path, name: str, level: str) -> Path:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(path)],
        )
        for ours in ("src", "main"):
            logging.getLogger(ours).setLevel(level)
        return path
