import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


class ResultWriter:
    """Saves a phase's numbers to results/<phase>/."""

    def __init__(self, folder: Path, phase: str):
        self.folder = folder / phase
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, data: dict) -> Path:
        path = self.folder / f"{name}.json"
        stamped = {"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **data}
        path.write_text(json.dumps(stamped, indent=2))
        log.info("saved %s", path)
        return path
