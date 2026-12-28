import logging
import resource
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)


class ResourceMonitor:
    """Disk and memory numbers, measured on the host and inside the Qdrant container."""

    STORAGE = "/qdrant/storage/collections"

    def __init__(self, container: str):
        self.container = container

    @staticmethod
    def folder_bytes(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())

    @staticmethod
    def peak_ram_bytes() -> int:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS

    def collection_files(self, collection: str) -> dict[str, tuple[int, int]]:
        """Each file as path -> (allocated bytes, apparent bytes)."""
        script = f"cd {self.STORAGE}/{collection} && find . -type f -exec stat -c '%b %B %s %n' {{}} +"
        files = {}
        for line in self._exec("sh", "-c", script).splitlines():
            blocks, block_size, size, path = line.split(" ", 3)
            files[path] = (int(blocks) * int(block_size), int(size))
        return files

    @staticmethod
    def components(files: dict[str, tuple[int, int]]) -> dict[str, int]:
        """Allocated bytes per collection component."""
        totals: dict[str, int] = {}
        for path, (allocated, _) in files.items():
            parts = path.removeprefix("./").split("/")
            if len(parts) > 3 and parts[1] == "segments":
                name = "dense_quantized" if parts[-1].startswith("quantized") or "quantized_data" in parts else parts[3]
                name = {"vector_storage-dense": "dense_originals"}.get(name, name)
            else:
                name = "wal" if "wal" in parts else "metadata"
            totals[name] = totals.get(name, 0) + allocated
        return dict(sorted(totals.items()))

    def container_ram_bytes(self) -> int:
        return int(self._exec("cat", "/sys/fs/cgroup/memory.current"))

    def disk_reads(self) -> tuple[int, int]:
        """(bytes read, read operations) by the container since it started."""
        totals = {"rbytes": 0, "rios": 0}
        for field in self._exec("cat", "/sys/fs/cgroup/io.stat").split():
            key, _, value = field.partition("=")
            if key in totals:
                totals[key] += int(value)
        return totals["rbytes"], totals["rios"]

    def wait_idle(self, quiet: float = 3.0, timeout: float = 120.0) -> None:
        """Wait until start-up loading stops reading from disk."""
        started, last = time.monotonic(), None
        while (now := self.disk_reads()[0]) != last:
            if time.monotonic() - started > timeout:
                log.warning("disk still busy after %.0fs; measuring anyway", timeout)
                return
            last = now
            time.sleep(quiet)

    def restart_cold(self) -> None:
        """Stop the container, drop the Linux VM page cache, start it again."""
        image = self._docker("inspect", "--format", "{{.Config.Image}}", self.container).strip()
        self._docker("stop", self.container)
        try:
            self._docker("run", "--rm", "--privileged", "--entrypoint", "sh", image,
                         "-c", "sync; echo 3 > /proc/sys/vm/drop_caches")
        finally:
            self._docker("start", self.container)

    def _exec(self, *command: str) -> str:
        return self._docker("exec", self.container, *command)

    def _docker(self, *args: str) -> str:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300)
        if done.returncode:
            raise RuntimeError(f"docker {args[0]} failed: {done.stderr.strip()}")
        return done.stdout
