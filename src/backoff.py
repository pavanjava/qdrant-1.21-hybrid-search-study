import logging

import torch

log = logging.getLogger(__name__)


class Backoff:
    """Retries an encode call with a smaller batch when the GPU runs out of memory."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size

    def run(self, encode):
        size = self.batch_size
        while True:
            try:
                return encode(size)
            except RuntimeError as error:
                if size == 1 or "memory" not in str(error).lower():
                    raise
                size //= 2
                torch.mps.empty_cache()
                log.warning("GPU out of memory, retrying with batch size %d", size)
