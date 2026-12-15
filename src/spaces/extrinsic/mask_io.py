"""Reading SAM3 mask PNGs — parallel, because the cost is per-file latency.

An episode has a few hundred single-channel PNGs of a few KB each. On local disk
reading them serially costs ~0.3 s and nothing here matters. On a network mount it
is ~40-50 ms *per file* of round-trip latency, so the same read costs 15 s and
dominates the extrinsic stage: measured ``decide=16.0s`` on a network-mounted
dataset versus ``1.1s`` on local disk for identical work.

That cost is latency, not bandwidth or CPU, so it collapses under concurrency.
``cv2.imread`` also releases the GIL while decoding, so threads help twice.
"""

from __future__ import annotations

import glob
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_PathLike = str | os.PathLike

# Enough to hide network latency without thrashing a local disk; a few dozen
# outstanding reads is where latency-bound throughput flattens out. Override with
# SPACES_MASK_READ_WORKERS (1 = serial, for debugging).
DEFAULT_WORKERS = 32


def _workers(n_files: int, workers: int | None = None) -> int:
    if workers is None:
        env = os.environ.get("SPACES_MASK_READ_WORKERS")
        workers = int(env) if env and env.isdigit() else DEFAULT_WORKERS
    return max(1, min(int(workers), max(1, n_files)))


def mask_files(masks_dir: _PathLike) -> list[str]:
    """Sorted ``*.png`` under ``masks_dir`` (frame order)."""
    return sorted(glob.glob(str(Path(masks_dir) / "*.png")))


def read_masks(paths, workers: int | None = None) -> list[np.ndarray]:
    """Read PNGs to binary ``uint8`` masks, in the order given, concurrently.

    Files that fail to decode are dropped, matching the previous serial behaviour.
    """
    import cv2

    paths = list(paths)
    if not paths:
        return []
    n = _workers(len(paths), workers)

    def one(p):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return None if m is None else (m > 127).astype(np.uint8)

    if n == 1:
        return [m for m in (one(p) for p in paths) if m is not None]
    with ThreadPoolExecutor(n) as ex:
        return [m for m in ex.map(one, paths) if m is not None]


def read_mask_dir(masks_dir: _PathLike, workers: int | None = None) -> list[np.ndarray]:
    """Read every mask in a directory, in frame order, concurrently."""
    return read_masks(mask_files(masks_dir), workers=workers)
