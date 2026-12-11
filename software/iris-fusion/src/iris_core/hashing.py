"""Hashing helpers (r3 §13.1, I01).

Raster hashes cover C-contiguous sample bytes only; shape, dtype and channel order are validated as separate record
fields, so a different PNG compression setting never changes a raster identity.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

_CHUNK = 4 * 1024 * 1024


def file_sha256(path: str | Path, cancel_check=None) -> str:
    """Incremental file hash; ``cancel_check`` (optional) is called between chunks and may raise to abort."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if cancel_check is not None:
                cancel_check()
            block = f.read(_CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def raster_sha256(array: np.ndarray) -> str:
    """SHA-256 of the C-contiguous sample bytes of a canonical raster."""
    if array.dtype.byteorder not in ("=", "|", "<"):
        raise ValueError("canonical rasters must be native little-endian")
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
