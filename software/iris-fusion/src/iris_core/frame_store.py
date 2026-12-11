"""Immutable canonical source frames (r3 §4.2 sample branch, §16.2, IRIS-004).

Frames are written once to application-owned scratch as ``.npy`` files and re-opened as read-only memory maps, so no
analysis step can modify a canonical sample in place. Slots are dense and assigned in ascending decoded ordinal before
any parallel work, which makes "earliest decoded ordinal" tie rules a simple slot comparison.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .hashing import raster_sha256
from .models import INVALID_SLOT


@dataclasses.dataclass(frozen=True)
class StoredFrame:
    slot: int
    ordinal: int
    time_ms: float | None
    raster_sha256: str
    path: Path


class FrameStoreError(RuntimeError):
    pass


class FrameStore:
    def __init__(self, root: str | Path, height: int, width: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.height, self.width = int(height), int(width)
        self._frames: list[StoredFrame] = []
        self._cache: dict[int, np.ndarray] = {}
        self._sealed = False

    @classmethod
    def build(cls, root: str | Path, frames: Iterable[tuple[int, np.ndarray, float | None]]) -> FrameStore:
        """Create a sealed store from (ordinal, gray uint8 HxW, time_ms) items; slots follow ascending ordinal."""
        items = sorted(frames, key=lambda t: t[0])
        if not items:
            raise FrameStoreError("a frame store needs at least one frame")
        ordinals = [o for o, _, _ in items]
        if len(set(ordinals)) != len(ordinals):
            raise FrameStoreError("duplicate decoded ordinals")
        h, w = items[0][1].shape
        store = cls(root, h, w)
        for ordinal, gray, t in items:
            store._add(ordinal, gray, t)
        store._sealed = True
        return store

    @classmethod
    def build_streaming(cls, root: str | Path, frames: Iterable[tuple[int, np.ndarray, float | None]]) -> FrameStore:
        """Like ``build`` for items that arrive in strictly ascending ordinal (decode order). Each frame is written
        as it arrives, so at most one decoded frame is held in memory (VG-6: 192 candidates at 4K are 1.5 GiB)."""
        store: FrameStore | None = None
        last = -1
        for ordinal, gray, t in frames:
            if ordinal <= last:
                raise FrameStoreError("streamed frames must arrive in strictly ascending decoded ordinal")
            last = ordinal
            if store is None:
                store = cls(root, *gray.shape)
            store._add(ordinal, gray, t)
        if store is None:
            raise FrameStoreError("a frame store needs at least one frame")
        store._sealed = True
        return store

    def _add(self, ordinal: int, gray: np.ndarray, time_ms: float | None) -> int:
        if self._sealed:
            raise FrameStoreError("store is sealed")
        if gray.dtype != np.uint8 or gray.shape != (self.height, self.width):
            raise FrameStoreError(f"frame {ordinal}: expected uint8 {(self.height, self.width)}, got {gray.dtype} {gray.shape}")
        slot = len(self._frames)
        if slot >= INVALID_SLOT:
            raise FrameStoreError("too many source slots")
        digest = raster_sha256(gray)
        path = self.root / f"slot_{slot:05d}_ordinal_{ordinal:08d}.npy"
        np.save(path, np.ascontiguousarray(gray), allow_pickle=False)
        self._frames.append(StoredFrame(slot, int(ordinal), time_ms, digest, path))
        return slot

    # -- read access -----------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._frames)

    @property
    def records(self) -> tuple[StoredFrame, ...]:
        return tuple(self._frames)

    def ordinal(self, slot: int) -> int:
        return self._frames[slot].ordinal

    def slot_for_ordinal(self, ordinal: int) -> int:
        for f in self._frames:
            if f.ordinal == ordinal:
                return f.slot
        raise KeyError(ordinal)

    def frame(self, slot: int) -> np.ndarray:
        """Read-only memory map of the canonical raster for ``slot``."""
        arr = self._cache.get(slot)
        if arr is None:
            arr = np.load(self._frames[slot].path, mmap_mode="r", allow_pickle=False)
            if arr.dtype != np.uint8 or arr.shape != (self.height, self.width):
                raise FrameStoreError(f"slot {slot} file has unexpected dtype/shape {arr.dtype} {arr.shape}")
            self._cache[slot] = arr
        return arr

    def verify_hashes(self) -> list[int]:
        """Slots whose stored raster no longer matches its recorded hash (should always be empty)."""
        return [f.slot for f in self._frames if raster_sha256(np.asarray(self.frame(f.slot))) != f.raster_sha256]

    def close(self) -> None:
        self._cache.clear()
