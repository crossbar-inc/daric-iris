"""Patch validation in worker processes (IRIS-037 P1.2; plan F3).

Patch validation is many small NumPy and OpenCV calls, so threads are held back by Python's global interpreter lock;
separate processes are not. ``validate_graph`` keeps its threads, its order and its bookkeeping: each thread hands the
patch work of one edge to this pool and waits for the result. An edge's result depends only on its two frames, their
band maps, the window estimate, the noise values and the parameters, so it is the same in any process (bitwise:
``runtime`` records that every operation used is independent of thread count and buffer alignment).

The workers read the frames from the frame store's ``.npy`` files and the band maps from files the parent writes once
(``BandCache`` spill), both memory-mapped and read-only, so nothing large is copied between processes. Workers never
write to standard output (the worker's event channel to the GUI). If the pool cannot start, the caller validates on
threads, as before, and records why.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

EDGE_WORKER_BYTES = 80 * 2**20  # private memory of one worker after validating 4K edges (62 MiB measured, with margin)
# One BLAS/OpenMP thread in the workers: patch validation uses no BLAS, and otherwise OpenBLAS commits a buffer per core
# in every worker (252 MiB each on 8 cores). Set only while the workers are created, so no other process inherits it.
WORKER_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

_frames: dict[int, str] = {}
_open: dict[str, np.ndarray] = {}


def _init(frame_paths: dict[int, str]) -> None:
    """Worker start: the engine's numerical settings with one OpenCV thread (the processes are the parallelism), and no
    output on the parent's standard output."""
    import cv2

    from . import runtime

    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - for the life of the worker
    runtime.configure()
    cv2.setNumThreads(1)
    _frames.update(frame_paths)


def _map(path: str) -> np.ndarray:
    arr = _open.get(path)
    if arr is None:
        arr = _open[path] = np.load(path, mmap_mode="r", allow_pickle=False)
    return arr


def _ping() -> int:
    import time

    time.sleep(0.2)  # busy for a moment, so that every warm-up task starts its own worker
    return os.getpid()


def _validate(a: int, b: int, t_ab, noise_a, noise_b, params, band_a: str, band_b: str):
    from .validation import validate_edge

    return validate_edge(_map(_frames[a]), _map(_frames[b]), a, b, t_ab, noise_a, noise_b, params,
                         _map(band_a), _map(band_b))


class EdgePool:
    """A pool of warm worker processes for ``validate_edge``. Start it early (the warm-up then overlaps other work);
    close it before the scratch folder is removed (Windows cannot delete files that are still mapped)."""

    def __init__(self, frame_paths: dict[int, str | Path], processes: int):
        self.processes = int(processes)
        self._paths = {int(k): str(v) for k, v in frame_paths.items()}
        self.broken: str | None = None  # why the workers stopped being used, if they did
        self._pool = ProcessPoolExecutor(max_workers=self.processes, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_init, initargs=(self._paths,))
        saved = {k: os.environ.get(k) for k in WORKER_ENV}
        os.environ.update(WORKER_ENV)
        try:  # the workers start now (one per warm-up task), with WORKER_ENV in their environment
            self._warm = [self._pool.submit(_ping) for _ in range(self.processes)]
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def ready(self, timeout: float | None = None) -> list[int]:
        """Wait until the workers run; their process ids (raises if a worker cannot start)."""
        return [f.result(timeout=timeout) for f in self._warm]

    def validate(self, a: int, b: int, t_ab, noise_a, noise_b, params, band_a: str | Path, band_b: str | Path):
        """``validate_edge`` of one edge in a worker; if the workers cannot run (a worker failed to start or died),
        the same function runs here instead, on the same files, and ``broken`` says why."""
        if self.broken is None:
            try:
                fut: Future = self._pool.submit(_validate, a, b, tuple(t_ab), noise_a, noise_b, params, str(band_a),
                                                str(band_b))
                return fut.result()
            except BrokenProcessPool as exc:
                self.broken = f"{type(exc).__name__}: {exc}"
        from .validation import validate_edge

        load = lambda path: np.load(path, mmap_mode="r", allow_pickle=False)  # noqa: E731
        return validate_edge(load(self._paths[a]), load(self._paths[b]), a, b, tuple(t_ab), noise_a, noise_b, params,
                             load(str(band_a)), load(str(band_b)))

    def close(self, cancel: bool = False) -> None:
        """Stop the workers. ``cancel``: drop queued edges and end running ones at once (a cancelled run)."""
        procs = list(getattr(self._pool, "_processes", {}).values())
        self._pool.shutdown(wait=not cancel, cancel_futures=True)
        if cancel:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5)
