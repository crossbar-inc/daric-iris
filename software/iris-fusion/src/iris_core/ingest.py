"""Input indexing: decode pass 1 (compact metrics), candidate pass 2 (canonical frames) (r3 §7; I01; IRIS-003/009).

Pass 1 decodes EVERY presented frame sequentially. It keeps only compact per-frame records: canonical hash,
timestamp, digital-level occupancy, a small appearance descriptor and coarse structure cells, so memory stays bounded
for long recordings. Pass 2 decodes again and stores full canonical frames only for retained candidates; each must
reproduce its pass-1 hash, otherwise the run is invalid (r3 §7.2).
"""

from __future__ import annotations

import dataclasses
import math
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np

from .analysis import acquisition_measures, dog, make_proxy, noise_proxy, to_float
from .decoders import UnsupportedInputError, make_decoder
from .frame_store import FrameStore, FrameStoreError
from .hashing import file_sha256, raster_sha256
from .image_inputs import ImageSetDecoder, PinnedImages

CELLS = 8  # coarse structure grid for screening/reservoir (CELLS x CELLS over the frame)
PASS1_WORKERS = 4  # threads for per-frame pass-1 metrics (decode stays sequential)


@dataclasses.dataclass
class FrameIndexEntry:
    ordinal: int
    time_ms: float | None
    raster_sha256: str
    mean: float
    low_frac: float               # fraction of samples <= low digital level
    high_frac: float              # fraction of samples >= high digital level
    p01: float
    p99: float
    structure_cells: np.ndarray   # (CELLS, CELLS) robust DoG(1,4) spread at proxy scale
    descriptor: np.ndarray        # small normalised DoG thumbnail for appearance similarity
    illumination: np.ndarray      # (4, 4) low-frequency brightness profile
    noise_proxy: float | None
    channel_spread: int
    duplicate_of: int | None = None   # exact canonical duplicate of an earlier ordinal
    block_cells: np.ndarray | None = None  # (CELLS, CELLS) coded-block-grid dominance; structure_cells is discounted by it
    focus: float | None = None        # report-only acquisition checks (analysis.acquisition_measures; r3 §2.1)
    coarse_dn: float = 0.0
    comb: float | None = None
    comb_level_dn: float = 0.0


@dataclasses.dataclass
class VideoIndex:
    path: str | PinnedImages
    input_sha256: str
    input_size: int
    decoder: dict
    width: int
    height: int
    entries: list[FrameIndexEntry]
    report: dict

    def by_ordinal(self) -> dict[int, FrameIndexEntry]:
        return {e.ordinal: e for e in self.entries}


def grid_dominance(gray: np.ndarray, period: int = 8, step: int = 4) -> np.ndarray:
    """(CELLS, CELLS) coded-block-grid dominance at native resolution (definition in quality.py, feature 'block').

    Horizontal differences use every ``step``-th row and vertical differences every ``step``-th column (cost bound
    for pass 1 over long recordings). Values are in [0, 1]; flat cells give 0 (0.5 DN floor)."""
    g = gray.astype(np.int16)
    h, w = g.shape
    rb = [i * h // CELLS for i in range(CELLS)]
    cb = [j * w // CELLS for j in range(CELLS)]
    ex = np.abs(np.diff(g[::step], axis=1)).astype(np.float32)
    on_x = ((np.arange(w - 1) % period) == period - 1).astype(np.float32)
    rs = np.searchsorted(np.arange(0, h, step), rb)
    nr = np.diff(np.append(rs, ex.shape[0])).astype(np.float32)[:, None]
    gx = np.add.reduceat(np.add.reduceat(ex * on_x, rs, axis=0), cb, axis=1)
    ox = np.add.reduceat(np.add.reduceat(ex * (1 - on_x), rs, axis=0), cb, axis=1)
    ngx, nox = nr * np.add.reduceat(on_x, cb)[None, :], nr * np.add.reduceat(1 - on_x, cb)[None, :]
    ey = np.abs(np.diff(g[:, ::step], axis=0)).astype(np.float32)
    on_y = ((np.arange(h - 1) % period) == period - 1).astype(np.float32)[:, None]
    cs = np.searchsorted(np.arange(0, w, step), cb)
    nc = np.diff(np.append(cs, ey.shape[1])).astype(np.float32)[None, :]
    gy = np.add.reduceat(np.add.reduceat(ey * on_y, rb, axis=0), cs, axis=1)
    oy = np.add.reduceat(np.add.reduceat(ey * (1 - on_y), rb, axis=0), cs, axis=1)
    ngy, noy = np.add.reduceat(on_y[:, 0], rb)[:, None] * nc, np.add.reduceat(1 - on_y[:, 0], rb)[:, None] * nc
    e_grid = (gx + gy) / np.maximum(ngx + ngy, 1.0)
    e_off = (ox + oy) / np.maximum(nox + noy, 1.0)
    return np.clip((e_grid - e_off) / (e_grid + e_off + 0.5), 0.0, 1.0).astype(np.float32)


def _frame_metrics(gray: np.ndarray, low: int, high: int, proxy_long_edge: int) -> dict:
    sub = gray[::4, ::4]
    prox = make_proxy(gray, proxy_long_edge)
    band = dog(prox.image, 1.0, 4.0)
    h, w = band.shape
    cells = np.zeros((CELLS, CELLS), np.float32)
    for i in range(CELLS):
        for j in range(CELLS):
            blk = band[i * h // CELLS:(i + 1) * h // CELLS, j * w // CELLS:(j + 1) * w // CELLS]
            cells[i, j] = float(np.mean(np.abs(blk - blk.mean())) * 1.2533) if blk.size else 0.0
    block = grid_dominance(gray)
    cells *= 1.0 - block  # block-grid energy is not structure (r3 §7.4, T46)
    thumb = cv2.resize(band, (96, max(1, int(round(96 * h / w)))), interpolation=cv2.INTER_AREA)
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-9)
    illum = cv2.resize(prox.image, (4, 4), interpolation=cv2.INTER_AREA)
    return dict(mean=float(gray.mean()), low_frac=float(np.mean(sub <= low)), high_frac=float(np.mean(sub >= high)),
                p01=float(np.percentile(sub, 1)), p99=float(np.percentile(sub, 99)), structure_cells=cells,
                descriptor=thumb.astype(np.float32), illumination=illum.astype(np.float32),
                noise_proxy=noise_proxy(prox.image), block_cells=block, **acquisition_measures(gray))


def index_video(path: str | Path | PinnedImages, config: dict, progress=None, cancel_check=None,
                expected_sha256: str | None = None, on_open=None) -> VideoIndex:
    """Pass 1 over every presented frame (r3 §6.2 'screen every decoded frame'). ``expected_sha256`` (a rerun of a
    published package) refuses a different file before anything is decoded. ``on_open(info)`` receives the decoder's
    stream facts (frame size, reported frame count) as soon as the file is open, for whole-run progress."""
    ip, an = config["input_policy"], config["analysis"]
    images = isinstance(path, PinnedImages)
    if not images and not Path(path).is_file():  # before any read, so a missing input is explained, not an internal error
        raise UnsupportedInputError("not_found", f"input file does not exist: {path}")
    size = path.size if images else Path(path).stat().st_size
    h0 = path.sha256 if images else file_sha256(path, cancel_check)
    if expected_sha256 is not None and h0 != expected_sha256:
        name = "This image collection" if images else Path(path).name
        kind = "collection" if images else "recording"
        raise UnsupportedInputError("input_mismatch", f"{name} is not the {kind} this rerun refers to: its "
                                    f"SHA-256 differs from the recorded input hash. Select the original {kind}.")
    entries: list[FrameIndexEntry] = []
    seen: dict[str, int] = {}
    dec = (ImageSetDecoder(path) if images else
           make_decoder(path, ip["decoder_backend"], tuple(ip["allowed_codec_pixel_formats"]), tuple(ip["allowed_codecs"])))
    with dec:
        info = dec.info
        if on_open is not None:
            on_open(info)
        if images and min(info.width, info.height) < CELLS * 4:
            raise UnsupportedInputError("insufficient_dimensions", "These images are too small for the fusion analysis grid; "
                                        "each dimension must be at least 32 pixels. No images were resized.")
        if info.width * info.height > ip["max_frame_pixels"]:
            raise UnsupportedInputError("dimensions_exceed_limit", f"{info.width}x{info.height} exceeds this build's limit of "
                                        f"{ip['max_frame_pixels']:,} pixels per frame")
        # Decoding is sequential; per-frame metrics and hashing run in a small thread pool (OpenCV/NumPy release the
        # GIL). At most 2 x workers frames are in flight, and results are consumed in decode order (deterministic).
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        def work(gray):
            return _frame_metrics(gray, an["low_digital_level"], an["high_digital_level"], an["proxy_long_edge"]), raster_sha256(gray)

        def finish(item):
            ordinal, time_ms, spread, fut = item
            m, digest = fut.result()
            entries.append(FrameIndexEntry(ordinal, time_ms, digest, channel_spread=spread, duplicate_of=seen.get(digest), **m))
            seen.setdefault(digest, ordinal)
            if progress:
                progress("indexing", len(entries), info.reported_frame_count)

        workers = PASS1_WORKERS
        pending: deque = deque()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fr in dec.frames(cancel_check):
                pending.append((fr.ordinal, fr.time_ms, fr.max_channel_spread, pool.submit(work, fr.gray)))
                while len(pending) > 2 * workers:
                    finish(pending.popleft())
            while pending:
                finish(pending.popleft())
    if not entries:
        raise UnsupportedInputError("no_frames", "no decodable frames were found")
    times = [e.time_ms for e in entries if e.time_ms is not None]
    intervals = np.diff(times) if len(times) > 1 else np.array([])
    report = {
        "decoder": dataclasses.asdict(info),
        "reported_frame_count": info.reported_frame_count,
        "presented_frames": len(entries),
        "count_note": None if info.reported_frame_count in (None, len(entries)) else
        "reported and presented counts differ; container samples outside the presentation timeline (e.g. edit-list "
        "discards) are not presented frames, and no frame was invented or duplicated",
        "timestamp_source": "image_order" if images else "opencv_pos_msec" if info.backend == "opencv_ffmpeg" else "pyav_pts",
        "first_time_ms": times[0] if times else None,
        "last_time_ms": times[-1] if times else None,
        "median_interval_ms": float(np.median(intervals)) if intervals.size else None,
        "repeated_timestamps": int(np.sum(intervals == 0)) if intervals.size else 0,
        "exact_duplicate_frames": sum(e.duplicate_of is not None for e in entries),
        "neutral_chroma_all_frames": all(e.channel_spread <= 8 for e in entries),
        "container_duration_ms": info.container_duration_ms,
    }
    if info.container_duration_ms and times and report["median_interval_ms"]:
        shortfall = info.container_duration_ms - (times[-1] + report["median_interval_ms"])
        report["possible_truncation"] = bool(shortfall > 2 * report["median_interval_ms"])
    else:
        report["possible_truncation"] = None
    if images:
        path.check(cancel_check)
    return VideoIndex(path if images else str(path), h0, size, report["decoder"], info.width, info.height, entries, report)


NOISE_THREADS, NOISE_IN_FLIGHT = 2, 4  # pass-2 noise proxies off the decode thread (IRIS-037 P1.7)


def store_candidates(index: VideoIndex, ordinals: list[int], root: str | Path, config: dict,
                     progress=None, cancel_check=None) -> tuple[FrameStore, dict[int, float | None]]:
    """Pass 2: decode again and store the candidates' canonical frames; verify hash correspondence (r3 §7.2).
    Each frame's noise proxy is computed on a small pool while decoding continues, at most ``NOISE_IN_FLIGHT`` frames
    at a time; the values, and their order (decode order), are those of computing them in line."""
    ip = config["input_policy"]
    want = set(ordinals)
    expected = {e.ordinal: e for e in index.entries}
    pending: dict[int, Future] = {}  # decode order
    dec = (ImageSetDecoder(index.path) if isinstance(index.path, PinnedImages) else
           make_decoder(index.path, ip["decoder_backend"], tuple(ip["allowed_codec_pixel_formats"]), tuple(ip["allowed_codecs"])))
    pool = ThreadPoolExecutor(NOISE_THREADS, thread_name_prefix="iris-noise")

    def checked():  # candidates in decode order, each written to the store as it arrives
        for fr in dec.frames(cancel_check, wanted=want):
            exp = expected[fr.ordinal]
            if raster_sha256(fr.gray) != exp.raster_sha256 or (exp.time_ms is not None and fr.time_ms is not None
                                                               and not math.isclose(fr.time_ms, exp.time_ms, abs_tol=1e-6)):
                raise UnsupportedInputError("second_pass_mismatch",
                                            f"frame {fr.ordinal} decoded differently in the second pass; run invalidated")
            busy = [f for f in pending.values() if not f.done()]
            if len(busy) >= NOISE_IN_FLIGHT:  # bounds the frames held for the pool
                wait(busy, return_when=FIRST_COMPLETED)
            pending[fr.ordinal] = pool.submit(lambda g=fr.gray: noise_proxy(to_float(g)))
            yield fr.ordinal, fr.gray, fr.time_ms
            if progress:
                progress("caching candidate frames", len(pending), len(want))
            if len(pending) == len(want):
                return

    store = None
    try:
        if want:
            with dec:
                try:
                    store = FrameStore.build_streaming(root, checked())
                except FrameStoreError:
                    if pending:  # a store error after frames arrived is genuine; none arriving is reported below
                        raise
        noise: dict[int, float | None] = {o: f.result() for o, f in pending.items()}
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    missing = want - set(noise)
    if missing or store is None:
        raise UnsupportedInputError("second_pass_missing", f"frames {sorted(missing)[:10]} were not found in the second pass")
    if isinstance(index.path, PinnedImages):
        index.path.check(cancel_check)
    elif file_sha256(index.path, cancel_check) != index.input_sha256:
        raise UnsupportedInputError("input_changed", "the input file changed during the run (I01)")
    return store, noise
