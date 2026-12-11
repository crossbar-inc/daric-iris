"""Micro-benchmarks of the engine's hot operations (IRIS-037, plan P0.3). They predict each optimization's saving
before it is built and measure it after.

Usage:
  uv run python tools/perf_micro.py <run_package> --out FILE [--quick]

The frames come from the package's ``sources/selected`` (at least six); real packages are private, so the report holds
timings, sizes and counts only. Times are medians of repeated calls after one warm-up call, on this process's OpenCV
settings (``runtime.configure()``). Sections:
  full_frame  spectrum sets, correlations (E1 + E0, E1, E2), whole estimates, ECC, 4K peak analysis
  patch       band map, float16 patch conversion, 256 px spectrum / correlation / peak analysis, one edge
  scaling     edges on 1-8 threads and on warm worker processes (frames and band maps memory-mapped from scratch);
              process results are checked to equal the in-process ones field by field
  png         encode (levels 6, 3, 1) and decode of one frame, file sizes, parallel encoding of all selected frames
  quality     one ``frame_features`` call
  memory      extra working set of one operation, each measured in a fresh process (sampled every 2 ms), and the
              private memory of a worker process after validating edges
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from iris_core import runtime  # noqa: E402
from iris_core.evidence import portable_path, source_state  # noqa: E402
from iris_core.imageio import encode_png, read_png  # noqa: E402

PATCH = 256


def load_frames(pkg: Path, n: int = 0) -> list[np.ndarray]:
    paths = sorted(glob.glob(str(pkg / "sources" / "selected" / "*.png")))
    if len(paths) < 6:
        raise SystemExit(f"{pkg} has {len(paths)} selected frames; at least six are needed")
    return [read_png(p) for p in (paths[:n] if n else paths)]


def timed(fn, reps: int) -> float:
    fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return round(statistics.median(out) * 1000, 3)  # ms


def full_frame(f0: np.ndarray, f1: np.ndarray, reps: int) -> dict:
    import cv2

    from iris_core.registration import _correlate_spectra, _peak_analysis, _side, estimate_translation, matched_band, overlap_crops

    rc, sc, win = overlap_crops(f0, f1, (0, 0), 16, 4096)
    band = matched_band((0.01, 0.25), 1.0, 4.0)
    sa, sb = _side(rc, (1.0, 4.0), True), _side(sc, (1.0, 4.0), True)
    surf = np.fft.fftshift(cv2.idft(cv2.mulSpectrums(sb[0], sa[0], 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE))
    r = {"window": list(win), "spectrum_set_mib": round(sum(x.nbytes for x in sa) / 2**20, 1),
         "side_native_and_half_ms": timed(lambda: _side(rc, (1.0, 4.0), True), reps),
         "side_native_only_ms": timed(lambda: _side(rc, (1.0, 4.0), False), reps),
         "correlate_e1_e0_ms": timed(lambda: _correlate_spectra(sa[0], sb[0], band, True), reps),
         "correlate_e1_ms": timed(lambda: _correlate_spectra(sa[0], sb[0], band, False), reps),
         "correlate_e2_half_ms": timed(lambda: _correlate_spectra(sa[2], sb[2], band, False), reps),
         "peak_analysis_ms": timed(lambda: _peak_analysis(surf), reps),
         "estimate_full_ensemble_ms": timed(lambda: estimate_translation(f0, f1), reps),
         "estimate_without_ecc_ms": timed(lambda: estimate_translation(f0, f1, run_ecc=False), reps),
         "estimate_pair_e1_ms": timed(lambda: estimate_translation(f0, f1, run_ecc=False, ensemble=False), reps)}
    r["ecc_ms"] = round(r["estimate_full_ensemble_ms"] - r["estimate_without_ecc_ms"], 3)
    return r


def patch_level(f0: np.ndarray, f1: np.ndarray, reps: int) -> dict:
    import cv2

    from iris_core.registration import _correlate_spectra, _peak_analysis, _spectrum, matched_band
    from iris_core.validation import fine_band, validate_edge

    band = matched_band((0.01, 0.25), 1.0, 4.0)
    ba, bb = fine_band(f0), fine_band(f1)
    y, x = f0.shape[0] // 2 - PATCH // 2, f0.shape[1] // 2 - PATCH // 2
    a16 = ba[y:y + PATCH, x:x + PATCH]
    a1, b1 = a16.astype(np.float32), bb[y:y + PATCH, x:x + PATCH].astype(np.float32)
    s1, s2 = _spectrum(a1), _spectrum(b1)
    surf = np.fft.fftshift(cv2.idft(cv2.mulSpectrums(s2, s1, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE))
    many = reps * 200
    return {"band_map_ms": timed(lambda: fine_band(f0), reps),
            "patch_float16_to_float32_ms": timed(lambda: a16.astype(np.float32), many),
            "patch_spectrum_ms": timed(lambda: _spectrum(a1), many),
            "patch_correlate_ms": timed(lambda: _correlate_spectra(s1, s2, band, False), many),
            "patch_peak_analysis_ms": timed(lambda: _peak_analysis(surf), many),
            "edge_ms": timed(lambda: validate_edge(f0, f1, 0, 1, (0.0, 0.0), None, None, band_a=ba, band_b=bb), reps)}


# -- scaling ---------------------------------------------------------------------------------------------------------
_FR: dict = {}
_BD: dict = {}


def _init(paths: list[str], bpaths: list[str]) -> None:
    import cv2

    runtime.configure()
    cv2.setNumThreads(1)
    for i, (p, b) in enumerate(zip(paths, bpaths, strict=True)):
        _FR[i], _BD[i] = np.load(p, mmap_mode="r"), np.load(b, mmap_mode="r")


def _edge(job: tuple[int, int]):
    from iris_core.validation import validate_edge

    a, b = job
    return validate_edge(_FR[a], _FR[b], a, b, (0.0, 0.0), None, None, band_a=_BD[a], band_b=_BD[b])


def _warm(i: int) -> int:
    _edge((0, 1))
    return i


def _private_mib(_: int = 0) -> float:
    import psutil

    m = psutil.Process().memory_full_info()
    return round(m.uss / 2**20, 1)


def _edges_then_memory(n: int) -> float:
    for k in range(n):
        _edge((k % 6, (k + 1) % 6))
    return _private_mib()


def scaling(frames: list[np.ndarray], n_edges: int, scratch: Path) -> dict:
    from iris_core.validation import fine_band, validate_edge

    six = frames[:6]
    paths, bpaths = [], []
    for i, f in enumerate(six):
        paths.append(str(scratch / f"f{i}.npy"))
        bpaths.append(str(scratch / f"b{i}.npy"))
        np.save(paths[-1], f)
        np.save(bpaths[-1], fine_band(f))
    fr = {i: np.load(p, mmap_mode="r") for i, p in enumerate(paths)}
    bd = {i: np.load(p) for i, p in enumerate(bpaths)}
    jobs = [(a, b) for a in range(6) for b in range(6) if a != b][:n_edges]

    def run(j):
        return validate_edge(fr[j[0]], fr[j[1]], j[0], j[1], (0.0, 0.0), None, None, band_a=bd[j[0]], band_b=bd[j[1]])

    t = time.perf_counter()
    ref = [run(j) for j in jobs]
    serial = time.perf_counter() - t
    out: dict = {"edges": len(jobs), "serial_s": round(serial, 2), "threads": {}, "processes": {}}
    for n in (2, 4, 8):
        with ThreadPoolExecutor(n) as ex:
            t = time.perf_counter()
            list(ex.map(run, jobs))
            dt = time.perf_counter() - t
        out["threads"][str(n)] = {"s": round(dt, 2), "speed_up": round(serial / dt, 2)}
    for n in (4, 6):
        t = time.perf_counter()
        with ProcessPoolExecutor(n, initializer=_init, initargs=(paths, bpaths)) as ex:
            list(ex.map(_warm, range(n)))
            t1 = time.perf_counter()
            res = list(ex.map(_edge, jobs))
            dt = time.perf_counter() - t1
            if n == 4:
                out["worker_private_mib_after_edges"] = ex.submit(_edges_then_memory, 6).result()
        same = all(dataclasses.asdict(x) == dataclasses.asdict(y) for x, y in zip(res, ref, strict=True))
        out["processes"][str(n)] = {"start_and_warm_s": round(t1 - t, 2), "s": round(dt, 2),
                                    "speed_up": round(serial / dt, 2), "identical_results": same}
    fr.clear()  # release the memory maps before the scratch folder is removed
    bd.clear()
    return out


def png(frames: list[np.ndarray], reps: int) -> dict:
    import cv2

    f = frames[0]
    data = encode_png(f, 6)
    r = {"decode_ms": timed(lambda: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), reps)}
    for lvl in (6, 3, 1):
        r[f"encode_level{lvl}_ms"] = timed(lambda lvl=lvl: encode_png(f, lvl), reps)
        r[f"bytes_level{lvl}_mean"] = int(statistics.fmean(len(encode_png(x, lvl)) for x in frames[:4]))
    for n in (1, 4, 8):
        with ThreadPoolExecutor(n) as ex:
            t = time.perf_counter()
            list(ex.map(encode_png, frames))
            r[f"encode_all_{len(frames)}_frames_{n}_threads_s"] = round(time.perf_counter() - t, 2)
    return r


def _quality_args(f: np.ndarray):
    from iris_core.models import OutputGeometry
    from iris_core.quality import CellGrid

    h, w = f.shape
    geom = OutputGeometry(64, 64, w - 128, h - 128)  # a large output field, inside the raster
    return CellGrid(geom, 32), (128, 384)


def quality(f: np.ndarray, reps: int) -> dict:
    from iris_core.quality import frame_features

    grid, ctx = _quality_args(f)
    return {"frame_features_ms": timed(lambda: frame_features(f, grid, 0, 0, None, 2, 253, ctx), reps),
            "output_mpx": round(grid.geometry.width * grid.geometry.height / 1e6, 2)}


# -- memory probes (each in a fresh process) ---------------------------------------------------------------------------
def _probe(op: str, pkg: Path) -> dict:
    import gc

    import psutil

    runtime.configure()
    f0, f1 = load_frames(pkg, 2)
    from iris_core.quality import frame_features
    from iris_core.registration import estimate_translation

    grid, ctx = _quality_args(f0)
    ops = {"estimate_full_ensemble": lambda: estimate_translation(f0, f1),
           "estimate_pair_e1": lambda: estimate_translation(f0, f1, run_ecc=False, ensemble=False),
           "frame_features": lambda: frame_features(f0, grid, 0, 0, None, 2, 253, ctx)}
    gc.collect()
    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    ops[op]()
    stop.set()
    th.join()
    px = f0.shape[0] * f0.shape[1]
    return {"extra_mib": round((peak[0] - base) / 2**20, 1), "bytes_per_frame_pixel": round((peak[0] - base) / px, 1)}


def memory(pkg: Path) -> dict:
    out = {}
    for op in ("estimate_full_ensemble", "estimate_pair_e1", "frame_features"):
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_probe", op, str(pkg)], capture_output=True,
                           text=True, cwd=ROOT)
        out[op] = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr.strip()[-300:]}
    return out


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_probe":
        print(json.dumps(_probe(sys.argv[2], Path(sys.argv[3]))))
        return 0
    ap = argparse.ArgumentParser(description="Engine micro-benchmarks (IRIS-037)")
    ap.add_argument("package", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="fewer repetitions (a smoke run, not evidence)")
    a = ap.parse_args()
    runtime.configure()
    reps = 1 if a.quick else 5
    frames = load_frames(a.package)
    rep: dict = {"tool": "tools/perf_micro.py", "task": "IRIS-037", "source_state": source_state(),
                 "runtime": runtime.describe(), "package": portable_path(a.package), "frame_shape": list(frames[0].shape),
                 "selected_frames": len(frames), "repetitions": reps}
    t = time.perf_counter()
    rep["full_frame"] = full_frame(frames[0], frames[1], reps)
    rep["patch"] = patch_level(frames[0], frames[1], reps)
    with tempfile.TemporaryDirectory(prefix="iris-perf-micro-", ignore_cleanup_errors=True) as tmp:
        rep["scaling"] = scaling(frames, 12 if a.quick else 30, Path(tmp))
    rep["png"] = png(frames, reps)
    rep["quality"] = quality(frames[0], reps)
    rep["memory"] = memory(a.package)
    rep["elapsed_s"] = round(time.perf_counter() - t, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ("full_frame", "patch", "scaling", "png", "quality", "memory")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
