"""Auto pipeline orchestration (r3 §6.1, §6.3, §17.3; IRIS-016/018).

decode/index -> screen -> scene -> reservoir -> cache candidates -> ROI -> reference trials (direct ensemble estimates
+ appearance validation graph) -> local quality -> complementary frame set -> best-region assignment ->
consensus -> verified package. No step uses the input's filename, hash or any fixed index/crop/mask (I11).
"""

from __future__ import annotations

import dataclasses
import math
import os
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import ALGORITHM_ID, __version__, runtime
from .analysis import make_proxy
from .composite import assign, expand_to_pixels, localized_alternatives
from .config import canonical_json, resolve_config
from .consensus import ConsensusEligibility, group_view_plan
from .diagnostics import alignment_maps, contact_sheet, readme, seam_records, source_region_map
from .edge_pool import EDGE_WORKER_BYTES, EdgePool
from .frame_store import FrameStore
from .ingest import CELLS, index_video, store_candidates
from .models import INVALID_SLOT, FrameRecord, GeometryStatus, OutputGeometry, TranslationRecord
from .package import remove_owned_folder
from .products import PrimaryDecisions, write_package
from .progress import RunProgress, reference_tick_weight, reference_units
from .quality import TEMPORAL_NOISE_FLOOR_DN, CellGrid, frame_features, quality_scores, repeat_support, temporal_noise
from .reference import broad_quality, choose, provisional_scores, run_trials, shortlist
from .registration import SpectraCache, coarse_shift_from_spectra, estimate_translation, proxy_spectrum
from .scene_roi import (
    acquisition_checks,
    appearance_groups,
    descriptor_similarity,
    nearest_representative,
    propose_roi,
    representatives,
    reservoir,
    scene_components,
    screen_frames,
)
from .selection import select_frames
from .validation import BandCache, ValidationParams


def _pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return False  # an earlier run in this process: its maps are released before sweeping
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def sweep_scratch(out_root: str | Path) -> list[str]:
    """Remove app-owned scratch and partial folders left by interrupted runs (r3 §17.3: no completed-looking partial
    runs, no runaway disk growth). Only folders carrying our marker are touched, never one whose owning process is
    still alive. Memory maps must already be released (Windows refuses to delete mapped files)."""
    import gc

    gc.collect()
    removed = []
    root = Path(out_root)
    if not root.is_dir():
        return removed
    for d in sorted(root.glob(".iris-scratch-*")) + sorted(root.glob(".partial-*")):
        marker = d / ".iris-run-marker"
        if not marker.is_file():
            continue
        text = marker.read_text(encoding="utf-8", errors="replace").strip()
        pid = int(text.split("pid=")[-1]) if "pid=" in text else None
        if pid is not None and _pid_alive(pid):
            continue
        if remove_owned_folder(d):
            removed.append(d.name)
    return removed


class ResourceProblem(Exception):
    """A safe, explained stop before anything is published (r3 §17; T30, T32): never a silent downscale."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind, self.message = kind, message


DISK_SAFETY = 1.25  # required free space = estimate x this factor
QUALITY_WORKERS = 8  # at most this many threads for per-frame quality features (memory plan may allow fewer;
                     # IRIS-039: 13 4K frames 4.8 s on 4 threads, 3.9 s on 8)
LIGHT_WORKERS = 4  # bounded native patch-validation threads; results merge in fixed order
EDGE_PROCESSES = 0  # IRIS-094 experiment: the native patch kernel releases the GIL; use bounded threads.
EDGE_POOL_MIN_PIXELS = 1_000_000  # below this, threads: a pool's 1-2 s start-up would cost more than it saves
MIN_ESTIMATES = 5  # the validation workers and the shared spectra never leave fewer estimates at once (IRIS-037; 4 measured no faster)
# Working-memory model (measured at 4K on the development host, VG-6; bytes per frame pixel unless stated):
ENGINE_BASELINE_BYTES = 512 * 2**20  # interpreter, libraries, frame index and small caches (absolute)
ESTIMATE_BYTES_PER_PIXEL = 40        # one running full-frame estimate (direct 35, E1-only pair 39)
QUALITY_BYTES_PER_PIXEL = 75         # one running frame_features call
SPECTRA_BYTES_PER_PIXEL = 11         # one finalist's cached reference spectra; at most two are alive
LIGHT_BYTES_PER_PIXEL = 3            # one patch-validation thread


@dataclasses.dataclass(frozen=True)
class MemoryPlan:
    cap: int               # working-memory budget (runtime.memory_cap)
    minimum: int           # below this the run is refused (frames are disk-backed, so they are not part of it)
    estimate_threads: int  # full-frame operations (estimates, band maps) allowed to run at once in the trials
    quality_threads: int   # frame_features calls allowed to run at once
    spectra_sets: int = 0  # frames whose spectra the trials share (IRIS-037 P1.1); 0: each finalist's own, as before

    def to_json(self) -> dict:
        return {"memory_cap_bytes": self.cap, "memory_minimum_bytes": self.minimum, "estimate_threads": self.estimate_threads,
                "quality_threads": self.quality_threads, "spectra_cache_sets": self.spectra_sets,
                "rule": "threads = (cap - baseline - resident candidate frames - stage caches) / per-operation memory, "
                        "clamped to [1, workers]; per-pixel costs measured at 4K"}


def plan_memory(width: int, height: int, resident_frames: int, workers: int, cap: int,
                edge_processes: int = 0, spectra_sets: int = 0) -> MemoryPlan:
    """Concurrency that keeps each stage within the working-memory cap (r3 §6.2, §17.1).

    Candidate frames are memory-mapped (disk-backed arrays). They count while resident, so they reduce parallelism, but
    the minimum assumes they can be paged: the baseline plus one operation of the most demanding stage. Worker processes
    for patch validation (``edge_processes``) count against the trials' concurrency; they are used only when the cap
    also holds them, so they never raise the minimum. So do ``spectra_sets`` shared spectrum sets (one per frame,
    IRIS-037 P1.1) in place of two finalists' sets."""
    px = width * height
    frames = resident_frames * px
    trial_caches = (BandCache.DEFAULT_MAX_RESIDENT * BandCache.BYTES_PER_PIXEL + 2 * SPECTRA_BYTES_PER_PIXEL
                    + LIGHT_WORKERS * LIGHT_BYTES_PER_PIXEL) * px
    heavy = _estimate_room(width, height, resident_frames, cap, edge_processes, spectra_sets) // (ESTIMATE_BYTES_PER_PIXEL * px)
    quality = (cap - ENGINE_BASELINE_BYTES - frames) // (QUALITY_BYTES_PER_PIXEL * px)
    minimum = ENGINE_BASELINE_BYTES + max(trial_caches + ESTIMATE_BYTES_PER_PIXEL * px, QUALITY_BYTES_PER_PIXEL * px)
    return MemoryPlan(int(cap), int(minimum), int(max(1, min(workers, heavy))),
                      int(max(1, min(QUALITY_WORKERS, workers, quality))), int(spectra_sets))


def quality_threads_for(plan: MemoryPlan, frame_px: int, resident_frames: int, out_px: int, workers: int) -> int:
    """frame_features works on the output raster, so its memory is per output pixel: once the region of interest is
    known, the quality step's threads are counted on it, not on the whole frame as in the plan made at the start
    (IRIS-039). The baseline and the resident candidate frames are deducted as there."""
    room = plan.cap - ENGINE_BASELINE_BYTES - resident_frames * frame_px
    return int(max(1, min(QUALITY_WORKERS, workers, room // (QUALITY_BYTES_PER_PIXEL * max(1, out_px)))))


def _estimate_room(width: int, height: int, resident_frames: int, cap: int, edge_processes: int = 0,
                   spectra_sets: int = 0) -> int:
    """Bytes of the cap left for the trials' full-frame operations: the cap less the baseline, the resident candidate
    frames, the trials' caches (band maps, two finalists' spectra, patch threads), the validation workers and the
    shared spectra beyond those two sets. Negative when they do not fit."""
    px = width * height
    trial_caches = (BandCache.DEFAULT_MAX_RESIDENT * BandCache.BYTES_PER_PIXEL + 2 * SPECTRA_BYTES_PER_PIXEL
                    + LIGHT_WORKERS * LIGHT_BYTES_PER_PIXEL) * px
    return int(cap - ENGINE_BASELINE_BYTES - resident_frames * px - trial_caches - edge_processes * EDGE_WORKER_BYTES
               - max(0, spectra_sets - 2) * SPECTRA_BYTES_PER_PIXEL * px)


def edge_processes_for(width: int, height: int, workers: int) -> int:
    """Worker processes for patch validation (IRIS-037 P1.2): none for small frames or a single worker."""
    n = min(EDGE_PROCESSES, workers, os.cpu_count() or 1)
    return n if width * height >= EDGE_POOL_MIN_PIXELS and n >= 2 else 0


def run_memory_plan(width: int, height: int, resident_frames: int, workers: int, cap: int) -> tuple[MemoryPlan, int]:
    """The memory plan a run applies and the worker processes for patch validation it uses (IRIS-037 P1.2, P1.1).
    The validation workers, then the shared spectra, use only memory beyond what keeps ``MIN_ESTIMATES`` estimates
    running at once (or the plain plan's own number, if lower), and only what the cap holds besides the minimum: they
    never make a run fail for memory, and on a small cap they shrink or are left out."""
    plain = plan_memory(width, height, resident_frames, workers, cap)
    need = min(MIN_ESTIMATES, plain.estimate_threads) * ESTIMATE_BYTES_PER_PIXEL * width * height

    def fits(n: int, k: int) -> bool:
        extra = n * EDGE_WORKER_BYTES + max(0, k - 2) * SPECTRA_BYTES_PER_PIXEL * width * height
        return _estimate_room(width, height, resident_frames, cap, n, k) >= need and cap >= plain.minimum + extra

    n = next((m for m in range(edge_processes_for(width, height, workers), 1, -1) if fits(m, 0)), 0)
    k = next((m for m in range(resident_frames, 2, -1) if fits(n, m)), 0)
    return plan_memory(width, height, resident_frames, workers, cap, n, spectra_sets=k), n


def estimate_run_bytes(width: int, height: int, candidates: int, selected_max: int, input_size: int) -> int:
    """Upper-bound estimate of the scratch + package bytes of one run (reported as an estimate, r3 §17.1)."""
    frame = width * height
    return int(candidates * frame          # candidate cache (.npy, uint8)
               + 2 * candidates * frame     # band maps for the validation workers (.npy, float16)
               + selected_max * frame       # selected canonical frames in the package (PNG, at most raw size)
               + 40 * frame                 # primary images, maps and diagnostics (generous)
               + 2 * frame                  # named Gentle/Medium processed PNG copies
               + input_size)                # embedded original


def resource_estimate(width: int, height: int, reported_frames: int | None, input_size: int, out_root: str | Path,
                      budget: str = "standard", workers: int = 8) -> dict:
    """The run panel's resource estimate before Analyze (r3 §15.1, §17.1).

    The disk model and memory plan the run applies after its first pass, evaluated with the most frames the budget can
    analyse in detail: an upper bound, since the run uses only the frames that pass screening. An estimate, not a
    promise: the run re-checks both with its actual candidates and the memory available at that time."""
    cfg = resolve_config({"budget": budget})
    bound = cfg["analysis"]["max_detailed_candidates"] + 1  # + a preferred reference outside the budget's candidates
    cand = bound if not reported_frames or reported_frames <= 0 else min(int(reported_frames), bound)
    need = int(DISK_SAFETY * estimate_run_bytes(width, height, cand, cfg["selection"]["max_selected_frames"], input_size))
    root = Path(out_root)
    existing = next((p for p in (root, *root.parents) if p.exists()), None)  # the folder may not exist yet
    free = shutil.disk_usage(existing).free if existing is not None else None
    mem = run_memory_plan(width, height, cand, workers, runtime.memory_cap())[0]
    max_px = int(cfg["input_policy"]["max_frame_pixels"])
    return {"budget": budget, "width": width, "height": height, "reported_frames": reported_frames,
            "detailed_candidates_max": cand, "disk_required_bytes": need, "disk_free_bytes": free,
            "disk_ok": free is None or need <= free, "disk_rule": f"run disk preflight with a {DISK_SAFETY:.2f}x margin",
            "memory": mem.to_json(), "memory_ok": mem.cap >= mem.minimum,
            "memory_cap_rule": f"min({runtime.MEMORY_CAP_MAX / 2**30:.0f} GiB, {runtime.MEMORY_CAP_FRACTION:.0%} of the "
                               "physical memory available now)",
            "frame_size_ok": width * height <= max_px, "max_frame_pixels": max_px,
            "basis": "upper bound before analysis: the run's disk preflight and memory plan with the most frames this "
                     "budget analyses in detail; both are re-checked after the first pass"}


def _check_writable(out_root: Path) -> None:
    try:
        out_root.mkdir(parents=True, exist_ok=True)
        probe = out_root / f".iris-write-probe-{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise ResourceProblem("output_not_writable", f"The output folder cannot be written: {exc.strerror or exc}. "
                              "Choose a folder you can write to; nothing was created.") from exc


class NeedsReview(Exception):
    def __init__(self, request: dict):
        super().__init__(request.get("message", "targeted review required"))
        self.request = request


@dataclasses.dataclass
class RunResult:
    path: Path | None
    verification: dict | None
    status: dict
    summary: dict
    timings: dict


def _best_screened(entries) -> int | None:
    """The frame with the most coarse structure: what an operator should inspect when too few frames are usable."""
    if not entries:
        return None
    return int(max(entries, key=lambda e: (float(np.median(e.structure_cells)), -e.ordinal)).ordinal)


def _validation_params(reg: dict) -> ValidationParams:
    return ValidationParams(patch=reg["validation_patch_px"], band=tuple(reg["crosspower_band_cycles_per_px"]),
                            patch_ambiguity_ratio=reg["patch_peak_ambiguity_ratio"], min_anchors=reg["min_validation_anchors"],
                            min_quadrants=reg["min_anchor_quadrants"], median_residual_limit=reg["initial_median_residual_limit_px"],
                            p90_residual_limit=reg["initial_p90_residual_limit_px"],
                            contradiction_residual=reg["local_contradiction_residual_px"],
                            loop_closure_limit=reg["loop_closure_limit_px"], max_path_edges=reg["validation_graph_max_path_edges"])


CONSTRAINT_KEYS = ("exclude", "roi", "roi_frame", "reference", "time_interval_ms")


class ConstraintError(ValueError):
    """An operator constraint that cannot be applied to this recording (e.g. an ROI outside the frame). The run stops
    with an explanation (failure kind ``bad_parameter``); nothing is published."""


def validate_user_constraints(uc) -> dict | None:
    """Operator constraints for a full Auto rerun (r3 §2.2, §2.4): excluded frames, ROI, preferred reference and a
    presentation-time interval.

    - ``exclude``: decoded frame ordinals left out of the analysis.
    - ``roi``: [x0, y0, x1, y1] (half-open, pixels) in the native raster of frame ``roi_frame`` when given, otherwise of
      the automatic ROI anchor. Frames of one scene agree within a few pixels; ``roi_frame`` makes the ROI exact.
    - ``reference``: preferred alignment reference (decoded ordinal). If it cannot be used, the run stops with a reason.
    - ``time_interval_ms``: [start, end] presentation times in milliseconds, inclusive; frames outside it, or without a
      presentation time, are left out before scene detection.

    Unknown keys and malformed values are refused, never ignored: a run recorded as `user_adjusted` must have applied
    what was asked. Values are checked, not rewritten."""
    if uc is None:
        return None
    if not isinstance(uc, dict):
        raise ValueError("user_constraints must be an object")
    unknown = sorted(set(uc) - set(CONSTRAINT_KEYS))
    if unknown:
        raise ValueError(f"unknown user_constraints keys {unknown}; allowed: {', '.join(CONSTRAINT_KEYS)}")

    def ordinal(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0

    if "exclude" in uc and not (isinstance(uc["exclude"], list) and all(ordinal(o) for o in uc["exclude"])):
        raise ValueError("user_constraints.exclude must be a list of decoded frame ordinals (integers >= 0)")
    if "roi" in uc:
        r = uc["roi"]
        if not (isinstance(r, (list, tuple)) and len(r) == 4 and all(ordinal(v) for v in r) and r[0] < r[2] and r[1] < r[3]):
            raise ValueError("user_constraints.roi must be [x0, y0, x1, y1] in pixels with 0 <= x0 < x1 and 0 <= y0 < y1")
    if "reference" in uc and not ordinal(uc["reference"]):
        raise ValueError("user_constraints.reference must be a decoded frame ordinal (integer >= 0)")
    if "roi_frame" in uc and ("roi" not in uc or not ordinal(uc["roi_frame"])):
        raise ValueError("user_constraints.roi_frame must be a decoded frame ordinal and needs user_constraints.roi")
    if "time_interval_ms" in uc:
        ti = uc["time_interval_ms"]
        if not (isinstance(ti, (list, tuple)) and len(ti) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in ti)
                and 0 <= ti[0] < ti[1]):
            raise ValueError("user_constraints.time_interval_ms must be [start, end] in milliseconds with 0 <= start < end")
    return uc


def run_auto(input_path: str | Path, out_root: str | Path, requested: dict | None = None, progress=None,
             cancel_check=None, workers: int = 8, user_constraints: dict | None = None,
             debug_dir: str | Path | None = None, expected_input_sha256: str | None = None,
             evaluation: bool = False, on_published=None) -> RunResult:
    """Input is a video path or a list/tuple of PNG paths (pinned in deterministic order at entry).
    ``on_published(result, processed_next)``: called once the package is published and verified, before its
    processed fusion is built (IRIS-039 P2.1: the primary images can be shown while the derivative views are made);
    ``processed_next`` says whether they will be."""
    from .image_inputs import PinnedImages

    if isinstance(input_path, (list, tuple)):
        input_path = PinnedImages.pin(input_path, cancel_check)
    if isinstance(input_path, PinnedImages) and (user_constraints or {}).get("time_interval_ms"):
        raise ConstraintError("Time intervals are unavailable for PNG collections. Select or exclude image numbers instead.")
    t0 = time.time()
    runtime.configure()
    validate_user_constraints(user_constraints)
    timings: dict[str, float] = {}
    cfg = resolve_config(requested, allow_evaluation=evaluation)  # evaluation: the r3 §19.3 ablation benchmark only
    # Whole-run progress (IRIS-035): each step is reported as it starts, with counts inside it; RunProgress weights the
    # steps by expected cost and adds the run's step number, overall fraction and elapsed time.
    tracker = RunProgress(progress, {"max_candidates": cfg["analysis"]["max_detailed_candidates"],
                                     "max_finalists": cfg["analysis"]["max_reference_finalists"],
                                     "max_selected": cfg["selection"]["max_selected_frames"],
                                     "neighbours": cfg["registration"]["validation_graph_neighbours"],
                                     "processed": bool(cfg["processing"]["processed_fusion_on_run"]
                                                       and cfg["processing"]["presets"])})
    out_root = Path(out_root)
    try:
        _check_writable(out_root)
    except ResourceProblem as rp:
        return RunResult(None, None, {"job_status": "failed", "source_verification": "not_run",
                                      "failure": {"kind": rp.kind, "message": rp.message}}, {}, {"total": 0.0})
    sweep_scratch(out_root)  # leftovers of interrupted earlier runs
    scratch = out_root / f".iris-scratch-{uuid.uuid4().hex[:8]}"
    scratch.mkdir()
    (scratch / ".iris-run-marker").write_text(f"scratch pid={os.getpid()}", encoding="utf-8")

    try:
        res = _run_auto_body(input_path, out_root, requested, tracker, cancel_check, workers, user_constraints,
                             debug_dir, cfg, scratch, timings, t0, expected_input_sha256=expected_input_sha256)
    except ResourceProblem as rp:
        timings["total"] = round(time.time() - t0, 2)
        return RunResult(None, None, {"job_status": "failed", "source_verification": "not_run",
                                      "failure": {"kind": rp.kind, "message": rp.message}}, {}, timings)
    except ConstraintError as ce:
        timings["total"] = round(time.time() - t0, 2)
        return RunResult(None, None, {"job_status": "failed", "source_verification": "not_run",
                                      "failure": {"kind": "bad_parameter", "message": str(ce)}}, {}, timings)
    except NeedsReview as nr:
        timings["total"] = round(time.time() - t0, 2)
        return RunResult(None, None, {"job_status": "needs_review", "source_verification": "not_run", "review_request": nr.request},
                         {}, timings)
    finally:
        # The body's frame, and with it every memory map into the scratch folder, is gone unless an exception is still
        # propagating (then the worker's sweep_scratch() removes the folder once the exception has been handled).
        import gc

        gc.collect()
        remove_owned_folder(scratch)
    if on_published is not None and res.path is not None:
        on_published(res, _builds_processed_fusion(res, cfg["processing"]))
    _processed_fusion(res, cfg["processing"], tracker, cancel_check)
    if isinstance(input_path, PinnedImages):
        input_path.check(cancel_check)
    return res


def _builds_processed_fusion(res: RunResult, pcfg: dict) -> bool:
    return (res.path is not None and bool((res.verification or {}).get("passed")) and bool(pcfg["processed_fusion_on_run"])
            and bool(pcfg["presets"]))


def _processed_fusion(res: RunResult, pcfg: dict, tracker: RunProgress, cancel_check) -> None:
    """After publication: the processed fusion views (NUMERICAL_VIEW derivatives under views/, outside the primary hash
    index; r3 §14.5 [r3-D2]). The published package is already verified and immutable; a failure or a cancellation here
    is recorded in the summary and never turns the run into a failure."""
    if not _builds_processed_fusion(res, pcfg):
        return
    from .processing import create_processed_fusion

    t = time.time()
    tracker.update("processed", "building the processed fusion (derivative views)")
    try:
        recs = create_processed_fusion(
            res.path, tuple(pcfg["presets"]), cancel_check=cancel_check,
            progress=lambda msg, done=None, total=None: tracker.update(
                "processed", msg, fraction=done / total if done is not None and total else None))
        res.summary["processed_views"] = [{"preset": r["preset"], "view_id": r["view_id"], "path": r["output"]["path"]}
                                          for r in recs]
    except Exception as exc:  # noqa: BLE001 - includes a cancellation: the verified package stands as published
        res.summary["processed_views_error"] = f"{type(exc).__name__}: {exc}"
    res.timings["processed_views"] = round(time.time() - t, 2)
    res.timings["total"] = round(res.timings.get("total", 0.0) + res.timings["processed_views"], 2)


def _run_auto_body(input_path, out_root: Path, requested, tracker: RunProgress, cancel_check, workers, user_constraints,
                   debug_dir, cfg: dict, scratch: Path, timings: dict, t0: float,
                   expected_input_sha256: str | None = None) -> RunResult:
    """The Auto pipeline proper. Run in its own frame so that memory maps into the scratch folder are released
    when it returns; Windows cannot delete mapped files (no scratch may be left behind, r3 §17)."""
    from .image_inputs import PinnedImages

    images = input_path if isinstance(input_path, PinnedImages) else None
    input_name = images.manifest()["filename"] if images else Path(input_path).name
    an, sel_cfg, reg, comp = cfg["analysis"], cfg["selection"], cfg["registration"], cfg["composite"]

    def step(name: str, start: float) -> float:
        timings[name] = round(time.time() - start, 2)
        return time.time()

    t = time.time()
    tracker.update("read", "indexing")
    idx = index_video(input_path, cfg, tracker.callback("read"), cancel_check, expected_sha256=expected_input_sha256,
                      on_open=lambda info: tracker.know(frames=info.reported_frame_count or None,
                                                        mp=info.width * info.height / 1e6))
    t = step("index_pass1", t)
    entries = idx.entries
    ent = idx.by_ordinal()
    tracker.know(frames=len(entries), mp=idx.width * idx.height / 1e6)
    tracker.update("screen", "setting aside unusable frames")
    sc = screen_frames(entries)
    acq = acquisition_checks(entries, sc.usable)  # report-only (r3 §2.1): strong defocus changes, interlacing
    uc = user_constraints or {}
    applied_constraints: dict = {}
    if uc.get("roi") and uc.get("roi_frame") is not None and uc["roi_frame"] not in ent:
        raise ConstraintError(f"The ROI refers to frame {uc['roi_frame']}, but the recording has frames 0-{len(entries) - 1}.")
    if uc.get("roi"):
        x0, y0, x1, y1 = uc["roi"]
        if x1 > idx.width or y1 > idx.height:
            raise ConstraintError(f"The ROI {list(uc['roi'])} extends beyond the {idx.width}x{idx.height} frame.")
    for o in uc.get("exclude", []):  # operator exclusions apply before scene detection
        if o in sc.usable:
            sc.usable[o], sc.reasons[o] = False, "excluded by the operator (recorded user adjustment)"
    applied_constraints["excluded"] = sorted(o for o in uc.get("exclude", []) if o in ent)
    if "time_interval_ms" in uc:  # presentation-time interval, also before scene detection (r3 §2.2)
        t_lo, t_hi = uc["time_interval_ms"]
        outside = []
        for e in entries:
            if e.time_ms is None or not (t_lo <= e.time_ms <= t_hi):
                outside.append(e.ordinal)
                if sc.usable[e.ordinal]:
                    why = "no presentation time" if e.time_ms is None else f"at {e.time_ms / 1000:.3f} s"
                    sc.usable[e.ordinal], sc.reasons[e.ordinal] = False, (
                        f"outside the operator's time interval {t_lo / 1000:.3f}-{t_hi / 1000:.3f} s ({why}; recorded user "
                        "adjustment)")
        applied_constraints["outside_time_interval"] = outside
    usable = [e for e in entries if sc.usable[e.ordinal]]
    if len(usable) < 1:
        raise NeedsReview({"kind": "insufficient_observations", "message": "No frame with usable structure was found"
                           + (" within the operator's constraints." if uc else "."), "best_frame": _best_screened(entries)})
    # Exact pairwise scene/appearance analysis up to REPRESENTATIVES_MAX usable frames; beyond that, a temporally
    # stratified set of representatives is analysed and every other frame joins its most similar nearby representative.
    tracker.update("scene", "finding the scene and the appearance groups")
    reps = representatives([e.ordinal for e in usable])
    rep_set = set(reps)
    sim = descriptor_similarity([ent[o] for o in reps])
    scenes = scene_components(reps, sim)
    nearest: dict[int, int] = {}
    if len(reps) < len(usable):
        nearest = nearest_representative(ent, [e.ordinal for e in usable if e.ordinal not in rep_set], reps)
        scene_of = {o: si for si, sc in enumerate(scenes) for o in sc}
        for o, r in nearest.items():
            scenes[scene_of[r]].append(o)
        scenes = sorted((sorted(sc) for sc in scenes), key=lambda c: (-len(c), c[0]))
    main = scenes[0]
    if len(scenes) > 1 and len(scenes[1]) >= 3 and len(scenes[1]) >= 0.25 * len(main):
        raise NeedsReview({"kind": "scene_choice", "message": "Two stable scenes were found; choose which one to fuse.",
                           "scenes": scenes[:2]})
    groups = appearance_groups([o for o in main if o in rep_set], sim)
    groups.update({o: groups[nearest[o]] for o in main if o not in rep_set})
    ablate = set(cfg["evaluation"]["ablations"])
    if "appearance_diversity" in ablate:  # r3 §19.3 ablation (benchmark only): no appearance diversity
        groups = {o: 0 for o in groups}
    cand, cand_why = reservoir([ent[o] for o in main], sc.usable, groups, an["max_detailed_candidates"])
    pref = uc.get("reference")
    if pref is not None:  # r3 §2.2: a preferred reference that cannot be used is refused with a reason, never ignored
        why = None
        if pref not in ent:
            why = f"the recording has frames 0-{len(entries) - 1}"
        elif not sc.usable[pref]:
            why = sc.reasons.get(pref) or "it is not usable"
        elif pref not in main:
            why = "it is not part of the selected scene"
        if why:
            raise NeedsReview({"kind": "reference_unusable", "frame": pref,
                               "message": f"Frame {pref} cannot be the alignment reference: {why}. Choose another frame or "
                                          "rerun without a preferred reference."})
        if pref not in cand:  # a usable preferred reference is always analysed in detail
            cand = sorted(cand + [pref])
            cand_why[pref] = "operator-preferred reference"
        applied_constraints["reference"] = pref
    if nearest:  # long recording: similarities among the detailed candidates (validation-graph neighbours)
        sim = descriptor_similarity([ent[o] for o in cand])
    need = int(DISK_SAFETY * estimate_run_bytes(idx.width, idx.height, len(cand), sel_cfg["max_selected_frames"], idx.input_size))
    free = shutil.disk_usage(out_root).free
    if need > free:
        raise ResourceProblem("insufficient_disk", f"This run needs about {need / 1e9:.1f} GB in the output folder's drive "
                              f"(estimate incl. a {DISK_SAFETY:.2f}x margin); {free / 1e9:.1f} GB is free. Free space or "
                              "choose another output folder; the recording was not downscaled and nothing was published.")
    mem, edge_n = run_memory_plan(idx.width, idx.height, len(cand), workers, runtime.memory_cap())
    tracker.know(candidates=len(cand), heavy=mem.estimate_threads, quality_threads=mem.quality_threads)
    if mem.cap < mem.minimum:
        raise ResourceProblem("insufficient_memory", f"This {idx.width}x{idx.height} recording needs about "
                              f"{mem.minimum / 2**30:.1f} GiB of working memory; {mem.cap / 2**30:.1f} GiB is available to IRIS "
                              "(35 % of the free memory, at most 4 GiB). Close other applications and try again; the recording "
                              "was not downscaled and nothing was published.")
    roi_frame = uc.get("roi_frame") if uc.get("roi") else None
    extra = [roi_frame] if roi_frame is not None and roi_frame not in cand else []  # cached for coordinates only
    tracker.update("cache", "caching candidate frames", 0, len(cand) + len(extra))
    store, noise_raw = store_candidates(idx, sorted(cand + extra), scratch / "candidates", cfg, tracker.callback("cache"),
                                        cancel_check)
    frames = {o: np.asarray(store.frame(store.slot_for_ordinal(o))) for o in sorted(cand + extra)}
    noise_all = all(noise_raw[o] is not None for o in cand)
    noise = noise_raw if noise_all else {o: None for o in cand}  # one consistent structure scale across sources
    t = step("index_pass2", t)

    # ROI: inclusive, from proxies coarse-aligned to a provisional anchor (analysis only).
    tracker.update("roi", "proposing the region of interest")
    S = np.stack([ent[o].structure_cells for o in cand])
    best_cells = S.max(axis=0)
    all_cells = np.ones((CELLS, CELLS), bool)
    q_full = {o: broad_quality(ent[o].structure_cells, best_cells, all_cells) for o in cand}
    anchor = max(cand, key=lambda o: (q_full[o], -o))
    proxies = {o: make_proxy(frames[o], an["proxy_long_edge"]) for o in cand}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:  # each proxy's spectrum once, the shifts on threads
        pspec = dict(zip(cand, ex.map(lambda o, px_=proxies: proxy_spectrum(px_[o]), cand), strict=True))
        xband = tuple(reg["crosspower_band_cycles_per_px"])
        to_anchor = list(ex.map(lambda o, a=proxies[anchor]: coarse_shift_from_spectra(a, pspec[anchor], pspec[o], xband)[0],
                                cand))
    aligned = []
    for o, (sx, sy) in zip(cand, to_anchor, strict=True):
        px, py = sx / proxies[o].scale_x, sy / proxies[o].scale_y
        m = np.float32([[1, 0, px], [0, 1, py]])
        img = proxies[o].image
        aligned.append(cv2.warpAffine(img, m, img.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE))
    roi_prop = propose_roi(aligned, (proxies[anchor].scale_x, proxies[anchor].scale_y), (idx.height, idx.width))
    del aligned  # analysis copies are released as soon as they are used (memory, VG-6)
    roi = tuple(uc["roi"]) if uc.get("roi") else roi_prop.rect
    roi_origin = roi_frame if roi_frame is not None else anchor  # the frame whose raster the ROI is expressed in
    if uc.get("roi"):
        applied_constraints["roi"] = {"rect": list(roi), "frame": roi_origin,
                                      "frame_given": roi_frame is not None}
    t = step("scene_roi", t)

    # Reference trials.
    tracker.update("reference", "shortlisting reference candidates")
    H, W = idx.height, idx.width
    cy0, cx0 = roi[1] * CELLS // H, roi[0] * CELLS // W
    cy1, cx1 = -(-roi[3] * CELLS // H), -(-roi[2] * CELLS // W)
    roi_cells = np.zeros((CELLS, CELLS), bool)
    roi_cells[cy0:cy1, cx0:cx1] = True
    quality = {o: broad_quality(ent[o].structure_cells, best_cells, roi_cells) for o in cand}
    quad_cover = {}
    for o in cand:
        rel = (ent[o].structure_cells / np.maximum(best_cells, 1e-9)) >= 0.5
        h2, w2 = CELLS // 2, CELLS // 2
        quad_cover[o] = sum(bool((rel & roi_cells)[ys, xs].any()) for ys in (slice(0, h2), slice(h2, None))
                            for xs in (slice(0, w2), slice(w2, None))) / 4.0
    excluded_by_user = set(user_constraints.get("exclude", [])) if user_constraints else set()
    pool = [o for o in cand if o not in excluded_by_user]
    short = shortlist(pool, groups, quality, an["max_reference_shortlist"])
    if user_constraints and user_constraints.get("reference") in pool:
        short = [(user_constraints["reference"], "operator-preferred reference")]
    prov = provisional_scores([o for o, _ in short], pool[:32], proxies, groups, quality, quad_cover, pspec, workers)
    del proxies
    finalists = sorted(prov, key=lambda o: (-prov[o]["provisional_score"], -quality[o], o))[: an["max_reference_finalists"]]
    k = reg["validation_graph_neighbours"]
    neighbours = {a: [b for b, _ in sorted(((b, -sim[(a, b)]) for b in pool if b != a), key=lambda x: (x[1], x[0]))[:k]] for a in pool}
    params = _validation_params(reg)
    tracker.know(finalists=len(finalists), pool=len(pool))
    tracker.update("reference", "evaluating reference finalists", 0, len(finalists))
    tracker.expect("reference", **reference_units(tracker.facts))
    # Patch validation in worker processes (IRIS-037 P1.2), started now so that their start-up overlaps the estimates.
    edge_pool, edge_mode = None, "threads"
    if edge_n:
        try:
            edge_pool = EdgePool({r.ordinal: r.path for r in store.records}, edge_n)
        except Exception as exc:  # noqa: BLE001 - worker processes unavailable: threads, with the same results
            edge_mode = f"threads (worker processes unavailable: {type(exc).__name__}: {exc})"
    try:
        # The ROI re-expressed in each finalist's raster: the estimates run at once and fill the shared spectra.
        spectra = SpectraCache(mem.spectra_sets * SPECTRA_BYTES_PER_PIXEL * idx.width * idx.height) if mem.spectra_sets else None

        def roi_shift(r: int) -> tuple[int, int]:
            if r == roi_origin:
                return (0, 0)
            return estimate_translation(frames[roi_origin], frames[r], run_ecc=False, spectra=spectra, ref_id=roi_origin,
                                        src_id=r).applied or (0, 0)

        with ThreadPoolExecutor(max_workers=max(1, min(len(finalists), mem.estimate_threads))) as ex:
            shifts = list(ex.map(roi_shift, finalists))
        rois = {r: (roi[0] + t[0], roi[1] + t[1], roi[2] + t[0], roi[3] + t[1]) for r, t in zip(finalists, shifts, strict=True)}
        light = edge_pool.processes if edge_pool is not None else min(LIGHT_WORKERS, workers)
        trials, edge_cache = run_trials(finalists, rois, frames, pool, groups, neighbours, noise, quality, reg, params,
                                        heavy=mem.estimate_threads, light=light, cancel_check=cancel_check,
                                        progress=lambda i, n: tracker.update("reference", "evaluating reference finalists", i, n),
                                        tick=lambda kind: tracker.tick("reference", kind, reference_tick_weight(kind)),
                                        edge_pool=edge_pool, band_dir=scratch / "bands" if edge_pool is not None else None,
                                        spectra_cache=spectra)
    except BaseException:
        if edge_pool is not None:
            edge_pool.close(cancel=True)  # before the scratch folder goes: Windows cannot delete mapped files
        raise
    if edge_pool is not None:
        edge_pool.close()
        edge_mode = (f"worker processes ({edge_pool.processes})" if edge_pool.broken is None
                     else f"threads after a worker process failed ({edge_pool.broken})")
    good = [tr for tr in trials if tr.components["supported_coverage"] >= 0.70]
    chosen, choose_why = choose(good or trials)
    ref = chosen.reference
    t = step("reference_trials", t)

    # Geometry, eligibility and translations for the chosen reference.
    x0, y0, x1, y1 = chosen.roi
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    geom = OutputGeometry(int(x0), int(y0), int(x1 - x0), int(y1 - y0))
    status = {o: chosen.graph.status[o] for o in pool}
    eligible = [o for o in pool if status[o] in ("reference", "validated", "inferred")]
    if len(eligible) < 1:
        raise NeedsReview({"kind": "insufficient_observations", "message": "No observation aligned to any reference."})
    est = chosen.estimates
    applied = {o: est[o].applied for o in eligible}
    contradictions = {o: chosen.graph.contradictions.get(o, []) for o in eligible}
    # contradictions are in reference-raster coordinates; express them in output coordinates
    contra_out = {o: [(a - geom.origin_x, b - geom.origin_y, c - geom.origin_x, d - geom.origin_y) for a, b, c, d in rs]
                  for o, rs in contradictions.items()}

    # Temporal noise proxy over the eligible sources (AUD-22), floored so clean sources are treated alike.
    tnoise, tnoise_info = temporal_noise({o: frames[o] for o in eligible}, applied, geom)
    if tnoise:
        noise = {o: max(tnoise[o], TEMPORAL_NOISE_FLOOR_DN) / 255.0 for o in eligible}
    if "noise_aware" in ablate:  # r3 §19.3 ablation (benchmark only): noise proxies withheld
        noise = {o: None for o in eligible}
    # Local quality on the analysis branch, sampled with the applied integer geometry.
    grid = CellGrid(geom, comp["cell_size_native_px"])
    ctx = tuple(min(c, max(geom.width, geom.height)) for c in comp["context_sizes_native_px"])

    def score_one(o):
        if cancel_check:
            cancel_check()
        return frame_features(frames[o], grid, *applied[o], noise[o], an["low_digital_level"], an["high_digital_level"], ctx)

    mem = dataclasses.replace(mem, quality_threads=quality_threads_for(mem, W * H, len(cand), geom.width * geom.height,
                                                                       workers))
    feats = {}
    tracker.know(eligible=len(eligible), out_mp=geom.width * geom.height / 1e6, quality_threads=mem.quality_threads)
    tracker.update("quality", "scoring local quality", 0, len(eligible))
    with ThreadPoolExecutor(max_workers=mem.quality_threads) as ex:  # independent per frame; order-preserving map
        for i, (o, f) in enumerate(zip(eligible, ex.map(score_one, eligible), strict=True)):
            feats[o] = f
            tracker.update("quality", "scoring local quality", i + 1, len(eligible))
    ny, nx = grid.shape
    elig_cells = {}
    for o in eligible:
        m = feats[o].cell_valid_frac >= 0.9
        for a, b, c, d in contra_out[o]:
            m[max(0, b // grid.cell):max(0, -(-d // grid.cell)), max(0, a // grid.cell):max(0, -(-c // grid.cell))] = False
        elig_cells[o] = m
    repeat = repeat_support(feats, groups, elig_cells)

    def residual_penalty(o: int) -> float:
        if status[o] == "reference":
            return 0.0
        d = est[o].disagreement
        dpen = min(1.0, d / reg["disagreement_reject_px"]) if math.isfinite(d) else 0.5
        if status[o] == "validated":
            path = chosen.graph.paths.get(o) or []
            res = [edge_cache.get((u, v)) or edge_cache.get((v, u)) for u, v in zip(path[:-1], path[1:], strict=False)]
            r = max((e.holdout_median_residual or 0.0) for e in res if e is not None) if res else 0.5
            return max(min(1.0, r / reg["initial_p90_residual_limit_px"]), 0.5 * dpen)
        return max(0.5, dpen)

    qres = quality_scores(feats, elig_cells, repeat, {o: residual_penalty(o) for o in eligible}, ctx)
    t = step("quality", t)
    tracker.update("select", "selecting the sources and assigning the composite")
    selected, sel_why = select_frames(qres.q, qres.slots, groups, ref, sel_cfg["max_selected_frames"],
                                      sel_cfg["min_marginal_gain"], sel_cfg["min_consensus_observations"])
    tracker.know(selected=len(selected))
    t = step("frame_selection", t)

    # Package store: dense slots in ascending ordinal over the selected sources.
    pstore = FrameStore.build(scratch / "package", [(o, frames[o], ent[o].time_ms) for o in selected])
    slot = {o: pstore.slot_for_ordinal(o) for o in selected}
    ordinal_of = {s: o for o, s in slot.items()}
    sel_idx = [qres.slots.index(o) for o in selected]
    q_sel = qres.q[sel_idx]
    cell_mean = np.stack([feats[o].cell_mean for o in selected])
    ref_i = selected.index(ref)
    if debug_dir is not None:  # development hook: composite inputs for offline calibration (analysis data only)
        Path(debug_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(debug_dir) / "composite_inputs.npz", q=q_sel, cell_mean=cell_mean,
                            unc=qres.noise_uncharacterized, selected=np.array(selected), ref_i=ref_i, cell=grid.cell,
                            geometry=np.array([geom.origin_x, geom.origin_y, geom.width, geom.height]))
    labels, ilog = assign(q_sel, selected, cell_mean, ref_i, qres.noise_uncharacterized, comp["seam_penalty_initial"],
                          comp["max_icm_sweeps"], min_region_cells=comp["min_region_cells"],
                          island_keep_margin=comp["island_keep_margin"])
    alt_cells = localized_alternatives(labels, np.stack([feats[o].cell_fine for o in selected]), np.isfinite(q_sel))
    offsets_slot = {slot[o]: applied[o] for o in selected}
    excluded_slot = {slot[o]: contra_out[o] for o in selected}
    asg = expand_to_pixels(labels, q_sel, [slot[o] for o in selected], pstore, geom, offsets_slot, excluded_slot,
                           grid.cell, ref_i)
    t = step("composite_assignment", t)

    # Statuses (r3 §6.3).
    validated_cov = chosen.components["validated_coverage"]
    supported_cov = chosen.components["supported_coverage"]
    has_contra = any(contradictions[o] for o in selected)
    if supported_cov < 0.70:
        align_status = "insufficient"
    elif has_contra:
        align_status = "local_ambiguity"
    elif validated_cov >= 0.70:
        align_status = "supported"
    else:
        align_status = "partially_validated"
    selection_status = "user_adjusted" if user_constraints else ("automatic" if len(selected) >= 3 else "insufficient_candidates")
    job_status = "needs_review" if align_status == "insufficient" else "complete"

    trs = []
    for o in selected:
        e = est[o]
        st = GeometryStatus(status[o]) if status[o] in {g.value for g in GeometryStatus} else GeometryStatus.INFERRED
        trs.append(TranslationRecord(slot[o], float(e.e1[0]), float(e.e1[1]), int(applied[o][0]), int(applied[o][1]),
                                     estimator_ensemble=e.ensemble_json(), estimator_disagreement_px=e.disagreement,
                                     integer_ambiguous=e.integer_ambiguous, fixed_pattern_suspected=e.fixed_pattern_suspected,
                                     global_peak_ambiguity_ratio=e.ambiguity_e1,
                                     validation_path=tuple(slot.get(p, -1) for p in (chosen.graph.paths.get(o) or [])) or None,
                                     loop_closure_px=chosen.graph.loop_closure.get(o), status=st,
                                     rejection_reasons=tuple(chosen.graph.reasons.get(o, []))))
    recs = [FrameRecord(source_slot=slot[o], decoded_ordinal=o, time_ms=ent[o].time_ms,
                        timestamp_source=idx.report["timestamp_source"], source_raster_width=W, source_raster_height=H,
                        canonical_raster_sha256=ent[o].raster_sha256,
                        original_input_sha256=images.sources[o].sha256 if images else idx.input_sha256,
                        appearance_group=groups[o],
                        geometry_status=GeometryStatus(status[o]) if status[o] != "ambiguous" else GeometryStatus.AMBIGUOUS)
            for o in selected]
    cons = ConsensusEligibility(tuple(sorted(slot.values())), offsets_slot,
                                excluded_rects={slot[o]: tuple(contra_out[o]) for o in selected if contra_out[o]},
                                validated_slots=frozenset(slot[o] for o in selected if status[o] in ("reference", "validated")),
                                appearance_groups={slot[o]: groups[o] for o in selected},
                                min_observations=sel_cfg["min_consensus_observations"])
    status_by_slot = {slot[o]: status[o] for o in selected}
    resid_by_slot = {slot[o]: (None if status[o] == "inferred" else residual_penalty(o) * reg["initial_p90_residual_limit_px"])
                     for o in selected}
    amap, rmap = alignment_maps(asg.slot_map, status_by_slot, resid_by_slot, {slot[o]: contra_out[o] for o in selected},
                                {slot[o] for o in selected if status[o] == "ambiguous"})
    maps = {"maps/local_alignment_status.png": amap, "maps/local_alignment_residual.npy": rmap,
            "maps/selection_margin.npy": asg.margin, "maps/selected_quality.npy": asg.selected_quality,
            "maps/single_source_fallback.png": np.where(asg.single_source, np.uint8(255), np.uint8(0)).astype(np.uint8),
            "maps/localized_alternative.png": np.where(
                np.repeat(np.repeat(alt_cells, grid.cell, axis=0), grid.cell, axis=1)[:geom.height, :geom.width]
                & (asg.slot_map != INVALID_SLOT), np.uint8(255), np.uint8(0)).astype(np.uint8)}
    disagreement = {slot[o]: est[o].disagreement for o in selected}
    seams = seam_records(asg.slot_map, {slot[o]: est[o].e1 for o in selected}, offsets_slot, disagreement,
                         {slot[o]: est[o].integer_ambiguous for o in selected}, ordinal_of)
    dis = [v for v in disagreement.values() if math.isfinite(v)]
    summary = {
        "input_kind": "image_set" if images else "video",
        "input_name": input_name, "input_sha256": idx.input_sha256, "presented_frames": len(entries),
        "reported_frames": idx.report["reported_frame_count"], "reference_ordinal": ref, "selected_ordinals": selected,
        "geometry": f"{geom.width}x{geom.height} at ({geom.origin_x}, {geom.origin_y}) in frame {ref}'s raster",
        "job_status": job_status, "source_verification": "pending", "alignment_status": align_status,
        "selection_status": selection_status,
        "validated": sorted(o for o in selected if status[o] in ("validated",)),
        "inferred": sorted(o for o in selected if status[o] == "inferred"),
        "excluded": sorted(o for o in entries_ordinals(entries) if o not in selected),
        "supported_coverage": supported_cov, "validated_coverage": validated_cov,
        "roi": {"kind": roi_prop.kind, "confidence": roi_prop.confidence, "review_suggested": roi_prop.review_suggested,
                "reasons": roi_prop.reasons},
        "localized_alternative_fraction": round(float(np.mean(maps["maps/localized_alternative.png"] > 0)), 4),
        "median_disagreement": float(np.median(dis)) if dis else 0.0, "max_disagreement": float(max(dis)) if dis else 0.0,
        "acquisition": {k: acq[k] for k in ("defocus_suspected", "interlace_suspected")},
        "original_embedded": bool(cfg["export"]["embed_original_by_default"]),
    }
    gv_plan, gv_skipped = group_view_plan(cons)  # r3 §10.3: supplementary appearance-group consensus views
    tracker.know(products=3 + len(gv_plan))  # reference, consensus, composite and the group views
    summary["appearance_group_views"] = [{"group": g, "ordinals": [ordinal_of[s] for s in slots]} for g, slots in gv_plan]
    frame_report = []
    for e in entries:
        o = e.ordinal
        frame_report.append({
            "ordinal": o, "time_ms": e.time_ms, "usable": sc.usable[o], "screening": sc.reasons.get(o, ""),
            "appearance_group": groups.get(o), "candidate": o in cand, "candidate_reason": cand_why.get(o),
            "geometry_status": status.get(o), "selected": o in selected, "selection_reason": sel_why.get(o) if o in eligible else None,
            "role": "reference" if o == ref else ("source" if o in selected else "not used"),
            "composite_area_fraction": round(float(np.mean(asg.slot_map == slot[o])), 4) if o in selected else 0.0,
            "temporal_noise_dn": tnoise.get(o),
            "geometry_reasons": chosen.graph.reasons.get(o, []) + (chosen.gates.get(o, ("", []))[1] if o in chosen.gates else []),
            **acq["frames"][o],
        })
    decisions = {"algorithm_id": ALGORITHM_ID, "app_version": __version__, "scene": main, "roi": {**dataclasses.asdict(roi_prop),
                 "used": list(roi), "re_expressed_in_reference_raster": list(chosen.roi)},
                 "reference": {"ordinal": ref, "time_ms": ent[ref].time_ms, "reasons": choose_why},
                 "selected_ordinals": selected,
                 "statuses": {k: summary[k] for k in ("job_status", "alignment_status", "selection_status")},
                 "coverage": {"supported": round(float(supported_cov), 4), "validated": round(float(validated_cov), 4)},
                 "acquisition_checks": {k: acq[k] for k in ("defocus_suspected", "interlace_suspected", "rules")},
                 "user_constraints": user_constraints or {}, "constraints_applied": applied_constraints,
                 "composite_assignment": {**ilog, **asg.log},
                 "noise_proxy": {"temporal_dn": {str(k): v for k, v in tnoise.items()}, **tnoise_info},
                 "resources": {**mem.to_json(), "detailed_candidates": len(cand), "disk_required_bytes": need,
                               "disk_free_bytes_at_preflight": free, "edge_validation": edge_mode}, "timings_s": timings,
                 "appearance_group_views": {
                     "rule": "one supplementary consensus per appearance group with >= min_consensus_observations eligible "
                             "non-identical observations; never replaces the main consensus (r3 §10.3)",
                     "produced": summary["appearance_group_views"],
                     "skipped": gv_skipped}}
    trials_json = {"anchor_for_roi": anchor, "shortlist": [{"ordinal": o, "reason": why, **prov.get(o, {})} for o, why in short],
                   "finalists": [{"reference": tr.reference, "score": tr.score, "components": tr.components,
                                  "roi_in_reference_raster": list(tr.roi)} for tr in trials],
                   "chosen": ref, "choice_reasons": choose_why,
                   "weights": {"validated_coverage": 0.30, "alignable": 0.25, "anchor_stability": 0.20, "broad_quality": 0.15,
                               "roi_overlap": 0.10, "residual_penalty": -0.20}}
    thumbs = [(frames[o] if o in frames else np.zeros((H, W), np.uint8),
               (f"image {o + 1}: {images.sources[o].path.name}" if images else
                f"frame {o}" + (f" @ {ent[o].time_ms / 1000:.2f}s" if ent[o].time_ms is not None else ""))
               + f" {'REF' if o == ref else ''}\n"
               f"{'selected' if o in selected else (sc.reasons.get(o) or status.get(o) or 'not used')}", o in selected)
              for o in cand]
    ok, sheet = cv2.imencode(".jpg", contact_sheet(thumbs)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    source_labels = {slot[o]: f"image {o + 1}: {images.sources[o].path.name}" for o in selected} if images else None
    ok2, srm = cv2.imencode(".png", source_region_map(asg.slot_map, ordinal_of, {slot[o]: ent[o].time_ms for o in selected},
                                                   source_labels=source_labels)[..., ::-1])
    t = step("decisions", t)
    dec = PrimaryDecisions(geom, slot[ref], trs, cons, asg.slot_map, maps)
    embed = bool(cfg["export"]["embed_original_by_default"])
    manifest = {"input": {"kind": "video", "filename": input_name, "sha256": idx.input_sha256, "size": idx.input_size,
                          "origin": "operator-supplied, unverified", "original_embedded": embed,
                          **({} if embed else {"relink": "The original movie is not embedded. Verification against the "
                              "original container (scope original) requires that file: iris-cli verify --run <package> "
                              "--scope original --movie <the file with this SHA-256>."})},
                "decoder": {"backend": cfg["input_policy"]["decoder_backend"], **{k: v for k, v in idx.decoder.items()}},
                "runtime": runtime.describe(),
                "status": {"job_status": job_status, "alignment_status": align_status, "selection_status": selection_status},
                "claims": {"sample_provenance": "exact (independently verified)", "geometry": "integer-pixel apparent consistency; "
                           "no sub-pixel accuracy claimed", "physical_correctness": "not established"}}
    if images:
        manifest["input"] = images.manifest()
        for frame in frame_report:
            frame["source_filename"] = images.sources[frame["ordinal"]].path.name
            frame["image_number"] = frame["ordinal"] + 1
        images.check(cancel_check)
    extra_json = {"config_requested.json": requested or {}, "config_resolved.json": cfg, "decisions.json": decisions,
                  "provenance/input_decode_report.json": {**idx.report, "frames": frame_report},
                  "provenance/selection_report.json": {"frames": frame_report, "selected": selected, "reference": ref},
                  "provenance/reference_trials.json": trials_json,
                  "provenance/validation_graph.json": chosen.graph.to_json(), "provenance/seams.json": seams}
    from importlib import resources

    viewer = resources.files("iris_core").joinpath("assets/viewer.html").read_bytes()
    extra_files = {"README.md": readme(summary).encode("utf-8"), "images/contact_sheet.jpg": sheet.tobytes(),
                   "images/source_region_map.png": srm.tobytes(), "viewer/viewer.html": viewer}
    tracker.update("build", "writing the package")
    path, report = write_package(out_root, pstore, recs, dec, manifest,
                                 original_path=None if images else input_path if embed else None, original_images=images,
                                 extra_json=extra_json, extra_files=extra_files, cancel_check=cancel_check,
                                 progress=tracker.callback("build"), verify_progress=tracker.callback("verify"))
    step("package_and_verify", t)
    timings["total"] = round(time.time() - t0, 2)
    summary["source_verification"] = report["status"]
    final_status = {"job_status": job_status if report["passed"] else "failed", "source_verification": report["status"],
                    "alignment_status": align_status, "selection_status": selection_status}
    return RunResult(path, report, final_status, summary, timings)


def entries_ordinals(entries) -> list[int]:
    return [e.ordinal for e in entries]


def config_identity(cfg: dict[str, Any]) -> str:
    import hashlib

    return hashlib.sha256(canonical_json(cfg).encode()).hexdigest()
