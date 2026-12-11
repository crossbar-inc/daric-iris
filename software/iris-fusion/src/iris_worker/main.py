"""Headless job runner (r3 §16.3, §17.3).

Reads a validated job file, emits newline-delimited JSON events on stdout and honours ``{"command": "cancel"}`` on
stdin. Exit codes are defined in ``iris_core.protocol``. The GUI launches this through the bundled ``iris-cli.exe``.
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, TextIO

from iris_core import __version__, protocol
from iris_core.decoders import OpenCVDecoder, UnsupportedInputError
from iris_core.hashing import raster_sha256
from iris_core.imageio import atomic_write_bytes, write_png


class Cancelled(Exception):
    """Raised at a cancellation checkpoint."""


class JobContext:
    def __init__(self, job: dict[str, Any], stream: TextIO | None = None):
        self.job = job
        self.job_id = job["job_id"]
        self._out = stream or sys.stdout
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def emit(self, event: str, /, **fields: Any) -> None:
        line = protocol.encode_event(event, self.job_id, **fields)
        with self._lock:
            self._out.write(line + "\n")
            self._out.flush()

    def progress(self, stage: str, done: int | None = None, total: int | None = None, message: str = "",
                 **run: Any) -> None:
        """``run``: the whole-run fields of an Auto run (step, steps, step_key, step_name, overall, elapsed_s;
        IRIS-035), sent with the event."""
        self.emit("progress", stage=stage, done=done, total=total, message=message, **run)

    def request_cancel(self) -> None:
        self._cancel.set()

    def check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()


def _listen_for_commands(ctx: JobContext, stream: TextIO) -> None:
    for line in stream:
        try:
            cmd = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(cmd, dict) and cmd.get("command") == "cancel":
            ctx.request_cancel()


def _stream_facts(info, input_path: str) -> dict[str, Any]:
    return {"filename": Path(input_path).name, "input_size": Path(input_path).stat().st_size, "width": info.width,
            "height": info.height, "reported_frames": info.reported_frame_count, "nominal_fps": info.nominal_fps,
            "container_duration_ms": info.container_duration_ms, "codec_pixel_format": info.codec_pixel_format}


def run_probe(ctx: JobContext) -> int:
    """Decode the input with the shipped backend and save one canonical frame losslessly (installation check, M0).

    ``preview_only`` scans a bounded opening batch for a useful display sample (r3 §21.4ar). The
    result carries the stream facts and the resource estimate of both budgets for ``analysis_output`` (r3 §15.1)."""
    from iris_core.image_inputs import ImageSetDecoder, PinnedImages
    from iris_core.orchestrator import resource_estimate
    from iris_core.runtime import configure
    from iris_core.source_preview import MAX_SAMPLES, SCAN_SECONDS, PreviewChoice

    configure()  # Preview workers obey the same OpenCL-off / bounded-thread contract as analysis.
    job = ctx.job
    params = job.get("params", {})
    if params.get("image_gallery"):
        return run_image_gallery(ctx)
    wanted = params.get("frame_ordinal")  # a requested frame (e.g. the best screened frame of a review)
    preview_only = bool(params.get("preview_only")) or wanted is not None
    choice = PreviewChoice() if preview_only and wanted is None else None
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ctx.progress("previewing" if preview_only else "indexing", 0, None, "opening input")
    frames: list[dict[str, Any]] = []
    preview = None
    png_path = None

    def publish(frame):
        nonlocal png_path
        png_path = out / f"probe_frame_{frame.ordinal:06d}.png"
        write_png(png_path, frame.gray)
        ctx.emit("artifact", role="preview", path=str(png_path), ordinal=frame.ordinal, time_ms=frame.time_ms,
                 rotation=info.orientation_meta_deg)

    images = PinnedImages.pin(params["image_paths"], ctx.check_cancel) if params.get("image_paths") else None
    if params.get("preview_image_sha256") and (images is None or len(images.sources) != 1
                                               or images.sources[0].sha256 != params["preview_image_sha256"]):
        raise UnsupportedInputError("input_changed", "This PNG changed after its preview loaded. Reselect the images to refresh.")
    with (ImageSetDecoder(images) if images else OpenCVDecoder(job["input"])) as dec:
        info = dec.info
        ctx.emit("log", message=f"decoder {info.backend_version}, pixel format {info.codec_pixel_format}, "
                                f"{info.width}x{info.height}, reported frames {info.reported_frame_count}")
        for fr in dec.frames(ctx.check_cancel):
            mean = float(fr.gray.mean())
            frames.append({"ordinal": fr.ordinal, "time_ms": fr.time_ms, "canonical_raster_sha256": raster_sha256(fr.gray),
                           "mean": round(mean, 3), "max_channel_spread_sampled": fr.max_channel_spread})
            if wanted is not None:
                if fr.ordinal == int(wanted):
                    preview = fr
                    break
            elif choice is not None:
                choice.consider(fr)
                preview = choice.best
                if choice.count == 1:
                    publish(fr)  # Show a real image immediately, even if later decoding fails or is cancelled.
                if choice.finished:
                    break
            elif preview is None and mean >= 32.0:
                preview = fr
            ctx.progress("previewing" if preview_only else "indexing", len(frames), info.reported_frame_count)
    # Publish decoded pixels before optional resource estimation: a preview is useful on its own.
    if preview is not None and (png_path is None or png_path.name != f"probe_frame_{preview.ordinal:06d}.png"):
        publish(preview)
    stream = _stream_facts(info, str(images.sources[0].path) if images else job["input"])
    if images:
        stream.update(filename=images.manifest()["filename"], input_size=images.size, input_kind="image_set")
    target = params.get("analysis_output") or job["output_dir"]
    estimate = {b: resource_estimate(info.width, info.height, info.reported_frame_count, stream["input_size"], target, b)
                for b in ("standard", "deep")}
    report = {
        "app_version": __version__,
        "decoder": info.__dict__,
        "presented_frames": None if preview_only else len(frames),
        "frames_decoded": len(frames),
        "frames": frames,
        "preview_rule": (f"requested frame {wanted}" if wanted is not None
                         else f"best display sample within {MAX_SAMPLES} frames / {SCAN_SECONDS:g} s; first-frame fallback"
                         if choice is not None
                         else "first frame with mean >= 32 DN (probe preview only)"),
        "preview_ordinal": None if preview is None else preview.ordinal,
        "stream": stream,
        "resource_estimate": estimate,
    }
    if job.get("params", {}).get("audit_modules"):
        from iris_core.evidence import portable_path
        from iris_core.runtime_audit import loaded_module_paths

        report["worker_loaded_modules"] = [portable_path(m) for m in loaded_module_paths()]
        report["worker_executable"] = portable_path(sys.executable)
    if preview is None:
        atomic_write_bytes(out / "probe.json", json.dumps(report, indent=1).encode("utf-8"))
        ctx.emit("result", status="needs_review", reason="no frame with visible content was found", stream=stream,
                 estimate=estimate)
        return protocol.EXIT_NEEDS_REVIEW
    assert png_path is not None
    report["preview_png"] = png_path.name
    report["preview_canonical_raster_sha256"] = raster_sha256(preview.gray)
    atomic_write_bytes(out / "probe.json", json.dumps(report, indent=1).encode("utf-8"))
    ctx.emit("artifact", role="report", path=str(out / "probe.json"))
    ctx.emit("result", status="complete", presented_frames=report["presented_frames"], stream=stream, estimate=estimate)
    return protocol.EXIT_COMPLETE


def run_image_gallery(ctx: JobContext) -> int:
    """Progressive, display-only thumbnails; one broken PNG must not hide the remaining images."""
    from iris_core.orchestrator import resource_estimate
    from iris_core.source_gallery import image_gallery, read_gallery_image, thumbnail

    job, stream = ctx.job, None
    params = job["params"]
    gallery = image_gallery(params["image_paths"])
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    failures = 0
    size = 0
    for path in params["image_paths"]:
        try:
            size += Path(path).stat().st_size
        except OSError:
            pass  # The corresponding tile reports the missing source.
    for count, item in enumerate(gallery.images):
        ctx.check_cancel()
        try:
            gray, digest, _ = read_gallery_image(item.path)
            ctx.check_cancel()
            target = out / f"thumbnail_{item.ordinal:06d}.png"
            write_png(target, thumbnail(gray))
        except (OSError, ValueError, UnsupportedInputError) as exc:
            failures += 1
            ctx.emit("warning", code="preview_image_unreadable", ordinal=item.ordinal, message=str(exc))
            continue
        ctx.emit("artifact", role="preview_thumbnail", path=str(target), ordinal=item.ordinal,
                 sha256=digest, width=gray.shape[1], height=gray.shape[0])
        if stream is None:
            stream = {"filename": f"{len(params['image_paths'])} PNG images", "input_size": size,
                      "input_kind": "image_set", "width": gray.shape[1], "height": gray.shape[0],
                      "reported_frames": len(params["image_paths"]), "nominal_fps": None,
                      "container_duration_ms": None, "codec_pixel_format": "png_collection"}
        ctx.progress("Loading source images", count + 1, len(gallery.images))
    estimate = ({b: resource_estimate(stream["width"], stream["height"], stream["reported_frames"], size,
                                     params.get("analysis_output") or out, b) for b in ("standard", "deep")}
                if stream else {})
    ctx.emit("result", status="needs_review" if failures else "complete", gallery=True,
             displayed=len(gallery.images) - failures, failed=failures, ignored=len(gallery.ignored),
             stream=stream, estimate=estimate)
    return protocol.EXIT_NEEDS_REVIEW if failures else protocol.EXIT_COMPLETE


def run_analyze(ctx: JobContext) -> int:
    """Auto Standard/Deep analysis and fusion into a verified package (r3 §6.1). No fixed frames/crop/reference."""
    from iris_core.orchestrator import run_auto, validate_user_constraints

    job = ctx.job
    params = job.get("params", {})
    budget = params.get("budget", "standard")
    output_mode = params.get("output_mode")
    working = None
    if budget not in ("standard", "deep"):
        ctx.emit("error", code="bad_parameter", message=f"unknown budget {budget!r}")
        ctx.emit("result", status="failed")
        return protocol.EXIT_FAILED
    try:
        if output_mode is not None and output_mode not in ("full", "compact"):
            raise ValueError("unknown output mode")
        if params.get("working_storage") is not None:
            from iris_core.package_storage import generation_workspace
            if not output_mode:
                raise ValueError("managed live storage requires a permanent ZIP output mode")
            working = generation_workspace(params["working_storage"])
        validate_user_constraints(params.get("user_constraints"))
        latest = params.get("latest_video", False)
        latest_images = params.get("latest_images", False)
        if type(latest) is not bool or type(latest_images) is not bool:
            raise ValueError("Automatic input mode flags must be boolean.")
        if latest and latest_images:
            raise ValueError("Choose one automatic input mode.")
        if (latest or latest_images) and params.get("image_paths"):
            raise ValueError("Explicit PNG selection cannot use automatic folder mode.")
        if (latest or latest_images) and (params.get("user_constraints") is not None or params.get("expected_input_sha256") is not None):
            raise ValueError("A constrained or hash-bound rerun must name its original inputs, not an automatic folder.")
    except (ValueError, OSError) as exc:
        ctx.emit("error", code="bad_parameter", message=str(exc))
        ctx.emit("result", status="failed", reason="bad_parameter")
        return protocol.EXIT_FAILED
    export_receipt = None

    def published(r, processed_next: bool) -> None:
        # IRIS-039 P2.1: the verified package is announced at once, so it can be shown while its processed fusion
        # (derivative views, r3 §14.5) is built; the result event follows when the run has finished.
        from iris_core.verification_reuse import VerifiedPublication, publication_receipt

        nonlocal export_receipt
        receipt = publication_receipt(r.path)
        if output_mode and receipt is not None and (r.verification or {}).get("passed") is True:
            export_receipt = VerifiedPublication(Path(receipt["root"]), receipt["manifest_sha256"])
        if output_mode is None:
            ctx.emit("artifact", role="run_package", path=str(r.path), processed_pending=processed_next,
                     verification_receipt=receipt)

    input_path, expected_hash = job["input"], params.get("expected_input_sha256")
    image_set = None
    if params.get("image_paths"):
        from iris_core.image_inputs import PinnedImages
        input_path = image_set = PinnedImages.pin(params["image_paths"], ctx.check_cancel)
    if latest:
        from iris_core.run_inputs import prepare_latest_video

        selected = prepare_latest_video(input_path, cancel_check=ctx.check_cancel, progress=ctx.progress)
        input_path, expected_hash = str(selected.path), selected.sha256
        ctx.emit("log", message=f"Selected newest recording: {selected.path.name}",
                 input_selection={"path": input_path, "sha256": expected_hash, "mtime_ns": selected.snapshot.mtime_ns})
    if latest_images:
        from iris_core.capture_inputs import prepare_latest_images

        capture = prepare_latest_images(input_path, cancel_check=ctx.check_cancel, progress=ctx.progress)
        input_path = image_set = capture.images
        ctx.emit("log", message=f"Selected newest capture: {image_set.folder.name} ({len(image_set.sources)} PNG images)",
                 input_selection={"kind": "image_set", "path": str(image_set.folder), "sha256": image_set.sha256,
                                  "mtime_ns": capture.mtime_ns, "image_paths": [str(s.path) for s in image_set.sources]})
    lease, archive = None, None
    if output_mode and working is None:
        from iris_core.package_storage import StorageLease
        lease = StorageLease()
        ctx.emit("log", message=f"Managed working storage: {lease.path}")
        working = lease.path / "work"
    try:
        res = run_auto(input_path, working or job["output_dir"], {"budget": budget},
                       progress=lambda stage, done=None, total=None, **run: ctx.progress(stage, done, total, **run),
                       cancel_check=ctx.check_cancel, user_constraints=params.get("user_constraints"),
                       expected_input_sha256=expected_hash, on_published=published)
        if output_mode and res.path is not None:
            from iris_core.package_archive import publish_archive
            ctx.check_cancel()
            if res.summary.get("processed_views_error"):
                raise RuntimeError("Required processed results were not completed: " + res.summary["processed_views_error"])
            target = Path(job["output_dir"]) / (Path(res.path).name + f"-{output_mode}.zip")
            archive = publish_archive(res.path, target, output_mode, cancel_check=ctx.check_cancel, progress=ctx.progress,
                                      verified_publication=export_receipt)
            if image_set:
                image_set.check(ctx.check_cancel)
            if lease:
                lease.archived(target)
        elif lease:
            lease.release(discard=True)
    except BaseException:
        if working:
            ctx.emit("warning", code="recoverable_work", recovery_path=str(working.parent),
                     message=f"The run did not finish successfully. Completed work remains recoverable in {working.parent}")
        raise
    finally:
        if lease:
            lease.release()
    if res.path is None:
        if res.status.get("job_status") == "failed":  # resource problem: explained, nothing published
            failure = res.status.get("failure", {})
            ctx.emit("error", code=failure.get("kind", "failed"), message=failure.get("message", ""))
            ctx.emit("result", status="failed", reason=failure.get("kind"), timings=res.timings)
            return protocol.EXIT_FAILED
        ctx.emit("result", status=res.status["job_status"], review_request=res.status.get("review_request"), timings=res.timings)
        return protocol.EXIT_NEEDS_REVIEW
    for v in ([] if archive else res.summary.get("processed_views", [])):  # archive owns all produced variants
        ctx.emit("artifact", role="view", path=str(Path(res.path) / v["path"]), preset=v["preset"], view_id=v["view_id"])
    if res.summary.get("processed_views_error"):
        ctx.emit("warning", code="processed_views_not_built",
                 message="The package is complete and verified, but the processed fusion views were not built: "
                         f"{res.summary['processed_views_error']}. They can be created later from the package.")
    live = {}
    if archive and params.get("working_storage"):
        from iris_core.verification_reuse import publication_receipt
        live = {"live_package": str(res.path), "verification_receipt": publication_receipt(res.path)}
    ctx.emit("result", **live, status=res.status["job_status"], source_verification=res.status["source_verification"],
             alignment_status=res.status["alignment_status"], selection_status=res.status["selection_status"],
             summary=res.summary, timings=res.timings, **({"package_zip": archive["zip"], "archive": archive}
                                                         if archive else {"package": str(res.path)}))
    if res.status["job_status"] == "failed":
        return protocol.EXIT_FAILED
    return protocol.EXIT_NEEDS_REVIEW if res.status["job_status"] == "needs_review" else protocol.EXIT_COMPLETE


def run_verify(ctx: JobContext) -> int:
    from iris_core.verify import verify_run

    params = ctx.job.get("params", {})
    scope = params.get("scope", "canonical")
    ctx.progress("verifying: re-decoding the original movie, then the canonical checks" if scope == "original"
                 else "verifying the canonical sources", 0, 1)
    report = verify_run(params["run"], scope, params.get("movie"),
                        progress=lambda stage, done=None, total=None: ctx.progress(stage, done, total))
    ctx.emit("result", status="complete" if report["passed"] else "failed", verification=report)
    return protocol.EXIT_COMPLETE if report["passed"] else protocol.EXIT_FAILED


def run_export(ctx: JobContext) -> int:
    """Write the package ZIP outside the run folder, then re-open it and check every member (IRIS-017)."""
    from iris_core.export import export_zip

    params = ctx.job.get("params", {})
    if params.get("output_mode") is not None:
        from iris_core.package_archive import publish_archive
        report = publish_archive(params["run"], params["zip"], params["output_mode"],
                                 cancel_check=ctx.check_cancel, progress=ctx.progress)
    else:
        report = export_zip(params["run"], params["zip"], cancel_check=ctx.check_cancel,
                            progress=lambda stage, done=None, total=None: ctx.progress(stage, done, total))
    if report["passed"]:
        ctx.emit("artifact", role="export_zip", path=report["zip"])
    ctx.emit("result", status="complete" if report["passed"] else "failed", export=report)
    return protocol.EXIT_COMPLETE if report["passed"] else protocol.EXIT_FAILED


def run_enhance(ctx: JobContext) -> int:
    """Create a NUMERICAL_VIEW derivative (views/) of one product; parents are never modified (r3 §14; I07).

    Params select one of: ``presets`` (the processed fusion presets of the composite, r3 §14.5), ``adopt`` (save a
    previewed processed view: {"staged_root", "view_id"}), ``processing`` (a processed view, written to ``preview_dir``
    when given, else into the package), or the viewing-aid fields (gamma, clahe, unsharp, advanced)."""
    from iris_core import processing as proc
    from iris_core.enhance import EnhanceError, ViewParams, create_view

    p = ctx.job.get("params", {})
    say = lambda msg, done=None, total=None: ctx.progress(msg, done, total)  # noqa: E731
    try:
        if p.get("presets"):
            recs = proc.create_processed_fusion(p["run"], tuple(p["presets"]), cancel_check=ctx.check_cancel, progress=say)
            for rec in recs:
                ctx.emit("artifact", role="view", path=str(Path(p["run"]) / rec["output"]["path"]), preset=rec["preset"],
                         view_id=rec["view_id"])
            ctx.emit("result", status="complete", views=recs)
            return protocol.EXIT_COMPLETE
        if p.get("adopt"):
            rec = proc.adopt_view(p["run"], p["adopt"]["staged_root"], p["adopt"]["view_id"])
        elif p.get("processing") is not None:
            rec = proc.create_processed_view(p["run"], p["product"], proc.ProcessParams.from_json(p["processing"]),
                                             out_dir=p.get("preview_dir"), cancel_check=ctx.check_cancel, progress=say,
                                             keep_base=bool(p.get("preview_dir")))  # instant display changes ([r3-D4])
        else:
            rec = create_view(p["run"], p["product"], ViewParams(gamma=p.get("gamma"), clahe=p.get("clahe"),
                                                                  unsharp=p.get("unsharp"), advanced=bool(p.get("advanced"))))
    except EnhanceError as exc:  # includes processing.ProcessError: refused parameters, explained
        ctx.emit("error", code="bad_parameter", message=str(exc))
        ctx.emit("result", status="failed", reason="bad_parameter")
        return protocol.EXIT_FAILED
    base = Path(p["preview_dir"]) if p.get("preview_dir") and not p.get("adopt") else Path(p["run"])
    ctx.emit("artifact", role="view", path=str(base / rec["output"]["path"]))
    ctx.emit("result", status="complete", view=rec, preview=bool(p.get("preview_dir")) and not p.get("adopt"))
    return protocol.EXIT_COMPLETE


def run_layout(ctx: JobContext) -> int:
    """Reference-only P1A jobs; no primary-package writes or algorithm work in the GUI."""
    from iris_core.layout_alignment import AlignmentSettings, create_alignment, load_session

    p = ctx.job.get("params", {})
    try:
        if ctx.job["kind"] == "layout_open":
            if set(p) != {"session"}:
                raise ValueError("layout_open requires exactly session")
            ctx.progress("Checking saved session assets and parents")
            result = {"path": str(Path(p["session"]).resolve()),
                      "record": load_session(p["session"], cancel_check=ctx.check_cancel)}
        else:
            if set(p) != {"run", "reference", "settings", "movie"}:
                raise ValueError("layout_align requires exactly run, reference, settings and movie")
            result = create_alignment(p["run"], p["reference"], ctx.job["output_dir"],
                                      AlignmentSettings.from_json(p["settings"]), movie=p["movie"],
                                      cancel_check=ctx.check_cancel, progress=ctx.progress)
    except (ValueError, OSError) as exc:
        ctx.emit("error", code="layout_refused", message=str(exc))
        ctx.emit("result", status="failed", reason="layout_refused")
        return protocol.EXIT_FAILED
    ctx.emit("artifact", role="layout_session", path=result["path"])
    ctx.emit("result", status="complete", alignment=result)
    return protocol.EXIT_COMPLETE


HANDLERS = {"probe": run_probe, "analyze": run_analyze, "verify": run_verify, "export": run_export, "enhance": run_enhance,
            "layout_align": run_layout, "layout_open": run_layout}


def run_job(job: dict[str, Any], stdout: TextIO | None = None, stdin: TextIO | None = None) -> int:
    code = _run_job(job, stdout, stdin)
    if job.get("kind") == "analyze":  # after any exception has been fully handled: release and remove leftovers
        from iris_core.orchestrator import sweep_scratch

        sweep_scratch(job["output_dir"])
    return code


def _run_job(job: dict[str, Any], stdout: TextIO | None = None, stdin: TextIO | None = None) -> int:
    ctx = JobContext(job, stdout)
    if stdin is not None:
        threading.Thread(target=_listen_for_commands, args=(ctx, stdin), daemon=True).start()
    ctx.emit("started", kind=job["kind"], app_version=__version__)
    handler = HANDLERS.get(job["kind"])
    if handler is None:
        ctx.emit("error", code="not_implemented", message=f"job kind {job['kind']!r} is not implemented in this build")
        ctx.emit("result", status="failed")
        return protocol.EXIT_FAILED
    try:
        return handler(ctx)
    except Cancelled:
        ctx.emit("result", status="cancelled")
        return protocol.EXIT_CANCELLED
    except UnsupportedInputError as exc:
        ctx.emit("error", code=exc.code, message=exc.message)
        ctx.emit("result", status="failed", reason=exc.code)
        return protocol.EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - report every failure as an event, never a silent crash
        ctx.emit("error", code="internal_error", message=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc(limit=8))
        ctx.emit("result", status="failed", reason="internal_error")
        return protocol.EXIT_FAILED


WORKER_MUTEX = "IRISFusion.WorkerMutex"  # the installer refuses to upgrade/uninstall while a job holds this


def _hold_worker_mutex():
    if sys.platform == "win32":
        import ctypes

        return ctypes.windll.kernel32.CreateMutexW(None, False, WORKER_MUTEX)
    return None


def worker_main(job_path: str) -> int:
    _mutex = _hold_worker_mutex()  # noqa: F841 - held for the lifetime of the process
    try:
        job = protocol.read_job(job_path)
    except (OSError, ValueError) as exc:
        sys.stdout.write(protocol.encode_event("error", "unknown", code="bad_job", message=str(exc)) + "\n")
        sys.stdout.flush()
        return protocol.EXIT_BAD_JOB
    return run_job(job, sys.stdout, sys.stdin)
