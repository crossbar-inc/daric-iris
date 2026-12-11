"""``iris-cli``: automation entry point over the same core as the GUI (r3 §16.3). No Repro Mode exists."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from iris_core import __version__, protocol


def _cmd_worker(args: argparse.Namespace) -> int:
    from iris_worker.main import worker_main

    return worker_main(args.job)


def _abs(p: str) -> str:
    return str(Path(p).resolve())  # jobs take absolute paths; the command line accepts relative ones


def _ints(text: str, n: int | None = None) -> list[int]:
    try:
        vals = [int(v) for v in text.replace(" ", "").split(",") if v != ""]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from exc
    if n is not None and len(vals) != n:
        raise argparse.ArgumentTypeError(f"expected {n} comma-separated integers, got {text!r}")
    return vals


def _interval(text: str) -> list[float]:
    try:
        a, b = (float(v) for v in text.replace(" ", "").split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected START,END in seconds, got {text!r}") from exc
    return [a, b]


def _constraints(args: argparse.Namespace) -> dict:
    """Advanced overrides as constraints on a full Auto rerun (r3 §2.2, §2.4); the run is recorded as user_adjusted."""
    uc: dict = {}
    if args.exclude:
        uc["exclude"] = sorted({o for chunk in args.exclude for o in chunk})
    if args.roi is not None:
        uc["roi"] = args.roi
    if args.roi_frame is not None:
        uc["roi_frame"] = args.roi_frame
    if args.reference is not None:
        uc["reference"] = args.reference
    if args.time_interval is not None:
        uc["time_interval_ms"] = [round(args.time_interval[0] * 1000.0, 3), round(args.time_interval[1] * 1000.0, 3)]
    return uc


def _cmd_probe(args: argparse.Namespace) -> int:
    from iris_worker.main import run_job

    params: dict = {}
    if args.preview_only:
        params["preview_only"] = True
    if args.analysis_output:
        params["analysis_output"] = _abs(args.analysis_output)
    if args.frame is not None:
        params["frame_ordinal"] = args.frame
    job = protocol.new_job("probe", _abs(args.input), _abs(args.output), **params)
    return run_job(job, sys.stdout, None)


def _cmd_analyze(args: argparse.Namespace) -> int:
    from iris_worker.main import run_job

    params: dict = {"budget": args.budget}
    if args.images:
        params["image_paths"] = [_abs(p) for p in args.images]
    if args.latest_images_folder:
        params["latest_images"] = True
    if args.output_mode:
        params["output_mode"] = args.output_mode
    if args.expected_sha256:
        params["expected_input_sha256"] = args.expected_sha256.lower()
    uc = _constraints(args)
    if uc:
        params["user_constraints"] = uc
    source = args.images[0] if args.images else args.latest_images_folder or args.input
    job = protocol.new_job("analyze", _abs(source), _abs(args.output), **params)
    return run_job(job, sys.stdout, None)


def _cmd_verify(args: argparse.Namespace) -> int:
    from iris_core.verify import verify_run

    report = verify_run(args.run, args.scope, args.movie)
    print(json.dumps({"status": report["status"], "scope": report["verification_scope"], "claim": report["claim"],
                      "counts": report["counts"], "failed_checks": [c for c in report["checks"] if not c["passed"]]}, indent=1))
    return 0 if report["passed"] else 2


def _cmd_export(args: argparse.Namespace) -> int:
    from iris_core.export import export_zip

    if args.mode:
        from iris_core.package_archive import publish_archive
        report = publish_archive(args.run, args.zip, args.mode)
    else:
        report = export_zip(args.run, args.zip)
    print(json.dumps(report, indent=1))
    return 0 if report["passed"] else 2


def _processing(args: argparse.Namespace) -> dict | None:
    """The processed-tier options of ``enhance`` (r3 §14.5), or None when only viewing-aid options were given."""
    d: dict = {}
    if args.group_mean:
        d["group_mean"] = True
    if args.nlm_h is not None:
        d["nlm"] = {"h": args.nlm_h, "template_px": args.nlm_template, "search_px": args.nlm_search}
    if args.harmonize:
        d["harmonize"] = {"feather_px": args.feather_px, "fit_band_px": args.fit_band_px,
                          "max_relative_offset_px": args.max_relative_offset}
    if args.deconvolve:
        sigma = None if args.blur_sigma == "auto" else float(args.blur_sigma)
        d["deconvolve"] = ({"method": "wiener", "sigma": sigma, "k": args.wiener_k} if args.deconvolve == "wiener"
                           else {"method": "richardson_lucy", "sigma": sigma, "iterations": args.rl_iterations})
    return d or None


def _cmd_enhance(args: argparse.Namespace) -> int:
    from iris_core.enhance import EnhanceError, ViewParams, create_view
    from iris_core.processing import ProcessParams, create_processed_view

    unsharp = None if args.amount is None else {"amount": args.amount, "sigma": args.sigma, "threshold": args.threshold}
    clahe = None if args.clahe_clip is None else {"clip_limit": args.clahe_clip, "tile_px": args.clahe_tile}
    proc = _processing(args)
    try:
        if proc is None:
            rec = create_view(args.run, args.product, ViewParams(gamma=args.gamma, clahe=clahe, unsharp=unsharp,
                                                                  advanced=args.advanced))
        else:
            rec = create_processed_view(args.run, args.product, ProcessParams(**proc, gamma=args.gamma, clahe=clahe,
                                                                              unsharp=unsharp, advanced=args.advanced))
    except EnhanceError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps({"view": rec["view_id"], "class": rec["class"], "label": rec.get("label"), "output": rec["output"],
                      "operation_order": rec.get("operation_order"), "statistics": rec["statistics"]}, indent=1))
    return 0


def _cmd_process(args: argparse.Namespace) -> int:
    from iris_core.enhance import EnhanceError
    from iris_core.processing import create_processed_fusion

    presets = ("gentle", "strong") if args.preset == "both" else (args.preset,)
    try:
        recs = create_processed_fusion(args.run, presets)
    except EnhanceError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps([{"view": r["view_id"], "preset": r["preset"], "label": r["label"], "output": r["output"],
                       "operation_order": r["operation_order"], "deconvolution_sigma_px": r.get("deconvolution", {}).get("sigma_px"),
                       "statistics": r["statistics"]} for r in recs], indent=1))
    return 0


def _cmd_version(args: argparse.Namespace) -> int:
    import cv2
    import numpy

    from iris_core.evidence import source_state

    print(json.dumps({"iris_fusion": __version__, "opencv": cv2.__version__, "numpy": numpy.__version__,
                      "python": sys.version.split()[0], "frozen": bool(getattr(sys, "frozen", False)),
                      "source_state": source_state()}))
    return 0


def _cmd_layout(args: argparse.Namespace) -> int:
    from iris_worker.main import run_job

    if args.command == "layout-open":
        job = protocol.new_job("layout_open", None, _abs(args.session), session=_abs(args.session))
    else:
        with open(args.settings, encoding="utf-8") as f:
            settings = json.load(f)
        job = protocol.new_job("layout_align", None, _abs(args.output), run=_abs(args.run), reference=_abs(args.reference),
                               settings=settings, movie=_abs(args.movie) if args.movie else None)
    return run_job(job, sys.stdout, None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="iris-cli", description="IRIS Fusion command-line interface")
    sub = p.add_subparsers(dest="command", required=True)
    la = sub.add_parser("layout-align", help="experimental PNG-reference overlay outside the primary run (P1A)")
    la.add_argument("--run", required=True)
    la.add_argument("--reference", required=True, help="layer PNG, never a canonical source")
    la.add_argument("--settings", required=True, help="strict iris.layout-settings.v1 JSON")
    la.add_argument("--movie", help="verify this original movie as well as canonical sources")
    la.add_argument("--output", required=True, help="session output directory outside the source run")
    la.set_defaults(func=_cmd_layout)
    lo = sub.add_parser("layout-open", help="check saved alignment assets, settings and unchanged parent identities")
    lo.add_argument("--session", required=True)
    lo.set_defaults(func=_cmd_layout)
    w = sub.add_parser("worker", help="run a job file (used by the desktop application)")
    w.add_argument("--job", required=True, help="absolute path of a validated job JSON file")
    w.set_defaults(func=_cmd_worker)
    pr = sub.add_parser("probe", help="decode an input and save one canonical frame (installation check)")
    pr.add_argument("--input", required=True)
    pr.add_argument("--output", default=str(Path(tempfile.gettempdir()) / "iris-probe"))
    pr.add_argument("--preview-only", action="store_true",
                    help="stop at the first frame with visible content (the GUI's source preview)")
    pr.add_argument("--frame", type=int, default=None, metavar="ORDINAL",
                    help="decode up to this frame and save it (e.g. the best screened frame named by a review)")
    pr.add_argument("--analysis-output", default=None, metavar="FOLDER",
                    help="output folder an analysis would use, for the resource estimate (default: --output)")
    pr.set_defaults(func=_cmd_probe)
    an = sub.add_parser("analyze", help="Auto analysis and fusion into a verified run package")
    source = an.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="source movie")
    source.add_argument("--images", nargs="+", help="PNG files from one capture (natural filename order)")
    source.add_argument("--latest-images-folder",
                        help="parent folder: use PNG files in the immediate subfolder with the highest four-digit prefix (NNNN_)")
    an.add_argument("--output", required=True)
    an.add_argument("--budget", choices=("standard", "deep"), default="standard")
    an.add_argument("--output-mode", choices=("full", "compact"), default=None,
                    help="permanent verified ZIP output; omitted retains the legacy full-folder CLI workflow")
    an.add_argument("--expected-sha256", default=None, metavar="HEX",
                    help="refuse the input unless its SHA-256 matches (a rerun of a published package's recording)")
    adv = an.add_argument_group("advanced overrides (constraints on a full Auto rerun; recorded as user_adjusted)")
    adv.add_argument("--roi", type=lambda t: _ints(t, 4), metavar="X0,Y0,X1,Y1",
                     help="region of interest in native pixels (half-open), in the raster of --roi-frame")
    adv.add_argument("--roi-frame", type=int, metavar="ORDINAL",
                     help="decoded frame whose raster the ROI uses (default: the automatic anchor frame)")
    adv.add_argument("--exclude", type=_ints, action="append", metavar="ORDINALS",
                     help="decoded frame ordinals to leave out, comma-separated (may repeat)")
    adv.add_argument("--reference", type=int, metavar="ORDINAL",
                     help="preferred alignment reference; refused with a reason if it cannot be used")
    adv.add_argument("--time-interval", type=_interval, metavar="START,END",
                     help="presentation-time interval in seconds (inclusive); frames outside it are left out")
    an.set_defaults(func=_cmd_analyze)
    ve = sub.add_parser("verify", help="independently verify a run package")
    ve.add_argument("--run", required=True)
    ve.add_argument("--scope", choices=("canonical", "original"), default="canonical")
    ve.add_argument("--movie", default=None, help="original movie for scope 'original' when it is not embedded")
    ve.set_defaults(func=_cmd_verify)
    ex = sub.add_parser("export", help="export a verified run package as a ZIP (written outside the run folder)")
    ex.add_argument("--run", required=True)
    ex.add_argument("--zip", required=True, help="destination .zip path; an existing file is never overwritten")
    ex.add_argument("--mode", choices=("full", "compact"), default=None, help="full or lightweight review ZIP, including original video")
    ex.set_defaults(func=_cmd_export)
    en = sub.add_parser("enhance", help="create a labelled viewing derivative (NUMERICAL_VIEW) of one product")
    en.add_argument("--run", required=True)
    en.add_argument("--product", required=True, metavar="NAME",
                    help="reference, consensus, best_region, or an appearance-group view such as group_consensus_g0")
    en.add_argument("--amount", type=float, default=None, help="unsharp amount (enables sharpening)")
    en.add_argument("--sigma", type=float, default=1.0, help="unsharp sigma in native pixels")
    en.add_argument("--threshold", type=float, default=2.0 / 255.0, help="unsharp soft threshold (0..1 scale)")
    en.add_argument("--gamma", type=float, default=None)
    en.add_argument("--clahe-clip", type=float, default=None)
    en.add_argument("--clahe-tile", type=int, default=128)
    en.add_argument("--advanced", action="store_true", help="allow values outside the normal ranges (labelled)")
    pt = en.add_argument_group("processed tier (r3 §14.5): any of these makes a processed view with multi-frame lineage")
    pt.add_argument("--group-mean", action="store_true",
                    help="noise reduction: mean of the aligned frames of one appearance group per pixel (never across groups)")
    pt.add_argument("--nlm-h", type=float, default=None, metavar="DN", help="OpenCV non-local means strength (enables it)")
    pt.add_argument("--nlm-template", type=int, default=7, metavar="PX")
    pt.add_argument("--nlm-search", type=int, default=21, metavar="PX")
    pt.add_argument("--harmonize", action="store_true", help="seam harmonization of the best-region composite")
    pt.add_argument("--feather-px", type=int, default=8, help="feathering half-width at seams (0 = none)")
    pt.add_argument("--fit-band-px", type=int, default=16, help="overlap band for the gain/offset fit")
    pt.add_argument("--max-relative-offset", type=float, default=1.0, metavar="PX",
                    help="seams whose sources' relative offset exceeds this stay hard")
    pt.add_argument("--deconvolve", choices=("wiener", "richardson_lucy"), default=None, help="classical deblurring")
    pt.add_argument("--blur-sigma", default="auto", metavar="PX|auto", help="Gaussian PSF radius, or estimate it (default)")
    pt.add_argument("--wiener-k", type=float, default=0.02, help="Wiener noise-to-signal constant")
    pt.add_argument("--rl-iterations", type=int, default=15, help="Richardson-Lucy iterations")
    en.set_defaults(func=_cmd_enhance)
    pc = sub.add_parser("process", help="create the processed fusion (gentle and/or strong preset) of a run package")
    pc.add_argument("--run", required=True)
    pc.add_argument("--preset", choices=("standard", "gentle", "strong", "both"), default="standard")
    pc.set_defaults(func=_cmd_process)
    v = sub.add_parser("version", help="print component versions")
    v.set_defaults(func=_cmd_version)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
