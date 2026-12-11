"""Experimental PNG-reference alignment. Never renders or modifies a primary product.

Coordinates are native pixel centers (integer x/y). Only reference display assets are warped.
Sessions live outside source packages; they are not verified chip-inspection reports or image exports.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import shutil
import struct
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import runtime
from .evidence import source_state
from .hashing import file_sha256
from .imageio import PNG_SIGNATURE, atomic_write_bytes, png_chunk_types, read_png

SETTINGS_SCHEMA = "iris.layout-settings.v1"
SESSION_SCHEMA = "iris.layout-session.v1"
MAX_PNG_BYTES = 128 * 2**20
MAX_PIXELS = 16_000_000
MAX_LANDMARKS = 100
ASSETS = ("source.png", "valid.png", "reference.png", "overlay.png", "edges.png", "invalid.png")
CLAIM = "Overlay review only. No chip-consistency, layer-visibility or authenticity verdict."


def _object(value: Any, keys: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name}: expected exactly {sorted(keys)}")
    return value


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name}: expected finite number in [{low}, {high}]")
    return float(value)


@dataclasses.dataclass(frozen=True)
class Landmark:
    name: str
    reference: tuple[float, float]
    source: tuple[float, float]
    role: str

    @classmethod
    def from_json(cls, value: Any) -> Landmark:
        v = _object(value, {"name", "reference", "source", "role"}, "landmark")
        if not isinstance(v["name"], str) or not 1 <= len(v["name"]) <= 80 or v["role"] not in ("fit", "check"):
            raise ValueError("landmark needs a short name and fit/check role")
        pairs = []
        for k in ("reference", "source"):
            if not isinstance(v[k], list) or len(v[k]) != 2:
                raise ValueError(f"{k}: expected [x, y]")
            pairs.append(tuple(_number(x, 0, MAX_PIXELS, k) for x in v[k]))
        return cls(v["name"], pairs[0], pairs[1], v["role"])


@dataclasses.dataclass(frozen=True)
class AlignmentSettings:
    product: str = "reference"
    label: str = "Layer PNG (unqualified reference)"
    crop: tuple[int, int, int, int] | None = None
    rotation: int = 0
    mirror: bool = False
    mode: str = "manual"
    scale: float = 1.0
    angle: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    background: str = "white"
    white_threshold: int = 245
    tolerance_px: float = 8.0
    landmarks: tuple[Landmark, ...] = ()

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["schema"] = SETTINGS_SCHEMA
        # JSON containers deliberately remain lists for strict round trips.
        return json.loads(json.dumps(d, allow_nan=False))

    @classmethod
    def from_json(cls, value: Any) -> AlignmentSettings:
        v = _object(value, {f.name for f in dataclasses.fields(cls)} | {"schema"}, "settings")
        if v["schema"] != SETTINGS_SCHEMA:
            raise ValueError("unsupported settings schema")
        for k in ("product", "label"):
            if not isinstance(v[k], str) or not 1 <= len(v[k]) <= 160:
                raise ValueError(f"{k}: expected a short string")
        if v["mode"] not in ("manual", "landmarks") or v["background"] not in ("white", "opaque", "alpha"):
            raise ValueError("unsupported fitting or background mode")
        if type(v["mirror"]) is not bool or type(v["rotation"]) is not int or v["rotation"] not in (0, 90, 180, 270):
            raise ValueError("orientation requires a boolean mirror and clockwise 0/90/180/270 rotation")
        crop = v["crop"]
        if crop is not None:
            if not isinstance(crop, list) or len(crop) != 4 or any(type(x) is not int for x in crop):
                raise ValueError("crop requires four integers")
            if not (0 <= crop[0] < crop[2] <= MAX_PIXELS and 0 <= crop[1] < crop[3] <= MAX_PIXELS):
                raise ValueError("invalid half-open crop")
            crop = tuple(crop)
        if type(v["white_threshold"]) is not int or not 0 <= v["white_threshold"] <= 255:
            raise ValueError("white_threshold must be an integer 0..255")
        if not isinstance(v["landmarks"], list) or len(v["landmarks"]) > MAX_LANDMARKS:
            raise ValueError("too many landmarks")
        points = tuple(Landmark.from_json(x) for x in v["landmarks"])
        if len({p.name for p in points}) != len(points):
            raise ValueError("landmark names must be unique")
        return cls(product=v["product"], label=v["label"], crop=crop, rotation=v["rotation"], mirror=v["mirror"],
                   mode=v["mode"], scale=_number(v["scale"], .001, 1000, "scale"),
                   angle=_number(v["angle"], -15, 15, "fine angle"), tx=_number(v["tx"], -MAX_PIXELS, MAX_PIXELS, "tx"),
                   ty=_number(v["ty"], -MAX_PIXELS, MAX_PIXELS, "ty"), background=v["background"],
                   white_threshold=v["white_threshold"], tolerance_px=_number(v["tolerance_px"], .01, 1000, "tolerance"),
                   landmarks=points)


def png_dimensions(path: Path) -> tuple[int, int]:
    if path.stat().st_size > MAX_PNG_BYTES:
        raise ValueError("reference PNG exceeds the 128 MiB file limit")
    with path.open("rb") as f:
        head = f.read(33)
    if len(head) != 33 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise ValueError("expected a PNG with IHDR")
    w, h = struct.unpack(">II", head[16:24])
    if not w or not h or w * h > MAX_PIXELS:
        raise ValueError("PNG exceeds the 16 MP experimental limit")
    if head[24] not in (1, 2, 4, 8):
        raise ValueError("only PNG bit depths up to 8 are supported")
    return w, h


def load_reference(path: Path, settings: AlignmentSettings) -> np.ndarray:
    w, h = png_dimensions(path)
    data = path.read_bytes()
    if b"acTL" in png_chunk_types(data):
        raise ValueError("animated reference PNGs are unsupported")
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint8 or a.shape[:2] != (h, w):
        raise ValueError("unsupported reference PNG encoding")
    has_alpha = a.ndim == 3 and a.shape[2] == 4
    if settings.background == "alpha" and not has_alpha:
        raise ValueError("alpha background selected but this PNG has no alpha channel")
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGRA)
    elif a.shape[2] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
    elif not has_alpha:
        raise ValueError("unsupported reference channels")
    if settings.background == "opaque":
        a[:, :, 3] = 255
    elif settings.background == "white":
        a[np.all(a[:, :, :3] >= settings.white_threshold, axis=2), 3] = 0
    x0, y0, x1, y1 = settings.crop or (0, 0, w, h)
    if x1 > w or y1 > h:
        raise ValueError("crop exceeds reference dimensions")
    a[:y0, :, 3] = 0
    a[y1:, :, 3] = 0
    a[:, :x0, 3] = 0
    a[:, x1:, 3] = 0
    return a


def orientation_matrix(crop: tuple[int, int, int, int], rotation: int, mirror: bool) -> np.ndarray:
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    c = np.array([[1., 0, -x0], [0, 1, -y0], [0, 0, 1]])
    m = np.array([[-1., 0, w - 1], [0, 1, 0], [0, 0, 1]]) if mirror else np.eye(3)
    r = {0: np.eye(3), 90: np.array([[0., -1, h - 1], [1, 0, 0], [0, 0, 1]]),
         180: np.array([[-1., 0, w - 1], [0, -1, h - 1], [0, 0, 1]]),
         270: np.array([[0., 1, 0], [-1, 0, w - 1], [0, 0, 1]])}[rotation]
    return r @ m @ c


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.column_stack((points, np.ones(len(points)))) @ matrix[:2].T


def _fit(points: tuple[Landmark, ...], coarse: np.ndarray) -> tuple[np.ndarray, float, float]:
    selected = [p for p in points if p.role == "fit"]
    if len(selected) < 3:
        raise ValueError("at least three non-collinear fit landmarks are needed to fit")
    x = transform_points(np.array([p.reference for p in selected]), coarse)
    y = np.array([p.source for p in selected])
    if np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-6) < 2 or np.linalg.matrix_rank(y - y.mean(axis=0), tol=1e-6) < 2:
        raise ValueError("fit landmarks are collinear or duplicated")
    design = np.zeros((2 * len(x), 4))
    design[::2] = np.column_stack((x[:, 0], -x[:, 1], np.ones(len(x)), np.zeros(len(x))))
    design[1::2] = np.column_stack((x[:, 1], x[:, 0], np.zeros(len(x)), np.ones(len(x))))
    a, b, tx, ty = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    scale, angle = math.hypot(a, b), math.degrees(math.atan2(b, a))
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]]) @ coarse, scale, angle


def solve_alignment(settings: AlignmentSettings, reference_size: tuple[int, int], source_size: tuple[int, int]) -> dict:
    w, h = reference_size
    sw, sh = source_size
    crop = settings.crop or (0, 0, w, h)
    if crop[2] > w or crop[3] > h:
        raise ValueError("crop exceeds reference")
    for p in settings.landmarks:
        if not (crop[0] <= p.reference[0] < crop[2] and crop[1] <= p.reference[1] < crop[3]):
            raise ValueError(f"landmark {p.name} is outside the reference crop")
        if not (0 <= p.source[0] < sw and 0 <= p.source[1] < sh):
            raise ValueError(f"landmark {p.name} is outside the source")
    coarse = orientation_matrix(crop, settings.rotation, settings.mirror)
    a = settings.scale * math.cos(math.radians(settings.angle))
    b = settings.scale * math.sin(math.radians(settings.angle))
    matrix = np.array([[a, -b, settings.tx], [b, a, settings.ty], [0, 0, 1]]) @ coarse
    candidates, reasons = [], []
    selected = None
    for mirror in (False, True):
        for rotation in (0, 90, 180, 270):
            c = {"rotation": rotation, "mirror": mirror, "admissible": False, "fit_rms_px": None,
                 "fine_angle_deg": None, "scale": None, "reason": None}
            try:
                m, scale, angle = _fit(settings.landmarks, orientation_matrix(crop, rotation, mirror))
                pts = [p for p in settings.landmarks if p.role == "fit"]
                residual = transform_points(np.array([p.reference for p in pts]), m) - np.array([p.source for p in pts])
                c.update(fit_rms_px=round(float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))), 6),
                         fine_angle_deg=round(angle, 6), scale=round(scale, 6))
                c["admissible"] = .001 <= scale <= 1000 and abs(angle) <= 15
                if not c["admissible"]:
                    c["reason"] = "outside scale/fine-angle bounds"
                if (rotation, mirror) == (settings.rotation, settings.mirror):
                    selected = c
                    if settings.mode == "landmarks" and c["admissible"]:
                        matrix = m
            except ValueError as exc:
                c["reason"] = str(exc)
            candidates.append(c)
    if settings.mode == "manual":
        reasons.append("manual preview; no landmark-supported fit claimed")
    elif selected is None or not selected["admissible"]:
        reasons.append("selected orientation cannot fit within the declared bounds; manual preview retained")
    nfit = sum(p.role == "fit" for p in settings.landmarks)
    ncheck = len(settings.landmarks) - nfit
    if nfit < 4 or ncheck < 2:
        reasons.append("need at least four fit and two held-out landmarks for provisional support")
    rows = []
    for p in settings.landmarks:
        prediction = transform_points(np.array([p.reference]), matrix)[0]
        error = float(np.linalg.norm(prediction - p.source))
        rows.append({"name": p.name, "role": p.role, "predicted": [round(float(v), 6) for v in prediction],
                     "error_px": round(error, 6)})
    metrics = {}
    for role in ("fit", "check"):
        errors = [r["error_px"] for r in rows if r["role"] == role]
        metrics[role] = {"count": len(errors), "rms_px": round(math.sqrt(sum(x*x for x in errors) / len(errors)), 6)
                         if errors else None, "max_px": max(errors) if errors else None}
        if errors and max(errors) > settings.tolerance_px:
            reasons.append(f"{role} residual exceeds the declared development tolerance")
    fits = [p for p in settings.landmarks if p.role == "fit"]
    if fits:
        xy = np.array([p.source for p in fits])
        # A conservative development guard, not a calibrated optical confidence score.
        if np.ptp(xy[:, 0]) < sw * .25 or np.ptp(xy[:, 1]) < sh * .25:
            reasons.append("fit landmarks do not span at least 25% of both source dimensions")
    plausible = [c for c in candidates if c["admissible"] and c["fit_rms_px"] <= settings.tolerance_px]
    if len(plausible) > 1:
        reasons.append("more than one orientation remains plausible for these correspondences")
    return {"mapping_direction": "original_reference_pixel_centers_to_source_product_pixel_centers",
            "matrix": matrix.tolist(), "status": "alignment_unresolved" if reasons else "provisional_landmark_support",
            "reasons": reasons, "metrics": metrics, "landmarks": rows, "candidates": candidates,
            "candidate_basis": "operator-supplied correspondences; not independent image-search evidence",
            "physical_consistency": "not_tested", "physical_scale": "unknown"}


def _save_color(path: Path, a: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("reference preview encoding failed")
    atomic_write_bytes(path, data.tobytes())


def _reference_layers(ref: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    overlay = cv2.warpAffine(ref, matrix[:2], size, flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    edge = cv2.Canny(cv2.cvtColor(ref[:, :, :3], cv2.COLOR_BGR2GRAY), 60, 120)
    edge[ref[:, :, 3] == 0] = 0
    edges = np.zeros_like(ref)
    edges[:, :, :3] = (0, 220, 255)
    edges[:, :, 3] = edge
    edges = cv2.warpAffine(edges, matrix[:2], size, flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return overlay, edges


def _invalid_layer(valid: np.ndarray) -> np.ndarray:
    h, w = valid.shape
    invalid = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.ogrid[:h, :w]
    stripes = ((xx + yy) // 4) % 2 == 0
    invalid[~valid & stripes] = (70, 70, 235, 255)
    invalid[~valid & ~stripes] = (35, 35, 35, 255)
    return invalid


def _safe_member(root: Path, name: Any) -> Path:
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
        raise ValueError("unsafe package member")
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("package member escapes the run")
    return p


def _snapshot(run: Path, reference: Path, movie: Path | None, cancel_check) -> dict[str, str]:
    index_path = run / "provenance/file_hashes.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index.get("files"), list) or len(index["files"]) > 4096:
        raise ValueError("unsupported source file-index size")
    files = [_safe_member(run, e["path"]) for e in index["files"]]
    files += [run / "manifest.json", index_path, reference]
    if movie is not None:
        files.append(movie)
    return {str(p.resolve()): file_sha256(p, cancel_check) for p in files}


def create_alignment(run_dir: str | Path, reference_path: str | Path, output_root: str | Path,
                     settings: AlignmentSettings, *, movie: str | Path | None = None, cancel_check=None, progress=None) -> dict:
    from .verify import verify_run

    runtime.configure()
    cv2.setNumThreads(1)
    settings = AlignmentSettings.from_json(settings.to_json())
    check = cancel_check or (lambda: None)
    say = progress or (lambda _: None)
    start = time.monotonic()
    run, reference, output = Path(run_dir).resolve(), Path(reference_path).resolve(), Path(output_root).resolve()
    original = Path(movie).resolve() if movie else None
    if output == run or output.is_relative_to(run):
        raise ValueError("alignment sessions must be outside the primary run")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    product = next((p for p in manifest["products"] if p["name"] == settings.product), None)
    if product is None or product["output_class"] not in ("SOURCE_REFERENCE", "SOURCE_COMPOSITE"):
        raise ValueError("select an existing primary source product")
    source_path, valid_path = (_safe_member(run, product[k]) for k in ("image", "valid"))
    rw, rh = png_dimensions(reference)
    sw, sh = png_dimensions(source_path)
    estimate = (rw * rh + sw * sh) * 48 + 256 * 2**20
    cap = runtime.memory_cap()
    if estimate > cap:
        raise ValueError(f"insufficient memory: estimated working buffers {estimate} exceed current cap {cap}")
    check()
    say("Verifying source package and recording immutable parents")
    before = _snapshot(run, reference, original, check)
    verification = verify_run(run, "original" if original else "canonical", original,
                              progress=lambda *_: check())
    if not verification["passed"]:
        raise ValueError("source verification failed; no alignment session created")
    check()
    if original and before[str(original)] != manifest["input"]["sha256"]:
        raise ValueError("selected movie does not match this source run")
    say("Fitting declared landmarks and rendering reference-only overlays")
    source, valid = read_png(source_path), read_png(valid_path) != 0
    ref = load_reference(reference, settings)
    if source.dtype != np.uint8 or valid.shape != source.shape:
        raise ValueError("unsupported source raster or validity shape")
    solution = solve_alignment(settings, (rw, rh), (sw, sh))
    for p in settings.landmarks:
        if not valid[int(p.source[1]), int(p.source[0])]:
            solution["status"] = "alignment_unresolved"
            solution["reasons"].append(f"landmark {p.name} lies on source-invalid pixels")
    matrix = np.array(solution["matrix"])
    check()
    overlay, edges = _reference_layers(ref, matrix, (sw, sh))
    invalid = _invalid_layer(valid)
    check()
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < estimate * 2:
        raise ValueError("insufficient scratch disk for the alignment session")
    sid = f"alignment_{uuid.uuid4().hex[:12]}"
    temp, final = output / f".partial-{sid}", output / sid
    temp.mkdir()
    try:
        for src, name in ((source_path, "source.png"), (valid_path, "valid.png"), (reference, "reference.png")):
            check()
            shutil.copyfile(src, temp / name)
        for name, array in (("overlay.png", overlay), ("edges.png", edges), ("invalid.png", invalid)):
            check()
            _save_color(temp / name, array)
        assets = {name: file_sha256(temp / name, check) for name in ASSETS}
        say("Checking unchanged inputs and publishing the review session")
        if before != _snapshot(run, reference, original, check):
            raise ValueError("input changed during alignment; result discarded")
        record = {"schema": SESSION_SCHEMA, "purpose": "reference_overlay_review_only", "session_id": sid,
                  "settings": settings.to_json(), "solution": solution, "assets": assets,
                  "parents": before, "locators": {"run": str(run), "reference": str(reference),
                                                  "movie": str(original) if original else None},
                  "source_verification": {"scope": verification["verification_scope"], "status": verification["status"],
                                          "counts": verification["counts"]},
                  "sizes": {"reference": [rw, rh], "source": [sw, sh]}, "build": source_state(),
                  "resources": {"working_estimate_bytes": estimate, "working_cap_bytes": cap,
                                "elapsed_s": round(time.monotonic() - start, 3), "opencv_threads": 1,
                                "opencl": False},
                  "claims": CLAIM}
        check()
        atomic_write_bytes(temp / "session.json", json.dumps(record, indent=2, allow_nan=False).encode("utf-8"))
        temp.rename(final)
    except BaseException:
        # Only this freshly created, known child is removed; never follow a supplied input path.
        if temp.parent == output and temp.name == f".partial-{sid}" and temp.is_dir():
            shutil.rmtree(temp)
        raise
    return {"path": str(final), "record": record}


def load_session(path: str | Path, *, cancel_check=None) -> dict:
    from .verify import verify_run

    runtime.configure()
    cv2.setNumThreads(1)
    root = Path(path).resolve()
    rec = json.loads((root / "session.json").read_text(encoding="utf-8"))
    _object(rec, {"schema", "purpose", "session_id", "settings", "solution", "assets", "parents", "locators",
                  "source_verification", "sizes", "build", "resources", "claims"}, "session")
    if rec["schema"] != SESSION_SCHEMA or rec["purpose"] != "reference_overlay_review_only":
        raise ValueError("unsupported session schema or purpose")
    if not isinstance(rec["session_id"], str) or not re.fullmatch(r"alignment_[0-9a-f]{12}", rec["session_id"]):
        raise ValueError("invalid session identity")
    if root.name != rec["session_id"]:
        raise ValueError("incomplete or renamed session; only atomically published session folders can reopen")
    if rec["claims"] != CLAIM:
        raise ValueError("unsupported session claim")
    settings = AlignmentSettings.from_json(rec["settings"])
    _object(rec["sizes"], {"reference", "source"}, "sizes")
    _object(rec["locators"], {"run", "reference", "movie"}, "locators")
    _object(rec["assets"], set(ASSETS), "assets")
    _object(rec["build"], {"git_commit", "git_dirty", "source"}, "build")
    build = rec["build"]
    if (build["git_commit"] is not None and
            (not isinstance(build["git_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", build["git_commit"]))):
        raise ValueError("invalid build commit")
    if build["git_dirty"] is not None and type(build["git_dirty"]) is not bool:
        raise ValueError("invalid build state")
    if not isinstance(build["source"], str) or len(build["source"]) > 160:
        raise ValueError("invalid build source")
    _object(rec["resources"], {"working_estimate_bytes", "working_cap_bytes", "elapsed_s", "opencv_threads", "opencl"}, "resources")
    for key in ("working_estimate_bytes", "working_cap_bytes", "elapsed_s"):
        _number(rec["resources"][key], 0, 2**63, key)
    if rec["resources"]["opencl"] is not False or rec["resources"]["opencv_threads"] != 1:
        raise ValueError("unsupported resource policy")
    _object(rec["source_verification"], {"scope", "status", "counts"}, "source verification")
    if rec["source_verification"]["status"] != "passed":
        raise ValueError("source verification was not passed")
    for key, value in rec["locators"].items():
        if value is None and key == "movie":
            continue
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("locators must be absolute paths")
    if not isinstance(rec["parents"], dict) or not rec["parents"] or len(rec["parents"]) > 4100:
        raise ValueError("invalid parent bindings")
    for name, digest in rec["parents"].items():
        if (not isinstance(name, str) or not Path(name).is_absolute() or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("invalid parent binding")
    for name, digest in rec["assets"].items():
        if file_sha256(root / name, cancel_check) != digest:
            raise ValueError(f"changed session asset: {name}")
    if list(png_dimensions(root / "reference.png")) != rec["sizes"]["reference"]:
        raise ValueError("reference size changed")
    if list(png_dimensions(root / "source.png")) != rec["sizes"]["source"]:
        raise ValueError("source size changed")
    rw, rh = rec["sizes"]["reference"]
    sw, sh = rec["sizes"]["source"]
    if (rw * rh + sw * sh) * 48 + 256 * 2**20 > runtime.memory_cap():
        raise ValueError("insufficient memory to reopen this session")
    expected = solve_alignment(settings, tuple(rec["sizes"]["reference"]), tuple(rec["sizes"]["source"]))
    valid = read_png(root / "valid.png") != 0
    if valid.shape != (sh, sw):
        raise ValueError("invalid validity dimensions")
    for p in settings.landmarks:
        if not valid[int(p.source[1]), int(p.source[0])]:
            expected["status"] = "alignment_unresolved"
            expected["reasons"].append(f"landmark {p.name} lies on source-invalid pixels")
    if rec["solution"] != expected:
        raise ValueError("session solution does not match its settings and landmarks")
    layers = _reference_layers(load_reference(root / "reference.png", settings), np.array(expected["matrix"]), (sw, sh))
    for name, layer in zip(("overlay.png", "edges.png", "invalid.png"), (*layers, _invalid_layer(valid)), strict=True):
        saved = cv2.imdecode(np.frombuffer((root / name).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if not np.array_equal(saved, layer):
            raise ValueError("reference display does not reproduce its declared mapping")
    loc = rec["locators"]
    now = _snapshot(Path(loc["run"]), Path(loc["reference"]), Path(loc["movie"]) if loc["movie"] else None, cancel_check)
    if now != rec["parents"]:
        raise ValueError("session is stale: a source or reference parent changed")
    manifest = json.loads((Path(loc["run"]) / "manifest.json").read_text(encoding="utf-8"))
    product = next((p for p in manifest["products"] if p["name"] == settings.product), None)
    if product is None or product["output_class"] not in ("SOURCE_REFERENCE", "SOURCE_COMPOSITE"):
        raise ValueError("source product changed")
    for asset, parent in (("source.png", _safe_member(Path(loc["run"]), product["image"])),
                          ("valid.png", _safe_member(Path(loc["run"]), product["valid"])),
                          ("reference.png", Path(loc["reference"]))):
        if rec["assets"][asset] != now[str(parent.resolve())]:
            raise ValueError("display asset is not an exact copy of its declared parent")
    scope = "original" if loc["movie"] else "canonical"
    verification = verify_run(loc["run"], scope, loc["movie"],
                              progress=(lambda *_: cancel_check()) if cancel_check else None)
    observed = {"scope": verification["verification_scope"], "status": verification["status"], "counts": verification["counts"]}
    if not verification["passed"] or observed != rec["source_verification"]:
        raise ValueError("source verification claim no longer reproduces")
    if now != _snapshot(Path(loc["run"]), Path(loc["reference"]), Path(loc["movie"]) if loc["movie"] else None, cancel_check):
        raise ValueError("parent changed while reopening")
    return rec
