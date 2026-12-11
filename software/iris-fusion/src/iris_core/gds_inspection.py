"""Prepared-reference inspection, separate from primary rendering (r3 §21.4l).

Only the layout is transformed for display. Image arrays are immutable, hash-bound
snapshots. An overlay is not an enhancement, alignment qualification or authenticity test.
No GDS parser, GUI dependency or raw-layout conversion is used here.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import runtime
from .hashing import file_sha256
from .imageio import read_png
from .layout_alignment import _number, _object, _safe_member, load_session, orientation_matrix, png_dimensions
from .layout_reference_pack import _json, digest, open_reference
from .verification_reuse import VerifiedPublication
from .verify import verify_run

IMAGE_SCHEMA = "iris.inspection-image.v1"
SESSION_SCHEMA = "iris.gds-inspection-session.v4"
WIDTH_SESSION_SCHEMA = "iris.gds-inspection-session.v3"
COLOR_SESSION_SCHEMA = "iris.gds-inspection-session.v2"
LEGACY_SESSION_SCHEMA = "iris.gds-inspection-session.v1"
OVERLAY_LINE_WIDTHS = (1, 3, 5)
OVERLAY_COLORS = {"green": (45, 255, 100), "cyan": (35, 225, 255),
                  "yellow": (255, 210, 35), "white": (255, 255, 255)}
GRID_CONVENTION = "integer_pixel_centers_to_run_output"
MAX_PIXELS = 16_000_000


def _check(cancel_check) -> None:
    if cancel_check:
        cancel_check()


def _hash(path: Path, cancel_check=None) -> str:
    return file_sha256(path, cancel_check=cancel_check)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def affine(value) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if (a.shape != (3, 3) or not np.isfinite(a).all() or not np.array_equal(a[2], [0, 0, 1])
            or abs(np.linalg.det(a[:2, :2])) < 1e-9 or np.abs(a).max() > 1e8):
        raise ValueError("grid must be a finite, invertible affine pixel-center mapping")
    return a


def _gray(path: Path, cancel_check=None) -> np.ndarray:
    _check(cancel_check)
    w, h = png_dimensions(path)
    if w * h > MAX_PIXELS:
        raise ValueError("inspection image exceeds 16 million pixels")
    a = read_png(path)
    if a.dtype != np.uint8 or a.ndim != 2:
        raise ValueError("inspection requires an 8-bit grayscale PNG")
    _check(cancel_check)
    return _readonly(a)


@dataclass(frozen=True)
class ImageChoice:
    key: str
    label: str
    path: Path
    metadata: Path | None = None


@dataclass(frozen=True)
class Scan:
    root: Path
    binding: dict
    width: int
    height: int
    source: ImageChoice
    valid_path: Path
    choices: tuple[ImageChoice, ...]
    verification: VerifiedPublication | None = None
    review: dict | None = None


@dataclass(frozen=True)
class InspectionImage:
    choice: ImageChoice
    pixels: np.ndarray
    valid: np.ndarray
    image_to_run: np.ndarray
    grid_id: str
    artifact_class: str
    sha256: str


@dataclass(frozen=True)
class Reference:
    root: Path
    manifest: dict
    manifest_sha256: str
    masks: tuple[np.ndarray, ...]

    @property
    def binding(self) -> dict:
        return {"manifest_sha256": self.manifest_sha256, "identity_sha256": self.manifest["identity_sha256"]}

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(f"Layer {a}/{b}" for a, b in self.manifest["identity"]["layers"]) + ("All prepared layers",)


def check_scan(scan: Scan, cancel_check=None) -> None:
    for rel, expected in scan.binding.items():
        if _hash(_safe_member(scan.root, rel), cancel_check) != expected:
            raise ValueError(f"stale scan parent: {rel}; reopen the run")


def load_scan(path: str | Path, *, cancel_check=None, progress=None,
              verification: VerifiedPublication | None = None) -> Scan:
    runtime.configure()
    cv2.setNumThreads(1)
    root = Path(path).resolve()
    manifest = _json(root / "manifest.json", 4 * 2**20)
    if manifest.get("schema") in ("iris.review.v1", "iris.review.v2"):
        from .review_package import verify_review
        review = verify_review(root, cancel_check=cancel_check)
        images = [im for im in review["images"] if im["image_to_run"] is not None and im["valid"]]
        source_record = next(im for im in images if im["path"] == "images/best_region_source.png"
                             and im["class"] == "SOURCE_COMPOSITE")
        from .image_bases import result_title
        def choice(im):
            key = "source" if im == source_record else im["path"]
            label = "Raw best-region composite" if im == source_record else im["label"]
            for rel in im["metadata"]:
                rec = _json(_safe_member(root, rel))
                if rec.get("output", {}).get("path") == im["path"]:
                    label = result_title(rec)
                    break
            return ImageChoice(key, label, _safe_member(root, im["path"]))
        source = choice(source_record)
        choices = (source, *(choice(im) for im in images if im != source_record))
        binding = {f["path"]: f["sha256"] for f in review["files"]}
        binding["manifest.json"] = _hash(root / "manifest.json", cancel_check)
        g = review["geometry"]
        return Scan(root, binding, g["width"], g["height"], source, _safe_member(root, source_record["valid"]), choices,
                    review=review)
    registration = _json(root / "provenance/registration.json", 32 * 2**20)
    product = next(p for p in manifest["products"] if p["name"] == "best_region")
    if product["output_class"] != "SOURCE_COMPOSITE":
        raise ValueError("faithful composite class mismatch")
    g = registration["output_geometry"]
    if not 0 < g["width"] * g["height"] <= MAX_PIXELS:
        raise ValueError("scan exceeds inspection pixel budget")
    members = ("manifest.json", "provenance/registration.json", "provenance/file_hashes.json", product["image"], product["valid"])
    binding = {rel: _hash(_safe_member(root, rel), cancel_check) for rel in members}

    def report(stage, done=None, total=None):
        _check(cancel_check)
        if progress:
            progress(f"Scan: {stage}", done, total)

    if verification is not None:
        report("checking unchanged files from completed verification")
        verification.check(root, cancel_check=cancel_check)
    else:
        report("independent source verification")
        result = verify_run(root, scope="canonical", progress=report)
        _check(cancel_check)  # verifier records exceptions, including cancellation, as failed checks
        if not result["passed"]:
            raise ValueError("scan failed independent source verification; see the Verify workflow")
        verification = VerifiedPublication(root, binding["manifest.json"])
    source = ImageChoice("source", "Raw best-region composite", _safe_member(root, product["image"]))
    choices = [source]
    from .image_bases import CLEANUP_TITLE, result_title
    from .processing import processed_fusion_views

    saved = processed_fusion_views(root)
    for stem, label, preset in (("gentle_processed", "Light — legacy", "gentle"),
                                ("medium_processed", CLEANUP_TITLE, "strong")):
        metadata = root / "images" / f"{stem}.json"
        if metadata.is_file():
            choices.append(ImageChoice(stem, label, root / "images" / f"{stem}.png", metadata))
        elif preset in saved:
            rec = saved[preset]
            choices.append(ImageChoice(stem, label, _safe_member(root, rec["output"]["path"]),
                                       root / "views" / f"{rec['view_id']}.json"))
    from .processing import list_views
    for rec in list_views(root):
        if rec.get("kind") == "saved_scan_base":
            choices.append(ImageChoice(rec["view_id"], result_title(rec), _safe_member(root, rec["output"]["path"]),
                                       root / "views" / f"{rec['view_id']}.json"))
    scan = Scan(root, binding, g["width"], g["height"], source, _safe_member(root, product["valid"]), tuple(choices), verification)
    check_scan(scan, cancel_check)
    return scan


def load_reference(path: str | Path, *, cancel_check=None, progress=None) -> Reference:
    root = Path(path).resolve()
    before = _hash(root / "manifest.json", cancel_check)
    manifest, arrays = open_reference(root, cancel_check=cancel_check, progress=progress)
    if before != _hash(root / "manifest.json", cancel_check):
        raise ValueError("reference manifest changed during verification")
    return Reference(root, manifest, before, tuple(_readonly(a) for a in arrays))


def _grid(width: int, height: int, matrix) -> dict:
    if type(width) is not int or type(height) is not int or min(width, height) < 1 or width * height > MAX_PIXELS:
        raise ValueError("invalid image grid dimensions")
    return {"width": width, "height": height, "convention": GRID_CONVENTION, "image_to_run": affine(matrix).tolist()}


def _absolute_hashes(parents: dict, cancel_check=None) -> None:
    if not isinstance(parents, dict) or not parents or len(parents) > 512:
        raise ValueError("invalid parent index")
    for name, expected in parents.items():
        path = Path(name)
        if not path.is_absolute() or _hash(path, cancel_check) != expected:
            raise ValueError(f"stale experimental parent: {name}")


def descriptor_choice(path: str | Path) -> ImageChoice:
    path = Path(path).resolve()
    rec = _json(path)
    _object(rec, {"schema", "label", "class", "image", "scan_binding", "grid", "parents"}, "inspection image")
    if rec["schema"] != IMAGE_SCHEMA or rec["class"] not in ("NUMERICAL_VIEW", "GENERATIVE_ILLUSTRATION"):
        raise ValueError("unsupported experimental image schema/class")
    if not isinstance(rec["label"], str) or not 0 < len(rec["label"]) <= 160:
        raise ValueError("invalid image label")
    _object(rec["image"], {"path", "sha256"}, "image")
    if not Path(rec["image"]["path"]).is_absolute():
        raise ValueError("image locator must be absolute")
    return ImageChoice(str(path), rec["label"], Path(rec["image"]["path"]), path)


def load_image(scan: Scan, choice: ImageChoice, *, cancel_check=None) -> InspectionImage:
    check_scan(scan, cancel_check)
    if scan.review is not None:
        from .review_package import load_image as load_review_image
        if choice not in scan.choices:
            raise ValueError("lightweight review accepts retained images only")
        im = next(im for im in scan.review["images"] if _safe_member(scan.root, im["path"]) == choice.path)
        pixels, valid = load_review_image(scan.root, im)
        if pixels.ndim != 2 or valid is None:
            raise ValueError("GDS review requires an image with a retained grayscale grid and validity")
        matrix = affine(im["image_to_run"])
        check_scan(scan, cancel_check)
        return InspectionImage(choice, _readonly(pixels), _readonly(valid), _readonly(matrix),
                               digest(_grid(im["width"], im["height"], matrix)), im["class"], im["sha256"])
    matrix, artifact_class = np.eye(3), "SOURCE_COMPOSITE"
    expected = scan.binding.get(str(choice.path.relative_to(scan.root)).replace("\\", "/")) if choice == scan.source else None
    metadata_hash = None
    if choice.metadata:
        metadata_hash = _hash(choice.metadata, cancel_check)
        rec = _json(choice.metadata, 4 * 2**20)
        if rec.get("schema") == IMAGE_SCHEMA:
            if descriptor_choice(choice.metadata) != choice or rec["scan_binding"] != scan.binding:
                raise ValueError("experimental image belongs to a different or stale scan parent")
            _absolute_hashes(rec["parents"], cancel_check)
            grid = _object(rec["grid"], {"width", "height", "convention", "image_to_run"}, "image grid")
            if grid != _grid(grid["width"], grid["height"], grid["image_to_run"]):
                raise ValueError("unsupported coordinate convention")
            matrix = affine(grid["image_to_run"])
            artifact_class, expected = rec["class"], rec["image"]["sha256"]
        else:
            # Existing processed_fusion schema explicitly operates on the parent run output grid.
            from .processing import SCHEMA

            if (choice not in scan.choices or rec.get("schema") != SCHEMA
                    or rec.get("kind") not in ("processed_fusion", "saved_scan_base")
                    or rec.get("class") != "NUMERICAL_VIEW" or rec["parent"]["product"] != "best_region"
                    or _safe_member(scan.root, rec["parent"]["path"]) != scan.source.path
                    or rec["parent"]["sha256"] != scan.binding[rec["parent"]["path"]]
                    or _safe_member(scan.root, rec["output"]["path"]) != choice.path):
                raise ValueError("incompatible processed image lineage")
            for parent in rec["parents"]:
                if _hash(_safe_member(scan.root, parent["path"]), cancel_check) != parent["sha256"]:
                    raise ValueError(f"stale processed parent: {parent['path']}")
            expected, artifact_class = rec["output"]["sha256"], rec["class"]
    if expected is None or _hash(choice.path, cancel_check) != expected:
        raise ValueError("image hash does not match its immutable lineage")
    pixels = _gray(choice.path, cancel_check)
    h, w = pixels.shape
    if choice.metadata and rec.get("schema") == IMAGE_SCHEMA:
        if (w, h) != (grid["width"], grid["height"]):
            raise ValueError("image dimensions disagree with explicit grid")
    elif (w, h) != (scan.width, scan.height):
        raise ValueError("image dimensions disagree with run grid")
    valid = cv2.warpAffine(_gray(scan.valid_path, cancel_check), np.linalg.inv(matrix)[:2], (w, h),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not valid.any():
        raise ValueError("image grid has no valid overlap with scan")
    if (_hash(choice.path, cancel_check) != expected or
            (choice.metadata and _hash(choice.metadata, cancel_check) != metadata_hash)):
        raise ValueError("image or metadata changed during loading")
    check_scan(scan, cancel_check)
    return InspectionImage(choice, pixels, _readonly(valid), _readonly(matrix), digest(_grid(w, h, matrix)), artifact_class, expected)


def write_descriptor(destination: Path, scan: Scan, image: Path, lineage: Path, label: str, image_to_run) -> dict:
    """Explicit opt-in adapter for existing experimental outputs; never infers grid from size."""
    image, lineage = image.resolve(), lineage.resolve()
    rec = _json(lineage, 4 * 2**20)
    if rec.get("class") not in ("NUMERICAL_VIEW", "GENERATIVE_ILLUSTRATION"):
        raise ValueError("experimental lineage needs an immutable derivative class")
    parent = rec.get("primary_parent")
    if isinstance(parent, dict):
        parent, parent_hash = parent["path"], parent["sha256"]
    else:
        parent_hash = rec.get("primary_sha256")
    if parent is None or Path(parent).resolve() != scan.source.path or parent_hash != _hash(scan.source.path):
        raise ValueError("experimental lineage does not bind this faithful parent")
    parents = dict(rec.get("parents", {}))
    _absolute_hashes(parents)
    if _hash(image) != rec.get("output_sha256"):
        raise ValueError("experimental output hash mismatch")
    parents[str(lineage)] = _hash(lineage)
    w, h = png_dimensions(image)
    result = {"schema": IMAGE_SCHEMA, "label": label, "class": rec["class"],
              "image": {"path": str(image), "sha256": rec["output_sha256"]}, "scan_binding": scan.binding,
              "grid": _grid(w, h, image_to_run), "parents": parents}
    _new_json(destination, result, (scan.root, image.parent, lineage.parent))
    return result


@dataclass(frozen=True)
class Pose:
    rotation: int = 0
    mirror: bool = False
    angle: float = 0.0
    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0
    # User rotation is independent of the matrix decomposition after a screen flip.
    # None preserves legacy/automatic poses until the first orientation edit.
    control_angle: float | None = None

    @classmethod
    def parse(cls, rec: dict) -> Pose:
        _object(rec, {"rotation", "mirror", "angle", "scale", "tx", "ty", "control_angle"}, "pose")
        if type(rec["rotation"]) is not int or rec["rotation"] not in (0, 90, 180, 270) or type(rec["mirror"]) is not bool:
            raise ValueError("invalid rotation/reflection")
        for name, lo, hi in (("angle", -180, 180), ("scale", .001, 1000), ("tx", -1e7, 1e7), ("ty", -1e7, 1e7)):
            _number(rec[name], lo, hi, name)
        if rec["control_angle"] is not None:
            _number(rec["control_angle"], 0, 360, "control angle")
        return cls(**rec)

    def matrix(self, width: int, height: int) -> np.ndarray:
        self.parse(asdict(self))
        t = math.radians(self.angle)
        a, b = self.scale * math.cos(t), self.scale * math.sin(t)
        return np.array([[a, -b, self.tx], [b, a, self.ty], [0, 0, 1]]) @ orientation_matrix(
            (0, 0, width, height), self.rotation, self.mirror)


@dataclass(frozen=True)
class Alignment:
    pose: Pose = Pose()
    note: str = "Manual placement; uncertainty unknown. No authenticity conclusion."


@dataclass(frozen=True)
class Display:
    layer: int = -1
    opacity: float = .5
    outline: bool = True
    color: str = "green"
    line_width: int = 3

    @classmethod
    def parse(cls, rec: dict, reference: Reference) -> Display:
        _object(rec, {"layer", "opacity", "outline", "color", "line_width"}, "display")
        if type(rec["layer"]) is not int or not -1 <= rec["layer"] < len(reference.masks) or type(rec["outline"]) is not bool:
            raise ValueError("invalid layer or display mode")
        if not isinstance(rec["color"], str) or rec["color"] not in OVERLAY_COLORS:
            raise ValueError("invalid overlay color")
        if type(rec["line_width"]) is not int or rec["line_width"] not in OVERLAY_LINE_WIDTHS:
            raise ValueError("invalid overlay line width")
        _number(rec["opacity"], 0, 1, "opacity")
        return cls(**rec)


@dataclass(frozen=True)
class Projection:
    layout: np.ndarray
    rgba: np.ndarray
    covered: np.ndarray
    reference_to_image: np.ndarray


def project(reference: Reference, image: InspectionImage, alignment: Alignment, display: Display, *, cancel_check=None) -> Projection:
    """Project only layout coverage; image pixels never enter interpolation/processing."""
    _check(cancel_check)
    Display.parse(asdict(display), reference)
    mask = reference.masks[display.layer]
    h, w = image.pixels.shape
    matrix = np.linalg.inv(image.image_to_run) @ alignment.pose.matrix(mask.shape[1], mask.shape[0])
    layout = cv2.warpAffine(mask, matrix[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    covered = cv2.warpAffine(np.full(mask.shape, 255, np.uint8), matrix[:2], (w, h),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    _check(cancel_check)
    # The standalone layout stays filled; the overlay retains its historical mask.
    overlay = layout
    if display.outline:
        overlay = cv2.subtract(layout, cv2.erode(layout, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0))
        if display.line_width > 1:
            # Expand the existing thin outline, including one-pixel features. This
            # changes display alpha only, never the filled reference or image data.
            overlay = cv2.dilate(overlay, np.ones((display.line_width, display.line_width), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
            overlay[~covered] = 0
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[:, :, :3] = OVERLAY_COLORS[display.color]
    rgba[:, :, 3] = overlay
    _check(cancel_check)
    return Projection(_readonly(layout), _readonly(rgba), _readonly(covered), _readonly(matrix))


def cursor_position(image: InspectionImage, x: int, y: int) -> tuple[float, float]:
    p = image.image_to_run @ [x, y, 1]
    return float(p[0]), float(p[1])


def _new_json(path: Path, record: dict, protected: tuple[Path, ...]) -> None:
    path = path.resolve()
    if any(path == root or root in path.parents for root in protected):
        raise ValueError("save inspection metadata outside the original data packages")
    # Exclusive creation: never overwrite an input, existing session or descriptor.
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def save_session(path: Path, scan: Scan, reference: Reference, alignment: Alignment, display: Display) -> None:
    check_scan(scan)
    if _hash(reference.root / "manifest.json") != reference.manifest_sha256:
        raise ValueError("reference manifest changed; reopen before saving")
    Pose.parse(asdict(alignment.pose))
    Display.parse(asdict(display), reference)
    _new_json(path, {"schema": SESSION_SCHEMA, "scan_binding": scan.binding, "reference_binding": reference.binding,
                     "pose": asdict(alignment.pose), "note": alignment.note, "display": asdict(display),
                     "uncertainty_px": None, "physical_consistency": "not_tested"}, (scan.root, reference.root))


def read_session(path: Path, scan: Scan, reference: Reference, *, cancel_check=None) -> tuple[Alignment, Display]:
    check_scan(scan, cancel_check)
    rec = _json(path)
    _object(rec, {"schema", "scan_binding", "reference_binding", "pose", "note", "display", "uncertainty_px",
                  "physical_consistency"}, "inspection session")
    if (rec["schema"] not in (SESSION_SCHEMA, WIDTH_SESSION_SCHEMA, COLOR_SESSION_SCHEMA, LEGACY_SESSION_SCHEMA)
            or rec["scan_binding"] != scan.binding
            or rec["reference_binding"] != reference.binding
            or rec["uncertainty_px"] is not None or rec["physical_consistency"] != "not_tested"):
        raise ValueError("session identity, scan grid or unqualified alignment claims mismatch")
    if not isinstance(rec["note"], str) or len(rec["note"]) > 1000:
        raise ValueError("invalid alignment note")
    _check(cancel_check)
    display = rec["display"]
    if rec["schema"] == LEGACY_SESSION_SCHEMA:
        _object(display, {"layer", "opacity", "outline"}, "legacy display")
        display = {**display, "color": "green", "line_width": 1}
    elif rec["schema"] == COLOR_SESSION_SCHEMA:
        _object(display, {"layer", "opacity", "outline", "color"}, "v2 display")
        display = {**display, "line_width": 1}
    pose = rec["pose"]
    if rec["schema"] != SESSION_SCHEMA:
        _object(pose, {"rotation", "mirror", "angle", "scale", "tx", "ty"}, "legacy pose")
        pose = {**pose, "control_angle": None}
    return Alignment(Pose.parse(pose), rec["note"]), Display.parse(display, reference)


def import_p1a(path: Path, scan: Scan, reference: Reference, *, cancel_check=None) -> Alignment:
    """Verify old sessions and import only when reference PNG bytes match this pack."""
    rec = load_session(path, cancel_check=cancel_check)
    check_scan(scan, cancel_check)
    if Path(rec["locators"]["run"]).resolve() != scan.root or rec["settings"]["product"] != "best_region":
        raise ValueError("P1A session belongs to a different source/grid")
    png = Path(rec["locators"]["reference"])
    if _hash(png, cancel_check) not in reference.manifest["assets"].values():
        raise ValueError("P1A PNG is not a verified asset of this reference pack")
    h, w = reference.masks[0].shape
    s = rec["settings"]
    matrix = np.asarray(rec["solution"]["matrix"], dtype=float)
    base = matrix @ np.linalg.inv(orientation_matrix((0, 0, w, h), s["rotation"], s["mirror"]))
    pose = Pose(s["rotation"], s["mirror"], math.degrees(math.atan2(base[1, 0], base[0, 0])),
                math.hypot(base[0, 0], base[1, 0]), float(base[0, 2]), float(base[1, 2]))
    if not np.allclose(pose.matrix(w, h), matrix, atol=1e-8, rtol=0):
        raise ValueError("P1A transform is not a supported similarity placement")
    return Alignment(pose, f"Imported P1A {rec['solution']['status']}; physical uncertainty unknown. "
                     f"Historical check residuals: {rec['solution']['metrics'].get('check')}. No authenticity conclusion.")
