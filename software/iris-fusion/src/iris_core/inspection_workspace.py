"""App-owned remembered placements; original packages and explicit sessions stay immutable."""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import gds_inspection as core
from .layout_alignment import orientation_matrix

SCHEMA = "iris.inspection-workspace.v1"
GLOBAL_SCHEMA = "iris.layout-default.v1"


def _key(binding: dict) -> str:
    return hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _directory(root: Path, scan: core.Scan, reference: core.Reference | None = None) -> Path:
    root = root.resolve()
    for protected in (scan.root, *((reference.root,) if reference else ())):
        if root == protected or protected in root.parents:
            raise ValueError("remembered placement must be outside original packages")
    return root / _key(scan.binding)


def remembered_reference(root: Path, scan: core.Scan) -> tuple[Path, dict] | None:
    path = _directory(root, scan) / "current.json"
    if not path.exists():
        return None
    rec = core._json(path)
    core._object(rec, {"schema", "scan_binding", "reference_binding", "reference_path"}, "remembered reference")
    if rec["schema"] != SCHEMA or rec["scan_binding"] != scan.binding:
        raise ValueError("remembered scan identity/grid mismatch")
    core._object(rec["reference_binding"], {"manifest_sha256", "identity_sha256"}, "reference binding")
    if not isinstance(rec["reference_path"], str) or not Path(rec["reference_path"]).is_absolute():
        raise ValueError("invalid remembered reference path")
    return Path(rec["reference_path"]), rec["reference_binding"]


def restore(root: Path, scan: core.Scan, reference: core.Reference, *, cancel_check=None):
    directory = _directory(root, scan, reference)
    global_path = root / "global-default.json"
    if global_path.exists():
        core._check(cancel_check)
        rec = core._json(global_path)
        core._object(rec, {"schema", "pose", "offset_x", "offset_y", "display", "layer"}, "global layout default")
        if rec["schema"] != GLOBAL_SCHEMA or (rec["layer"] is not None and not isinstance(rec["layer"], str)):
            raise ValueError("invalid global layout default")
        pose = core.Pose.parse(rec["pose"])
        if pose.tx != 0 or pose.ty != 0:
            raise ValueError("global pose translation must use center offsets")
        x = core._number(rec["offset_x"], -1e7, 1e7, "default X offset")
        y = core._number(rec["offset_y"], -1e7, 1e7, "default Y offset")
        display = core.Display.parse(rec["display"], reference)
        if display.layer != -1:
            raise ValueError("global layer must use its saved name")
        layer = reference.layers.index(rec["layer"]) if rec["layer"] in reference.layers else -1
        pose = set_offsets(pose, scan, reference, x=x, y=y)
        alignment = core.Alignment(pose, "Global layout default applied; manual placement with unknown uncertainty.")
        return alignment, replace(display, layer=layer)
    name = _key(reference.binding) + ".json"
    path = directory / ("default-" + name)
    if not path.exists():
        path = directory / name
    if not path.exists():
        return None
    return core.read_session(path, scan, reference, cancel_check=cancel_check)


def remember(root: Path, scan: core.Scan, reference: core.Reference,
             alignment: core.Alignment, display: core.Display, *, as_default: bool = False) -> None:
    """Serialize on one worker. Atomic replace is restricted to this mutable app cache."""
    directory = _directory(root, scan, reference)
    if as_default:
        remember(root, scan, reference, alignment, display)
        _save_global(root, scan, reference, alignment, display)
        return
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / (uuid.uuid4().hex + ".tmp")
    current = directory / (uuid.uuid4().hex + ".tmp")
    try:
        core.save_session(temporary, scan, reference, alignment, display)
        record = {"schema": SCHEMA, "scan_binding": scan.binding, "reference_binding": reference.binding,
                  "reference_path": str(reference.root)}
        core._new_json(current, record, (scan.root, reference.root))
        # Publish the selected-pair index first. A failed index or session replacement
        # must leave the previous default intact. Ordinary autosaves use another file.
        os.replace(current, directory / "current.json")
        name = ("default-" if as_default else "") + _key(reference.binding) + ".json"
        os.replace(temporary, directory / name)
    finally:
        temporary.unlink(missing_ok=True)
        current.unlink(missing_ok=True)


def _save_global(root: Path, scan: core.Scan, reference: core.Reference,
                 alignment: core.Alignment, display: core.Display) -> None:
    """Save presentation values, never a claim that another scan/reference is aligned."""
    core.check_scan(scan)
    if core._hash(reference.root / "manifest.json") != reference.manifest_sha256:
        raise ValueError("reference manifest changed; reopen before saving")
    core.Pose.parse(asdict(alignment.pose))
    core.Display.parse(asdict(display), reference)
    x, y = offsets(alignment.pose, scan, reference)
    rec = {"schema": GLOBAL_SCHEMA,
           "pose": asdict(replace(alignment.pose, tx=0., ty=0., control_angle=rotation_degrees(alignment.pose))),
           "offset_x": x, "offset_y": y, "display": asdict(replace(display, layer=-1)),
           "layer": reference.layers[display.layer] if display.layer >= 0 else None}
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / (uuid.uuid4().hex + ".tmp")
    try:
        core._new_json(temporary, rec, (scan.root, reference.root))
        os.replace(temporary, root / "global-default.json")
    finally:
        temporary.unlink(missing_ok=True)


def _from_matrix(matrix: np.ndarray, width: int, height: int, *, control_angle: float | None = None) -> core.Pose:
    mirror = bool(np.linalg.det(matrix[:2, :2]) < 0)
    base = matrix @ np.linalg.inv(orientation_matrix((0, 0, width, height), 0, mirror))
    pose = core.Pose(0, mirror, math.degrees(math.atan2(base[1, 0], base[0, 0])),
                     math.hypot(base[0, 0], base[1, 0]), float(base[0, 2]), float(base[1, 2]), control_angle)
    # Also enforce the same finite/range checks used by persisted sessions.
    return core.Pose.parse(asdict(pose))


def rotation_degrees(pose: core.Pose) -> float:
    """Stable user angle; old poses retain their geometry and use a nonnegative heading."""
    return (pose.rotation + pose.angle) % 360 if pose.control_angle is None else pose.control_angle


def adjust(pose: core.Pose, shape: tuple[int, int], *, angle: float | None = None,
           scale: float | None = None, flip: bool = False, flip_vertical: bool = False) -> core.Pose:
    """Rotate clockwise and flip along scan axes, preserving center and user angle.

    Reflections change the geometric decomposition, not the rotation control. Apply
    angle changes on the left of the current matrix so neither flip reverses them.
    """
    h, w = shape
    matrix = pose.matrix(w, h)
    center = matrix @ [(w - 1) / 2, (h - 1) / 2, 1]
    current_angle = rotation_degrees(pose)
    target_angle = current_angle if angle is None else core._number(angle, 0, 360, "rotation")
    radians = math.radians(target_angle - current_angle)
    factor = 1 if scale is None else core._number(scale, .001, 1000, "scale") / pose.scale
    c, s = math.cos(radians), math.sin(radians)
    linear = factor * np.array([[c, -s], [s, c]])
    if flip:
        linear = np.diag([-1., 1.]) @ linear
    if flip_vertical:
        linear = np.diag([1., -1.]) @ linear
    change = np.eye(3)
    change[:2, :2] = linear
    change[:2, 2] = center[:2] - linear @ center[:2]
    return _from_matrix(change @ matrix, w, h, control_angle=target_angle)


def move(pose: core.Pose, image: core.InspectionImage, dx: float, dy: float) -> core.Pose:
    """A drag in the selected image grid becomes a translation in the immutable run grid."""
    delta = image.image_to_run[:2, :2] @ [dx, dy]
    return replace(pose, tx=pose.tx + float(delta[0]), ty=pose.ty + float(delta[1]))


def offsets(pose: core.Pose, scan: core.Scan, reference: core.Reference) -> tuple[float, float]:
    """Layout-center displacement from scan center, in immutable run-grid pixels."""
    h, w = reference.masks[0].shape
    center = pose.matrix(w, h) @ [(w - 1) / 2, (h - 1) / 2, 1]
    return float(center[0] - (scan.width - 1) / 2), float(center[1] - (scan.height - 1) / 2)


def set_offsets(pose: core.Pose, scan: core.Scan, reference: core.Reference, *,
                x: float | None = None, y: float | None = None) -> core.Pose:
    """Move along scan axes without changing orientation, size or the other axis."""
    old_x, old_y = offsets(pose, scan, reference)
    changed = replace(pose, tx=pose.tx if x is None else pose.tx + x - old_x,
                      ty=pose.ty if y is None else pose.ty + y - old_y)
    return core.Pose.parse(asdict(changed))


def initial_placement(scan: core.Scan, reference: core.Reference) -> core.Alignment:
    h, w = reference.masks[0].shape
    # Aspect ratio only chooses an initial orientation; this is not feature matching.
    rotated = abs(math.log((h / w) / (scan.width / scan.height))) < abs(math.log((w / h) / (scan.width / scan.height)))
    rw, rh = (h, w) if rotated else (w, h)
    scale = min(scan.width / rw, scan.height / rh) * .95
    pose = core.Pose(rotation=90 if rotated else 0, scale=scale,
                     tx=(scan.width - 1 - scale * (rw - 1)) / 2,
                     ty=(scan.height - 1 - scale * (rh - 1)) / 2)
    return core.Alignment(pose, "Approximate centered fit; feature alignment and uncertainty are not established.")
