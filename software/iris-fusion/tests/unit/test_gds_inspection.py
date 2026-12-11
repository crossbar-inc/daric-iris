"""Prepared-only inspection: independent verification, explicit grids and immutable parents."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from iris_core import gds_inspection as gi
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png, write_png
from iris_core.processing import create_processed_fusion

from .test_layout_offline import prepared
from .test_package_verify import _build


@pytest.fixture(scope="module")
def inspection_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("inspection")
    run, report = _build(root, extra_files={"provenance/seams.json": b"[]"}, contiguous_composite=True)
    assert report["passed"]
    create_processed_fusion(run, ("gentle", "strong"))
    source, work, _ = prepared(root)
    return root, run, work / "reference.ready", source


def descriptor(root, scan, matrix=None, crop=None):
    out = root / "derivative"
    out.mkdir()
    pixels = read_png(scan.source.path)
    if crop:
        x, y, w, h = crop
        pixels = pixels[y:y+h, x:x+w]
    image = out / "image.png"
    write_png(image, pixels)
    lineage = out / "lineage.json"
    lineage.write_text(json.dumps({"class": "NUMERICAL_VIEW", "primary_parent": str(scan.source.path),
                                   "primary_sha256": file_sha256(scan.source.path),
                                   "parents": {str(scan.source.path): file_sha256(scan.source.path)},
                                   "output_sha256": file_sha256(image)}))
    path = root / "descriptor.json"
    gi.write_descriptor(path, scan, image, lineage, "Experimental test", np.eye(3) if matrix is None else matrix)
    return path, image, lineage


def test_verified_reopen_and_saved_source_light_medium(inspection_data):
    _, run, pack, _ = inspection_data
    events = []
    scan = gi.load_scan(run, progress=lambda *args: events.append(args))
    reference = gi.load_reference(pack, progress=lambda *args: events.append(args))
    assert len(reference.masks) == 3 and len(scan.choices) == 3
    assert any(e[0] == "Verifying reference tiles" for e in events)
    for choice in scan.choices:
        image = gi.load_image(scan, choice)
        np.testing.assert_array_equal(image.pixels, read_png(choice.path))
        assert not image.pixels.flags.writeable
        assert image.grid_id == gi.load_image(scan, scan.source).grid_id
    with pytest.raises(ValueError):
        reference.masks[0][0, 0] = 5


def test_reference_cancellation_stops_before_complete(inspection_data):
    _, _, pack, _ = inspection_data
    stages = []

    def check():
        if stages:
            raise InterruptedError("cancel at tile boundary")

    with pytest.raises(InterruptedError, match="tile boundary"):
        gi.load_reference(pack, cancel_check=check, progress=lambda *args: stages.append(args))
    assert stages == [("Verifying reference tiles", 1, 4)]


def test_parallel_reference_checks_match_serial_assembly(inspection_data):
    from iris_core.layout_reference_pack import assemble

    reference = gi.load_reference(inspection_data[2])
    serial, ledger = assemble(reference.root, reference.manifest["identity"])
    parallel, parallel_ledger = assemble(reference.root, reference.manifest["identity"], parallel=True)
    assert ledger == parallel_ledger == reference.manifest["tiles"]
    for expected, actual in zip(serial, parallel, strict=True):
        np.testing.assert_array_equal(expected, actual)


def test_reference_corruption_fails_reopen(inspection_data, tmp_path):
    pack = inspection_data[2]
    copy = tmp_path / "pack"
    shutil.copytree(pack, copy)
    p = copy / "combined.png"
    p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        gi.load_reference(copy)


@pytest.mark.parametrize("location", ["assembled", "tile"])
def test_null_reference_hash_cannot_disable_verification(inspection_data, tmp_path, location):
    copy = tmp_path / "pack"
    shutil.copytree(inspection_data[2], copy)
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if location == "assembled":
        manifest["assets"]["combined.png"] = None
    else:
        tile_path = copy / "tiles" / "tile_000000" / "tile.json"
        tile = json.loads(tile_path.read_text())
        tile["assets"]["mask_0.png"] = None
        tile_path.write_text(json.dumps(tile))
        # Keep the outer ledger internally consistent; the mask hash must reject this.
        manifest["tiles"][0]["tile_sha256"] = file_sha256(tile_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        gi.load_reference(copy)


def test_explicit_crop_grid_reuses_run_alignment(inspection_data, tmp_path):
    scan = gi.load_scan(inspection_data[1])
    reference = gi.load_reference(inspection_data[2])
    source = gi.load_image(scan, scan.source)
    matrix = [[1, 0, 7], [0, 1, 8], [0, 0, 1]]
    path, _, _ = descriptor(tmp_path, scan, matrix, (7, 8, 40, 30))
    crop = gi.load_image(scan, gi.descriptor_choice(path))
    assert crop.grid_id != source.grid_id
    alignment, display = gi.Alignment(gi.Pose(tx=-3, ty=-4)), gi.Display(outline=False)
    full = gi.project(reference, source, alignment, display)
    small = gi.project(reference, crop, alignment, display)
    np.testing.assert_array_equal(small.layout, full.layout[8:38, 7:47])
    assert gi.cursor_position(crop, 3, 4) == (10, 12)
    np.testing.assert_array_equal(crop.pixels, source.pixels[8:38, 7:47])


@pytest.mark.parametrize("rotation,mirror", [(0, False), (90, False), (180, True), (270, True)])
def test_pose_orientation_is_existing_pixel_center_convention(rotation, mirror):
    pose = gi.Pose(rotation, mirror)
    assert np.array_equal(pose.matrix(5, 7), gi.orientation_matrix((0, 0, 5, 7), rotation, mirror))


def test_explicit_grid_resize_reflection_and_no_grid_guess(inspection_data, tmp_path):
    scan = gi.load_scan(inspection_data[1])
    matrix = [[-2, 0, 60], [0, 2, 5], [0, 0, 1]]
    path, _, _ = descriptor(tmp_path, scan, matrix, (0, 0, 20, 20))
    image = gi.load_image(scan, gi.descriptor_choice(path))
    assert gi.cursor_position(image, 3, 4) == (54, 13)
    rec = json.loads(path.read_text())
    del rec["grid"]
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="inspection image"):
        gi.descriptor_choice(path)


@pytest.mark.parametrize("mutation", ["parent", "image", "lineage", "grid", "unknown_key", "singular", "other_scan"])
def test_descriptor_rejects_stale_or_incompatible_inputs(inspection_data, tmp_path, mutation):
    scan = gi.load_scan(inspection_data[1])
    path, image, lineage = descriptor(tmp_path, scan)
    rec = json.loads(path.read_text())
    if mutation == "image":
        image.write_bytes(image.read_bytes() + b"changed")
    elif mutation == "lineage":
        lineage.write_text("{}")
    elif mutation == "parent":
        rec["parents"][str(scan.source.path)] = "0" * 64
    elif mutation == "grid":
        rec["grid"]["width"] += 1
    elif mutation == "unknown_key":
        rec["extra"] = 1
    elif mutation == "singular":
        rec["grid"]["image_to_run"] = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    elif mutation == "other_scan":
        rec["scan_binding"]["manifest.json"] = "0" * 64
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        gi.load_image(scan, gi.descriptor_choice(path))


def test_alignment_session_roundtrip_identity_not_alignment(inspection_data, tmp_path):
    scan = gi.load_scan(inspection_data[1])
    ref = gi.load_reference(inspection_data[2])
    alignment = gi.Alignment(gi.Pose(90, True, .23, .7, 5.6, 8.9))
    display = gi.Display(1, .37, False)
    path = tmp_path / "session.json"
    gi.save_session(path, scan, ref, alignment, display)
    assert gi.read_session(path, scan, ref) == (alignment, display)
    rec = json.loads(path.read_text())
    assert rec["uncertainty_px"] is None and rec["physical_consistency"] == "not_tested"
    assert "pose" not in rec["reference_binding"]
    with pytest.raises(FileExistsError):
        gi.save_session(path, scan, ref, alignment, display)
    with pytest.raises(ValueError, match="outside"):
        gi.save_session(scan.root / "session.json", scan, ref, alignment, display)
    with pytest.raises(ValueError, match="identity"):
        gi.read_session(path, scan, replace(ref, manifest_sha256="0" * 64))
    rec["uncertainty_px"] = .1
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="claims"):
        gi.read_session(path, scan, ref)


def test_layers_outline_opacity_leave_input_untouched(inspection_data):
    scan = gi.load_scan(inspection_data[1])
    ref = gi.load_reference(inspection_data[2])
    image = gi.load_image(scan, scan.source)
    before = image.pixels.copy()
    filled = [gi.project(ref, image, gi.Alignment(), gi.Display(i, .5, False)) for i in range(3)]
    assert not np.array_equal(filled[0].layout, filled[1].layout)
    assert np.all(filled[2].layout >= filled[0].layout)
    outline = gi.project(ref, image, gi.Alignment(), gi.Display(0, 1, True, line_width=1))
    np.testing.assert_array_equal(outline.layout, filled[0].layout)
    legacy_outline = cv2.subtract(filled[0].layout, cv2.erode(
        filled[0].layout, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0))
    np.testing.assert_array_equal(outline.rgba[:, :, 3], legacy_outline)
    assert np.any(legacy_outline < outline.layout)
    assert np.all(outline.rgba[:, :, :3] == [45, 255, 100])
    np.testing.assert_array_equal(filled[0].rgba[:, :, 3], filled[0].layout)
    np.testing.assert_array_equal(before, image.pixels)


def test_import_old_session_requires_exact_reference_and_preserves_transform(inspection_data, tmp_path):
    from iris_core.layout_alignment import AlignmentSettings, create_alignment

    scan = gi.load_scan(inspection_data[1])
    ref = gi.load_reference(inspection_data[2])
    settings = AlignmentSettings(product="best_region", rotation=90, mirror=True, angle=.4, scale=.7, tx=4, ty=6)
    result = create_alignment(scan.root, ref.root / "combined.png", tmp_path / "sessions", settings)
    imported = gi.import_p1a(Path(result["path"]), scan, ref)
    np.testing.assert_allclose(imported.pose.matrix(81, 83), result["record"]["solution"]["matrix"], atol=1e-8, rtol=0)
    assert "uncertainty unknown" in imported.note
    changed = dict(ref.manifest)
    changed["assets"] = {"combined.png": "0" * 64}
    with pytest.raises(ValueError, match="not a verified asset"):
        gi.import_p1a(Path(result["path"]), scan, replace(ref, manifest=changed))


def test_stale_scan_parent_rejected_on_switch(inspection_data, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(inspection_data[1], copy)
    scan = gi.load_scan(copy)
    gi.load_image(scan, scan.source)
    (copy / "provenance/registration.json").write_text("{}")
    with pytest.raises(ValueError, match="stale scan parent"):
        gi.load_image(scan, scan.choices[1])


def test_overlay_color_sessions_migrate_legacy_without_weakening_schema(inspection_data, tmp_path):
    scan = gi.load_scan(inspection_data[1])
    reference = gi.load_reference(inspection_data[2])
    path = tmp_path / "colors.json"
    gi.save_session(path, scan, reference, gi.Alignment(), gi.Display(color="cyan"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["schema"] == gi.SESSION_SCHEMA
    assert gi.read_session(path, scan, reference)[1].color == "cyan"
    for bad in ("red", [1, 2, 3], None):
        with pytest.raises(ValueError, match="color"):
            gi.Display.parse({**rec["display"], "color": bad}, reference)
    with pytest.raises(ValueError, match="display"):
        gi.Display.parse({**rec["display"], "extra": 1}, reference)
    rec["schema"] = gi.LEGACY_SESSION_SCHEMA
    del rec["pose"]["control_angle"]
    del rec["display"]["color"]
    del rec["display"]["line_width"]
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert gi.read_session(path, scan, reference)[1].color == "green"
    # Missing color is migrated only for v1; incomplete current sessions are rejected.
    rec["schema"] = gi.SESSION_SCHEMA
    rec["pose"]["control_angle"] = None
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="display"):
        gi.read_session(path, scan, reference)


def test_outline_width_expands_thin_features_without_changing_inputs():
    # Independent known-coordinate fixture: a one-pixel line must become visibly
    # thicker too, and no display stroke may invent covered reference territory.
    mask = np.zeros((15, 15), np.uint8)
    mask[3:12, 7] = 255
    mask.flags.writeable = False
    reference = gi.Reference(Path("unused"), {}, "", (mask,))
    pixels = np.arange(400, dtype=np.uint8).reshape(20, 20)
    valid = np.ones_like(pixels, bool)
    image = gi.InspectionImage(gi.ImageChoice("source", "Source", Path("unused")), pixels, valid,
                               np.eye(3), "test", "SOURCE_COMPOSITE", "")
    original = pixels.copy()
    before_mask = mask.copy()
    projections = [gi.project(reference, image, gi.Alignment(), gi.Display(line_width=w)) for w in (1, 3, 5)]
    for width, projection in zip((1, 3, 5), projections, strict=True):
        radius = width // 2
        expected = np.zeros((20, 20), np.uint8)
        expected[3-radius:12+radius, 7-radius:8+radius] = 255
        np.testing.assert_array_equal(projection.rgba[:, :, 3], expected)
        np.testing.assert_array_equal(projection.layout, projections[0].layout)
        np.testing.assert_array_equal(projection.covered, projections[0].covered)
        np.testing.assert_array_equal(projection.reference_to_image, np.eye(3))
        filled = gi.project(reference, image, gi.Alignment(), gi.Display(outline=False, line_width=width))
        np.testing.assert_array_equal(filled.rgba[:, :, 3], projections[0].layout)
    # Boundary clipping cannot spill beyond a prepared mask's known extent.
    edge = gi.project(reference, image, gi.Alignment(gi.Pose(tx=-6)), gi.Display(line_width=5))
    assert not edge.rgba[:, :, 3][~edge.covered].any()
    np.testing.assert_array_equal(pixels, original)
    np.testing.assert_array_equal(mask, before_mask)
    assert valid.all()


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_line_width_session_migration_and_strict_validation(inspection_data, tmp_path, version):
    scan = gi.load_scan(inspection_data[1])
    reference = gi.load_reference(inspection_data[2])
    path = tmp_path / "width.json"
    alignment = gi.Alignment(gi.Pose(90, True, 12.5, 1.25, -3.75, 8.5))
    gi.save_session(path, scan, reference, alignment, gi.Display(color="cyan", line_width=5))
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["schema"] = f"iris.gds-inspection-session.v{version}"
    if version < 4:
        del rec["pose"]["control_angle"]
    if version < 3:
        del rec["display"]["line_width"]
    if version == 1:
        del rec["display"]["color"]
    path.write_text(json.dumps(rec), encoding="utf-8")
    restored, display = gi.read_session(path, scan, reference)
    assert restored == alignment and display.line_width == (5 if version >= 3 else 1)
    assert display.color == ("green" if version == 1 else "cyan")
    good = rec["display"].copy()
    for key, bad in (("extra", True), ("line_width", True), ("line_width", 0), ("line_width", 2),
                     ("line_width", 7), ("line_width", 3.0), ("line_width", "3"), ("line_width", None)):
        rec["display"] = {**good, key: bad}
        path.write_text(json.dumps(rec), encoding="utf-8")
        with pytest.raises(ValueError):
            gi.read_session(path, scan, reference)
    rec["display"] = good
    del rec["display"]["outline"]
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError):
        gi.read_session(path, scan, reference)


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_rotation_session_migration_and_strict_control_angle(inspection_data, tmp_path, version):
    from iris_core import inspection_workspace as ws

    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    original = gi.Pose(270, True, -117.25, .82, 7, -9)
    pose = ws.adjust(original, ref.masks[0].shape, angle=300, flip_vertical=True) if version == 4 else original
    path = tmp_path / "rotation.json"
    gi.save_session(path, scan, ref, gi.Alignment(pose), gi.Display())
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["schema"] = f"iris.gds-inspection-session.v{version}"
    if version < 4:
        del rec["pose"]["control_angle"]
    if version < 3:
        del rec["display"]["line_width"]
    if version < 2:
        del rec["display"]["color"]
    path.write_text(json.dumps(rec), encoding="utf-8")
    restored, display = gi.read_session(path, scan, ref)
    assert restored.pose == pose
    np.testing.assert_array_equal(restored.pose.matrix(81, 83), pose.matrix(81, 83))
    assert ws.rotation_degrees(restored.pose) == (300 if version == 4 else 152.75)
    migrated = tmp_path / "migrated.json"
    gi.save_session(migrated, scan, ref, restored, display)
    assert gi.read_session(migrated, scan, ref) == (restored, display)
    # Old versions cannot smuggle in new fields; v4 requires a valid control field.
    good = rec["pose"].copy()
    bad_values = (-.1, 360.1, float("nan"), float("inf"), True, "270", {}) if version == 4 else (270, None)
    for bad in bad_values:
        rec["pose"] = {**good, "control_angle": bad}
        path.write_text(json.dumps(rec), encoding="utf-8")
        with pytest.raises(ValueError):
            gi.read_session(path, scan, ref)
    rec["pose"] = {**good, "unknown": 0}
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError):
        gi.read_session(path, scan, ref)
    if version == 4:
        rec["pose"] = {key: value for key, value in good.items() if key != "control_angle"}
        path.write_text(json.dumps(rec), encoding="utf-8")
        with pytest.raises(ValueError):
            gi.read_session(path, scan, ref)
