"""Automatic placement: identity separation, atomic cache, screen-relative controls."""
import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

from iris_core import gds_inspection as gi
from iris_core import inspection_workspace as ws

from .test_gds_inspection import inspection_data  # noqa: F401


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("axis", [0, 1])
def test_flip_is_screen_relative_and_reversible(rotation, mirror, axis):
    shape = (53, 81)
    pose = gi.Pose(rotation, mirror, 13.5, .87, 7, -9)
    old = pose.matrix(shape[1], shape[0])
    center = old @ [40, 26, 1]
    kwargs = {"flip" if axis == 0 else "flip_vertical": True}
    flipped = ws.adjust(pose, shape, **kwargs)
    new = flipped.matrix(shape[1], shape[0])
    for point in ([0, 0, 1], [80, 52, 1], [13, 29, 1]):
        before, after = old @ point, new @ point
        expected = before.copy()
        expected[axis] = 2 * center[axis] - before[axis]
        np.testing.assert_allclose(after, expected, atol=1e-10)
    np.testing.assert_allclose(ws.adjust(flipped, shape, **kwargs).matrix(81, 53), old, atol=1e-10)
    both = ws.adjust(pose, shape, flip=True, flip_vertical=True).matrix(81, 53)
    np.testing.assert_allclose(both @ [13, 29, 1], 2 * center - old @ [13, 29, 1], atol=1e-10)
    assert ws.rotation_degrees(flipped) == ws.rotation_degrees(pose)
    changed = ws.adjust(pose, shape, angle=288, scale=1.3)
    np.testing.assert_allclose(changed.matrix(81, 53) @ [40, 26, 1], center, atol=1e-10)
    assert ws.rotation_degrees(changed) == 288 and changed.scale == pytest.approx(1.3)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("flips", [(), ("flip",), ("flip_vertical",), ("flip", "flip_vertical")])
def test_rotation_direction_after_flips_and_across_360(rotation, mirror, flips):
    shape = (53, 81)
    pose = gi.Pose(rotation, mirror, -13.5, .87, 7, -9)
    center_point = np.array([40, 26, 1])
    center = pose.matrix(81, 53) @ center_point
    # Exercise each quadrant and both wrap directions, including the 360 endpoint.
    for target in (0., 30., 180., 270., 359.9, 360., 0., .1, 90.):
        for flip in flips:
            before = ws.rotation_degrees(pose)
            pose = ws.adjust(pose, shape, **{flip: True})
            assert ws.rotation_degrees(pose) == before
        matrix = pose.matrix(81, 53)
        old_vector = (matrix @ [12, 39, 1] - center)[:2]
        delta = np.deg2rad(target - ws.rotation_degrees(pose))
        # Independent point oracle: positive screen angle turns a rightward vector down.
        expected = [old_vector[0] * np.cos(delta) - old_vector[1] * np.sin(delta),
                    old_vector[0] * np.sin(delta) + old_vector[1] * np.cos(delta)]
        pose = ws.adjust(pose, shape, angle=target)
        np.testing.assert_allclose((pose.matrix(81, 53) @ [12, 39, 1] - center)[:2], expected, atol=1e-10)
        np.testing.assert_allclose(pose.matrix(81, 53) @ center_point, center, atol=1e-10)
        assert ws.rotation_degrees(pose) == target
        assert pose.scale == pytest.approx(.87)


def test_rotation_zero_and_360_equivalent_and_invalid_control_values_rejected():
    pose = gi.Pose(angle=23, scale=.8, tx=7, ty=-3)
    np.testing.assert_allclose(ws.adjust(pose, (53, 81), angle=360).matrix(81, 53),
                               ws.adjust(pose, (53, 81), angle=0).matrix(81, 53), atol=1e-10)
    for bad in (-1, 361, float("nan"), float("inf"), True, "270"):
        with pytest.raises(ValueError):
            ws.adjust(pose, (53, 81), angle=bad)


def test_remembered_reference_and_placement_are_separate_per_identity(inspection_data, tmp_path):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "state"
    assert ws.remembered_reference(state, scan) is None
    assert ws.restore(state, scan, ref) is None
    alignment, display = gi.Alignment(gi.Pose(90, True, .25, .8, 7, 9)), gi.Display(0, .23, False)
    ws.remember(state, scan, ref, alignment, display)
    assert ws.remembered_reference(state, scan) == (ref.root, ref.binding)
    assert ws.restore(state, scan, ref) == (alignment, display)
    other_scan = replace(scan, binding={**scan.binding, "different_grid": True})
    assert ws.remembered_reference(state, other_scan) is None
    other_ref = replace(ref, manifest_sha256="a" * 64)
    assert ws.restore(state, scan, other_ref) is None
    newer = gi.Alignment(gi.Pose(tx=17))
    ws.remember(state, scan, ref, newer, display)
    assert ws.restore(state, scan, ref) == (newer, display)
    assert not list(state.rglob("*.tmp"))
    with pytest.raises(ValueError, match="outside original"):
        ws.remember(scan.root / "state", scan, ref, newer, display)
    with pytest.raises(ValueError, match="outside original"):
        ws.remember(ref.root / "state", scan, ref, newer, display)


def test_corrupt_state_and_failed_save_do_not_replace_previous(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "state"
    alignment, display = gi.Alignment(), gi.Display()
    ws.remember(state, scan, ref, alignment, display)
    original = ws.os.replace
    def fail(source, dest):
        raise OSError("disk full")
    monkeypatch.setattr(ws.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        ws.remember(state, scan, ref, gi.Alignment(gi.Pose(tx=5)), display)
    monkeypatch.setattr(ws.os, "replace", original)
    assert ws.restore(state, scan, ref) == (alignment, display)
    assert not list(state.rglob("*.tmp"))
    path = next(state.rglob("current.json"))
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["unknown"] = True
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError):
        ws.remembered_reference(state, scan)


def test_drag_uses_explicit_grid_and_centered_fit_is_unqualified(inspection_data):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    image = replace(gi.load_image(scan, scan.source), image_to_run=np.array([[0., -2, 7], [3, 0, 9], [0, 0, 1]]))
    moved = ws.move(gi.Pose(tx=5, ty=6), image, 4, 7)
    assert (moved.tx, moved.ty) == (-9, 18)
    initial = ws.initial_placement(scan, ref)
    h, w = ref.masks[0].shape
    np.testing.assert_allclose(initial.pose.matrix(w, h) @ [(w-1)/2, (h-1)/2, 1],
                               [(scan.width-1)/2, (scan.height-1)/2, 1])
    assert "not established" in initial.note


def test_numeric_offsets_and_drag_share_scan_axes_preserving_center(inspection_data):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    pose = ws.initial_placement(scan, ref).pose
    np.testing.assert_allclose(ws.offsets(pose, scan, ref), (0, 0), atol=1e-10)
    pose = ws.set_offsets(pose, scan, ref, x=-12.25, y=8.5)
    h, w = ref.masks[0].shape
    np.testing.assert_allclose(pose.matrix(w, h) @ [(w-1)/2, (h-1)/2, 1],
                               [(scan.width-1)/2-12.25, (scan.height-1)/2+8.5, 1])
    for kwargs in ({"angle": 90.5}, {"scale": 1.04}, {"flip": True}, {"flip_vertical": True}):
        pose = ws.adjust(pose, (h, w), **kwargs)
        np.testing.assert_allclose(ws.offsets(pose, scan, ref), (-12.25, 8.5), atol=1e-10)
    linear = pose.matrix(w, h)[:2, :2].copy()
    pose = ws.set_offsets(pose, scan, ref, x=0)
    np.testing.assert_allclose(ws.offsets(pose, scan, ref), (0, 8.5), atol=1e-10)
    np.testing.assert_array_equal(pose.matrix(w, h)[:2, :2], linear)
    image = replace(gi.load_image(scan, scan.source), image_to_run=np.array([[0., -2, 7], [3, 0, 9], [0, 0, 1]]))
    pose = ws.move(pose, image, 4, 7)
    np.testing.assert_allclose(ws.offsets(pose, scan, ref), (-14, 20.5), atol=1e-10)
    for bad in (float("nan"), float("inf"), 1e10):
        with pytest.raises(ValueError):
            ws.set_offsets(pose, scan, ref, x=bad)


def test_default_overrides_trials_and_replaces_only_explicitly(inspection_data, tmp_path):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "state"
    saved = gi.Alignment(gi.Pose(90, True, 13.5, .87, 7, -9)), gi.Display(0, .37, False, "cyan", 5)
    trial = gi.Alignment(gi.Pose(tx=99)), gi.Display()
    ws.remember(state, scan, ref, *saved, as_default=True)
    ws.remember(state, scan, ref, *trial)
    assert_same_placement(ws.restore(state, scan, ref), saved, ref)
    # Identical packages at new paths reuse settings; names alone do not determine identity.
    copied_scan = gi.load_scan(shutil.copytree(scan.root, tmp_path / "copied-scan"))
    copied_ref = gi.load_reference(shutil.copytree(ref.root, tmp_path / "copied-layout"))
    assert_same_placement(ws.restore(state, copied_scan, copied_ref), saved, ref)
    assert_same_placement(ws.restore(state, replace(scan, binding={**scan.binding, "different_grid": True}), ref), saved, ref)
    assert_same_placement(ws.restore(state, scan, replace(ref, manifest_sha256="a" * 64)), saved, ref)
    ws.remember(state, copied_scan, copied_ref, *trial, as_default=True)
    assert_same_placement(ws.restore(state, scan, ref), trial, ref)
    assert ws.remembered_reference(state, scan) == (copied_ref.root, copied_ref.binding)
    assert not list(state.rglob("*.tmp"))


@pytest.mark.parametrize("fail_index", [True, False])
def test_default_failure_preserves_previous_default(inspection_data, tmp_path, monkeypatch, fail_index):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "state"
    saved = gi.Alignment(), gi.Display()
    ws.remember(state, scan, ref, *saved, as_default=True)
    original = ws.os.replace

    def fail(source, dest):
        if (dest.name == "current.json") == fail_index:
            raise OSError("disk full")
        original(source, dest)

    monkeypatch.setattr(ws.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        ws.remember(state, scan, ref, gi.Alignment(gi.Pose(tx=5)), gi.Display(color="cyan"), as_default=True)
    assert_same_placement(ws.restore(state, scan, ref), saved, ref)
    assert not list(state.rglob("*.tmp"))


def test_corrupt_default_is_rejected_without_falling_back_to_trial(inspection_data, tmp_path):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "state"
    ws.remember(state, scan, ref, gi.Alignment(), gi.Display(), as_default=True)
    ws.remember(state, scan, ref, gi.Alignment(gi.Pose(tx=99)), gi.Display())
    path = state / "global-default.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["unknown"] = True
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError):
        ws.restore(state, scan, ref)


def assert_same_placement(actual, expected, ref):
    h, w = ref.masks[0].shape
    np.testing.assert_allclose(actual[0].pose.matrix(w, h), expected[0].pose.matrix(w, h), atol=1e-10)
    assert actual[1] == expected[1]
    assert ws.rotation_degrees(actual[0].pose) == ws.rotation_degrees(expected[0].pose)


def test_global_default_reuses_display_values_on_new_scan_geometry(inspection_data, tmp_path):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "global"
    pose = ws.adjust(ws.initial_placement(scan, ref).pose, ref.masks[0].shape, angle=300, flip=True)
    pose = ws.set_offsets(pose, scan, ref, x=12.25, y=-7.5)
    display = gi.Display(0, .37, True, "cyan", 5)
    ws.remember(state, scan, ref, gi.Alignment(pose), display, as_default=True)
    different = replace(scan, width=scan.width * 2, height=scan.height * 3, binding={"new": "video"})
    alignment, restored = ws.restore(state, different, ref)
    assert restored == display and alignment.pose.scale == pose.scale and alignment.pose.mirror == pose.mirror
    assert ws.rotation_degrees(alignment.pose) == 300
    np.testing.assert_allclose(ws.offsets(alignment.pose, different, ref), (12.25, -7.5))
    assert "unknown uncertainty" in alignment.note
    rec = json.loads((state / "global-default.json").read_text())
    rec["layer"] = "not in the next layout"
    (state / "global-default.json").write_text(json.dumps(rec))
    assert ws.restore(state, different, ref)[1].layer == -1


def test_global_atomic_replace_failure_keeps_previous_default(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    scan, ref = gi.load_scan(inspection_data[1]), gi.load_reference(inspection_data[2])
    state = tmp_path / "global"
    ws.remember(state, scan, ref, gi.Alignment(), gi.Display(), as_default=True)
    before = (state / "global-default.json").read_bytes()
    original = ws.os.replace
    def fail(source, destination):
        if destination.name == "global-default.json":
            raise OSError("disk full")
        return original(source, destination)
    monkeypatch.setattr(ws.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        ws.remember(state, scan, ref, gi.Alignment(gi.Pose(angle=45)), gi.Display(color="cyan"), as_default=True)
    assert (state / "global-default.json").read_bytes() == before
    assert not list(state.rglob("*.tmp"))
