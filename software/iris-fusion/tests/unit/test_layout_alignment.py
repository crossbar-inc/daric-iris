"""P1A: independent coordinate examples, held-out isolation, lineage and failure atomicity."""

import dataclasses
import io
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from iris_core import protocol
from iris_core.hashing import file_sha256
from iris_core.imageio import PNG_SIGNATURE
from iris_core.layout_alignment import (
    AlignmentSettings,
    Landmark,
    create_alignment,
    load_reference,
    load_session,
    orientation_matrix,
    png_dimensions,
    solve_alignment,
    transform_points,
)
from iris_worker.main import Cancelled, run_job

from .test_package_verify import _build


def reference_png(path, rgba=False):
    a = np.full((58, 70, 4 if rgba else 3), 255, np.uint8)
    a[5:40, 8:60, :3] = (190, 30, 10)
    if rgba:
        a[:, :, 3] = 180
    path.write_bytes(cv2.imencode(".png", a)[1].tobytes())
    return path


@pytest.fixture
def inputs(tmp_path):
    run, report = _build(tmp_path)
    assert report["passed"]
    return run, reference_png(tmp_path / "layer.png"), tmp_path / "sessions"


def _points():
    coords = [(10, 10), (60, 10), (60, 45), (10, 45), (30, 20), (40, 35)]
    return tuple(Landmark(f"L{i}", xy, xy, "fit" if i < 4 else "check") for i, xy in enumerate(coords))


@pytest.mark.parametrize("rotation,mirror,expected", [
    (0, False, [1, 2]), (90, False, [1, 1]), (180, False, [3, 1]), (270, False, [2, 3]),
    (0, True, [3, 2]), (90, True, [1, 3]), (180, True, [1, 1]), (270, True, [2, 1]),
])
def test_pixel_center_convention_all_orientations(rotation, mirror, expected):
    # Crop width 5, height 4. Point (11,22) is local (1,2); hand-computed expectations.
    matrix = orientation_matrix((10, 20, 15, 24), rotation, mirror)
    assert transform_points(np.array([[11, 22]]), matrix)[0].tolist() == expected


def test_held_out_points_never_change_fit_but_can_invalidate_support():
    settings = AlignmentSettings(mode="landmarks", landmarks=_points(), tolerance_px=1)
    baseline = solve_alignment(settings, (70, 58), (70, 58))
    assert baseline["status"] == "provisional_landmark_support"
    points = list(settings.landmarks)
    points[-1] = dataclasses.replace(points[-1], source=(49, 44))
    changed = solve_alignment(dataclasses.replace(settings, landmarks=tuple(points)), (70, 58), (70, 58))
    assert changed["matrix"] == baseline["matrix"]
    assert changed["metrics"]["check"]["max_px"] > 10
    assert changed["status"] == "alignment_unresolved"


def test_wrong_handedness_and_degenerate_fit_do_not_claim_alignment():
    settings = AlignmentSettings(mode="landmarks", landmarks=_points(), mirror=True, tolerance_px=1)
    assert solve_alignment(settings, (70, 58), (70, 58))["status"] == "alignment_unresolved"
    points = tuple(Landmark(str(i), (i*5, i*5), (i*5, i*5), "fit") for i in range(6))
    result = solve_alignment(dataclasses.replace(settings, landmarks=points), (70, 58), (70, 58))
    assert not any(c["admissible"] for c in result["candidates"])
    assert result["status"] == "alignment_unresolved"


def test_recovers_known_scaled_clockwise_mapping_without_using_check_points():
    points = tuple(dataclasses.replace(p, source=(2*(57-p.reference[1])+10, 2*p.reference[0]+5)) for p in _points())
    settings = AlignmentSettings(mode="landmarks", rotation=90, landmarks=points, tolerance_px=.01)
    result = solve_alignment(settings, (70, 58), (150, 150))
    assert result["status"] == "provisional_landmark_support"
    np.testing.assert_allclose(result["matrix"], [[0, -2, 124], [2, 0, 5], [0, 0, 1]], atol=1e-10)
    assert result["metrics"]["check"]["max_px"] == 0


@pytest.mark.parametrize("change", [
    {"unknown": 0}, {"schema": "other"}, {"scale": float("nan")}, {"angle": float("inf")}, {"mirror": 1},
    {"rotation": 45}, {"crop": [0, 0, 10, 1.5]}, {"crop": [10, 10, 3, 3]}, {"white_threshold": True},
    {"landmarks": [{"name": "x", "reference": [1, 2], "source": [1, 2], "role": "fit", "extra": 1}]},
])
def test_settings_reject_unknown_and_nonfinite(change):
    data = AlignmentSettings().to_json()
    data.update(change)
    with pytest.raises(ValueError):
        AlignmentSettings.from_json(data)


def test_png_interpretation_and_crop_are_explicit(tmp_path):
    png = reference_png(tmp_path / "color.png")
    ref = load_reference(png, AlignmentSettings(crop=(10, 10, 30, 30)))
    assert ref[15, 15, 3] == 255 and ref[8, 15, 3] == 0
    assert ref[50, 60, 3] == 0
    with pytest.raises(ValueError, match="alpha"):
        load_reference(png, AlignmentSettings(background="alpha"))
    alpha = reference_png(tmp_path / "alpha.png", rgba=True)
    assert load_reference(alpha, AlignmentSettings(background="alpha"))[15, 15, 3] == 180
    assert load_reference(alpha, AlignmentSettings(background="opaque"))[15, 15, 3] == 255
    with pytest.raises(ValueError, match="crop"):
        load_reference(png, AlignmentSettings(crop=(0, 0, 100, 100)))


def test_png_size_preflight_before_decode(tmp_path):
    p = tmp_path / "huge.png"
    p.write_bytes(PNG_SIGNATURE + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 100000, 100000) + bytes([8, 2, 0, 0, 0]) + b"0000")
    with pytest.raises(ValueError, match="16 MP"):
        png_dimensions(p)


def test_session_round_trip_and_source_bytes_are_immutable(inputs):
    run, reference, out = inputs
    before = {str(p): file_sha256(p) for p in run.rglob("*") if p.is_file()}
    settings = AlignmentSettings(mode="landmarks", landmarks=_points())
    result = create_alignment(run, reference, out, settings)
    root = Path(result["path"])
    rec = load_session(root)
    assert rec == result["record"]
    assert rec["solution"]["status"] == "provisional_landmark_support"
    assert rec["solution"]["physical_consistency"] == "not_tested"
    assert file_sha256(root / "source.png") == file_sha256(run / "images/reference_source.png")
    assert before == {str(p): file_sha256(p) for p in run.rglob("*") if p.is_file()}
    assert not list(out.glob(".partial-*"))


@pytest.mark.parametrize("part", ["solution", "settings", "assets", "parents", "schema"])
def test_reopen_rejects_tampering(inputs, part):
    run, reference, out = inputs
    root = Path(create_alignment(run, reference, out, AlignmentSettings())["path"])
    p = root / "session.json"
    rec = json.loads(p.read_text())
    if part == "solution":
        rec[part]["status"] = "provisional_landmark_support"
    elif part == "settings":
        rec[part]["extra"] = True
    elif part == "assets":
        rec[part]["source.png"] = "0"*64
    elif part == "parents":
        rec[part][str(reference.resolve())] = "0"*64
    else:
        rec[part] = "fake"
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        load_session(root)


def test_changed_reference_is_stale(inputs):
    run, reference, out = inputs
    root = Path(create_alignment(run, reference, out, AlignmentSettings())["path"])
    reference.write_bytes(reference.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="stale"):
        load_session(root)


@pytest.mark.parametrize("part", ["resources", "build", "source_verification"])
def test_unknown_nested_session_keys_are_rejected(inputs, part):
    run, reference, out = inputs
    root = Path(create_alignment(run, reference, out, AlignmentSettings())["path"])
    path = root / "session.json"
    rec = json.loads(path.read_text())
    rec[part]["unknown"] = True
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        load_session(root)


def test_rehashed_but_wrong_display_mapping_is_rejected(inputs):
    run, reference, out = inputs
    root = Path(create_alignment(run, reference, out, AlignmentSettings())["path"])
    path = root / "session.json"
    rec = json.loads(path.read_text())
    rec["settings"]["tx"] = 3
    rec["solution"] = solve_alignment(AlignmentSettings.from_json(rec["settings"]), (70, 58), (70, 58))
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="does not reproduce"):
        load_session(root)


def test_interrupted_publication_cannot_be_reopened_as_complete(inputs):
    run, reference, out = inputs
    root = Path(create_alignment(run, reference, out, AlignmentSettings())["path"])
    partial = root.with_name(".partial-" + root.name)
    root.rename(partial)
    with pytest.raises(ValueError, match="incomplete"):
        load_session(partial)


def test_rehashed_hidden_invalid_mask_is_rejected(inputs):
    run, reference, out = inputs
    result = create_alignment(run, reference, out, AlignmentSettings(product="best_region"))
    root = Path(result["path"])
    data = np.zeros((58, 70, 4), np.uint8)
    (root / "invalid.png").write_bytes(cv2.imencode(".png", data)[1].tobytes())
    rec = result["record"]
    rec["assets"]["invalid.png"] = file_sha256(root / "invalid.png")
    (root / "session.json").write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="does not reproduce"):
        load_session(root)


def test_cancel_during_asset_write_discards_partial_and_keeps_inputs(inputs, monkeypatch):
    import iris_core.layout_alignment as mod

    run, reference, out = inputs
    digest = file_sha256(reference)
    monkeypatch.setattr(mod, "_save_color", lambda *_: (_ for _ in ()).throw(Cancelled()))
    with pytest.raises(Cancelled):
        create_alignment(run, reference, out, AlignmentSettings())
    assert not list(out.iterdir())
    assert file_sha256(reference) == digest


def test_changed_input_during_job_discards_result(inputs):
    run, reference, out = inputs
    def progress(message):
        if message.startswith("Checking unchanged"):
            reference.write_bytes(reference.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="changed during"):
        create_alignment(run, reference, out, AlignmentSettings(), progress=progress)
    assert not list(out.iterdir())


def test_low_memory_and_output_inside_source_refused_before_writes(inputs, monkeypatch):
    import iris_core.layout_alignment as mod

    run, reference, out = inputs
    with pytest.raises(ValueError, match="outside"):
        create_alignment(run, reference, run / "views", AlignmentSettings())
    monkeypatch.setattr(mod.runtime, "memory_cap", lambda: 1)
    with pytest.raises(ValueError, match="memory"):
        create_alignment(run, reference, out, AlignmentSettings())
    assert not out.exists()


def test_worker_and_cli_share_the_same_operation(inputs):
    from iris_cli.main import build_parser

    run, reference, out = inputs
    settings = AlignmentSettings().to_json()
    config = out.parent / "settings.json"
    config.write_text(json.dumps(settings))
    args = build_parser().parse_args(["layout-align", "--run", str(run), "--reference", str(reference),
                                     "--settings", str(config), "--output", str(out)])
    assert args.func(args) == 0
    session = next(out.glob("alignment_*"))
    stream = io.StringIO()
    job = protocol.new_job("layout_open", None, str(out), session=str(session))
    assert run_job(job, stream) == 0
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert events[-1]["alignment"]["record"]["solution"]["status"] == "alignment_unresolved"
    job["params"]["extra"] = True
    assert run_job(job, io.StringIO()) == 1
