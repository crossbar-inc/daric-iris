"""Public, synthetic checks of the bounded reference-only alignment candidate."""

import cv2
import numpy as np
import pytest

from iris_core.layout_refinement import BOUNDS, Region, correction_matrix, field_scores, prepare_fields, refine


def fixture():
    a = np.full((512, 512), 25, np.uint8)
    for x, y, w, h, color in [(85, 90, 95, 60, 190), (290, 80, 110, 90, 120),
                               (110, 280, 110, 145, 220), (310, 260, 85, 120, 165)]:
        cv2.rectangle(a, (x, y), (x+w, y+h), color, -1)
    cv2.circle(a, (270, 235), 34, 245, -1)
    cv2.line(a, (80, 220), (400, 210), 140, 9)
    return a, np.ones_like(a, dtype=bool), [Region("whole", (0, 0, 512, 512))]


@pytest.mark.parametrize("parameters", [(7., -9., 0., 0.), (4., -5., .6, .01), (-3., 6., -.5, -.01)])
def test_recovers_public_similarity_with_native_pixel_accuracy(parameters):
    a, valid, regions = fixture()
    matrix = correction_matrix(parameters, a.shape)
    b = cv2.warpAffine(a, matrix[:2], (512, 512), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=25)
    before = a.copy(), b.copy()
    result = refine(a, b, valid, valid, regions)
    points = np.array([[100, 100, 1], [400, 100, 1], [400, 400, 1], [100, 400, 1]])
    actual = np.array(result["correction_matrix"])
    error = np.linalg.norm(points @ actual[:2].T - points @ matrix[:2].T, axis=1)
    assert max(error) < 2.0
    assert result["objective_evaluations"] <= 300
    assert not result["physical_alignment_qualified"]
    assert np.array_equal(a, before[0]) and np.array_equal(b, before[1])


def test_identity_contrast_reversal_and_determinism():
    a, valid, regions = fixture()
    one = refine(a, 255-a, valid, valid, regions)
    two = refine(a, 255-a, valid, valid, regions)
    assert one == two
    assert np.max(np.abs(one["parameters"][:2])) <= 1
    assert one["physical_uncertainty"] == "unknown"


def test_no_source_data_outside_fit_box_enters_filter_or_sampler():
    a, valid, _ = fixture()
    regions = [Region("fit", (40, 40, 245, 465))]
    b = a.copy()
    changed = a.copy()
    changed[:, 245:] = 255-changed[:, 245:]
    changed[:40] = 255
    changed[465:] = 255
    changed[:, :40] = 255
    f1 = prepare_fields(a, b, valid, valid, regions, 6)
    f2 = prepare_fields(a, changed, valid, valid, regions, 6)
    for parameters in [(0, 0, 0, 0), (32, -32, 1, .02), (-32, 32, -1, -.02)]:
        assert field_scores(f1, parameters, a.shape) == field_scores(f2, parameters, a.shape)


def test_flat_invalid_and_unsupported_input_fail_explicitly():
    a, valid, regions = fixture()
    for source, mask in [(np.zeros_like(a), valid), (a, np.zeros_like(valid))]:
        with pytest.raises(ValueError, match="insufficient"):
            refine(a, source, valid, mask, regions)
    with pytest.raises(ValueError, match="boolean"):
        refine(a, a, valid, valid.astype(np.uint8), regions)
    with pytest.raises(ValueError, match="outside"):
        refine(a, a, valid, valid, [Region("bad", (-1, 0, 300, 300))])
    with pytest.raises(ValueError, match="too small"):
        refine(a, a, valid, valid, [Region("bad", (0, 0, 64, 64))])
    with pytest.raises(ValueError, match="finite"):
        correction_matrix([0, 0, float("nan"), 0], a.shape)


def test_invalid_halo_cannot_be_used_as_a_matching_edge():
    a, valid, regions = fixture()
    valid[:, 200:220] = False
    fields = prepare_fields(a, a, valid, valid, regions, 6)
    assert all(np.all((f.xy[:, 0] < 180) | (f.xy[:, 0] >= 240)) for f in fields)


def test_repeated_pattern_never_claims_physical_qualification_and_bounds_hold():
    a = np.tile(np.where(np.arange(512) % 64 < 32, 30, 220).astype(np.uint8), (512, 1))
    valid = np.ones_like(a, dtype=bool)
    result = refine(a, np.roll(a, 80, axis=1), valid, valid, [Region("repeated", (0, 0, 512, 512))])
    assert np.all(np.abs(result["parameters"]) <= BOUNDS)
    assert not result["physical_alignment_qualified"]


def test_transform_center_and_cancellation():
    matrix = correction_matrix([7, -3, 90, 0], (101, 101))
    np.testing.assert_allclose(matrix @ [50, 50, 1], [57, 47, 1], atol=1e-12)
    np.testing.assert_allclose(matrix @ [60, 50, 1], [57, 57, 1], atol=1e-12)
    a, valid, regions = fixture()
    events = []
    def check():
        if events:
            raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError, match="cancelled"):
        refine(a, a, valid, valid, regions, cancel_check=check, progress=events.append)
    assert len(events) == 1
