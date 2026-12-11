"""Known geometry and uninformative local evidence, independent of private imagery."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from iris_core import gds_auto_alignment as auto

from .test_gds_auto_alignment import macro_scene, scene


def biased_seed(matrix, shape, *, factor=.96, offset=(4., -3.)):
    h, w = shape
    center = matrix @ [(w - 1) / 2, (h - 1) / 2, 1]
    biased = matrix.copy()
    biased[:2, :2] *= factor
    biased[:2, 2] = center[:2] + offset - biased[:2, :2] @ [(w - 1) / 2, (h - 1) / 2]
    return auto._Candidate(.9, 0., factor, np.linalg.det(biased[:2, :2]) < 0, biased)


@pytest.mark.parametrize("maker", [scene, macro_scene])
@pytest.mark.parametrize("angle,mirror", [(0, False), (17, False), (90, False), (181, True)])
def test_refinement_reduces_known_size_offset_error_and_holds_orientation(maker, angle, mirror):
    _, reference, image, expected = maker(angle, 1., mirror=mirror)
    shape = reference.masks[-1].shape
    seed = biased_seed(expected, shape)
    before = image.pixels.copy(), image.valid.copy(), reference.masks[-1].copy()
    result, count = auto._refine_size_offset(seed, image, reference, lambda: None)
    assert result is not seed and 9 <= count <= 26
    h, w = shape
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    error = lambda matrix: np.max(np.linalg.norm((matrix @ corners - expected @ corners)[:2], axis=0))  # noqa: E731
    assert error(result.matrix) < .65 * error(seed.matrix)
    # Bound a useful coarse correction, not physical or pixel-level metrology.
    assert error(result.matrix) < .02 * max(shape)
    scale = np.linalg.norm(result.matrix[:2, 0]) / np.linalg.norm(seed.matrix[:2, 0])
    np.testing.assert_allclose(result.matrix[:2, :2], scale * seed.matrix[:2, :2], atol=1e-12)
    for a, b in zip(before, (image.pixels, image.valid, reference.masks[-1]), strict=True):
        np.testing.assert_array_equal(a, b)
    repeated, repeated_count = auto._refine_size_offset(seed, image, reference, lambda: None)
    np.testing.assert_array_equal(result.matrix, repeated.matrix)
    assert count == repeated_count


@pytest.mark.parametrize("kind", ["blank", "invalid", "outside_window", "repeated"])
def test_unsupported_local_adjustment_keeps_coarse_pose(kind):
    _, reference, image, matrix = scene()
    seed = biased_seed(matrix, reference.masks[-1].shape)
    if kind == "blank":
        image = replace(image, pixels=np.full_like(image.pixels, 80))
    elif kind == "invalid":
        image = replace(image, valid=np.zeros_like(image.valid))
    elif kind == "outside_window":
        seed = biased_seed(matrix, reference.masks[-1].shape, offset=(30., -30.))
    else:
        yy, xx = np.indices(image.pixels.shape)
        grid = np.uint8(((xx // 8 + yy // 8) % 2) * 255)
        image = replace(image, pixels=grid)
        # A small repeated patch has multiple equally plausible locations; the
        # boundary of an entire identical image would uniquely constrain its fit.
        patch = grid[64:192, 64:192].copy()
        reference = replace(reference, masks=(patch,))
        seed = biased_seed(np.eye(3), patch.shape, factor=1, offset=(68., 68.))
    result, _ = auto._refine_size_offset(seed, image, reference, lambda: None)
    assert result is seed


@pytest.mark.parametrize("factor", [.96, 1.04])
@pytest.mark.parametrize("angle", [13, 27, 43])
def test_different_directional_texture_does_not_bias_size_and_offset(factor, angle):
    # Independent wiring patterns share only the block geometry. Starting too
    # small or too large must converge to the same structure, not a wiring phase.
    _, reference, image, expected = macro_scene(angle)
    h, w = reference.masks[-1].shape
    seed = biased_seed(expected, (h, w), factor=factor)
    result, _ = auto._refine_size_offset(seed, image, reference, lambda: None)
    points = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    error = np.max(np.linalg.norm((result.matrix @ points - expected @ points)[:2], axis=0))
    assert error < .01 * max(h, w)


@pytest.mark.parametrize("angle", [0, 13, 27, 43, 90, 181, 272])
@pytest.mark.parametrize("factor", [.96, 1.04])
def test_perimeter_cues_stabilize_refinement_across_different_wiring(angle, factor):
    _, reference, image, expected = macro_scene(angle, 1., mirror=angle > 180)
    h, w = reference.masks[-1].shape
    rim = np.zeros((h, w), np.uint8)
    cv2.rectangle(rim, (9, 9), (w - 10, h - 10), 255, 2)
    reference = replace(reference, masks=(np.maximum(reference.masks[-1], rim),))
    projected = cv2.warpAffine(rim, expected[:2], (image.pixels.shape[1], image.pixels.shape[0]))
    image = replace(image, pixels=np.maximum(image.pixels, projected))
    seed = biased_seed(expected, (h, w), factor=factor)
    result, _ = auto._refine_size_offset(seed, image, reference, lambda: None)
    points = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    error = np.max(np.linalg.norm((result.matrix @ points - expected @ points)[:2], axis=0))
    assert error < .0075 * max(h, w)


def test_invalid_samples_cannot_change_refinement_and_coarse_guard_can_veto():
    _, reference, image, matrix = macro_scene(17.)
    seed = biased_seed(matrix, reference.masks[-1].shape)
    valid = image.valid.copy()
    cv2.rectangle(valid.view(np.uint8), (275, 150), (350, 205), 0, -1)
    pixels = image.pixels.copy()
    pixels[~valid] = 0
    a = replace(image, pixels=pixels.copy(), valid=valid)
    pixels[~valid] = np.random.default_rng(77).integers(0, 256, np.count_nonzero(~valid), dtype=np.uint8)
    b = replace(image, pixels=pixels, valid=valid)
    first, _ = auto._refine_size_offset(seed, a, reference, lambda: None)
    second, _ = auto._refine_size_offset(seed, b, reference, lambda: None)
    assert first is not seed
    np.testing.assert_array_equal(first.matrix, second.matrix)
    guarded, _ = auto._refine_size_offset(seed, a, reference, lambda: None, lambda _: False)
    assert guarded is seed


@pytest.mark.parametrize("exception", [InterruptedError, TimeoutError])
def test_mid_refinement_cancellation_or_deadline_never_returns_partial_pose(exception):
    _, reference, image, matrix = macro_scene(17.)
    seed = biased_seed(matrix, reference.masks[-1].shape)
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise exception("stop incomplete refinement")

    with pytest.raises(exception, match="incomplete refinement"):
        auto._refine_size_offset(seed, image, reference, check)


@pytest.mark.parametrize("angle,mirror", [(0, False), (17, False), (90, True), (181, True)])
def test_structures_resolve_competing_region_poses_and_underestimated_size(angle, mirror):
    _, reference, image, expected = macro_scene(angle, mirror=mirror)
    shape = reference.masks[-1].shape
    # Segmentation gives a 9% undersized seed and a plausible competing location.
    # The ordinary 8% fit must keep the seed at its boundary; the ambiguous-pose
    # fit must find an interior optimum and prefer it to the false location.
    seed = biased_seed(expected, shape, factor=.91, offset=(0., 0.))
    rival = replace(seed, score=.89, matrix=seed.matrix.copy())
    rival.matrix[:2, 2] += [65., -45.]
    before = image.pixels.copy(), image.valid.copy(), reference.masks[-1].copy()
    ordinary, _ = auto._refine_size_offset(seed, image, reference, lambda: None)
    assert ordinary is seed
    result, count = auto._resolve_region_ambiguity([seed, rival], image, reference, lambda: None, lambda _: .8)
    assert result is not None and count > 0
    h, w = shape
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    error = np.max(np.linalg.norm((result.matrix @ corners - expected @ corners)[:2], axis=0))
    assert error < .02 * max(shape)
    for a, b in zip(before, (image.pixels, image.valid, reference.masks[-1]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_structural_disambiguation_keeps_repeated_matches_unknown():
    _, reference, image, expected = scene()
    # Two identical, independently supported placements really are ambiguous.
    tile = image.pixels
    image = replace(image, pixels=np.hstack((tile, tile)), valid=np.ones((tile.shape[0], 2 * tile.shape[1]), bool))
    seed = biased_seed(expected, reference.masks[-1].shape, factor=1., offset=(0., 0.))
    rival = replace(seed, matrix=seed.matrix.copy())
    rival.matrix[0, 2] += tile.shape[1]
    result, _ = auto._resolve_region_ambiguity([seed, rival], image, reference, lambda: None, lambda _: .8)
    assert result is None


def test_disambiguation_keeps_region_gate_and_rejects_excessive_alternatives():
    _, reference, image, expected = macro_scene()
    seed = biased_seed(expected, reference.masks[-1].shape, factor=1., offset=(0., 0.))
    weak = replace(seed, score=.70)
    result, _ = auto._resolve_region_ambiguity([weak], image, reference, lambda: None, lambda _: .8)
    assert result is None
    candidates = []
    for x in range(7):
        matrix = seed.matrix.copy()
        matrix[0, 2] += x * 100
        candidates.append(replace(seed, matrix=matrix))
    result, count = auto._resolve_region_ambiguity(candidates, image, reference, lambda: None, lambda _: .8)
    assert result is None and count == 0


@pytest.mark.parametrize("exception", [InterruptedError, TimeoutError])
def test_disambiguation_aborts_before_accepting_incomplete_evidence(exception):
    _, reference, image, expected = macro_scene()
    seed = biased_seed(expected, reference.masks[-1].shape)
    rival = replace(seed, matrix=seed.matrix.copy())
    rival.matrix[0, 2] += 80
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 10:
            raise exception("incomplete structural evidence")

    with pytest.raises(exception, match="incomplete structural evidence"):
        auto._resolve_region_ambiguity([seed, rival], image, reference, check, lambda _: .8)
