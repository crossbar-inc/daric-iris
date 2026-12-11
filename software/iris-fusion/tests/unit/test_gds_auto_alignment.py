"""Public synthetic geometry; never a fixed layout, mask or sample identity in production."""

import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from iris_core import gds_auto_alignment as auto
from iris_core import gds_inspection as core
from iris_core import inspection_workspace as workspace


def scene(angle=0., scale=1., *, side=256, inverse=False, mirror=False):
    rng = np.random.default_rng(469)
    mask = np.zeros((180, 200), np.uint8)
    for _ in range(35):
        x, y = rng.integers(12, 140, 2)
        w, h = rng.integers(3, 25, 2)
        cv2.rectangle(mask, (x, y), (x+w, y+h), 255, -1)
    reference = core.Reference(Path("public-layout"), {}, "", (mask,))
    choice = core.ImageChoice("source", "Source", Path("source.png"))
    scan = core.Scan(Path("public-scan"), {}, side, side, choice, Path("valid.png"), (choice,))
    radians = np.radians(angle)
    a, b = scale * np.cos(radians), scale * np.sin(radians)
    matrix = np.array([[a, -b, 0], [b, a, 0], [0., 0., 1]])
    if mirror:
        matrix[:2, 0] *= -1
    matrix[:2, 2] = np.array([side * .56, side * .46]) - matrix[:2, :2] @ [99.5, 89.5]
    pixels = cv2.warpAffine(mask, matrix[:2], (side, side))
    pixels = cv2.GaussianBlur(pixels, (5, 5), 1)
    if inverse:
        pixels = 255 - pixels
    noise = rng.normal(0, 3, pixels.shape)
    pixels = np.clip(pixels.astype(float) * .65 + 25 + noise, 0, 255).astype(np.uint8)
    image = core.InspectionImage(choice, pixels, np.ones(pixels.shape, bool), np.eye(3), "", "SOURCE_COMPOSITE", "")
    return scan, reference, image, matrix


@pytest.mark.parametrize("angle,scale,inverse,mirror", [(0, 1., False, False), (17, 1.12, True, False),
                                                       (92, .9, False, False), (-36, .85, False, False),
                                                       (180, 1., True, False), (-90, 1.18, False, False),
                                                       (90, .95, False, True), (13, 1.03, True, True)])
def test_recovers_offset_rotation_size_without_changing_samples(angle, scale, inverse, mirror):
    scan, reference, image, expected = scene(angle, scale, inverse=inverse, mirror=mirror)
    before = image.pixels.copy(), image.valid.copy(), reference.masks[0].copy()
    outcome = auto.estimate(scan, reference, image)
    assert outcome.accepted, outcome
    actual = outcome.alignment.pose.matrix(200, 180)
    points = np.array([[30, 30, 1], [150, 30, 1], [30, 145, 1], [150, 145, 1]]).T
    assert np.max(np.linalg.norm((actual @ points - expected @ points)[:2], axis=0)) < 7, outcome
    assert outcome.elapsed_seconds < 5
    for a, b in zip(before, (image.pixels, image.valid, reference.masks[0]), strict=True):
        np.testing.assert_array_equal(a, b)
    assert "unknown" in outcome.alignment.note


@pytest.mark.parametrize("kind", ["blank", "invalid", "unrelated", "symmetric"])
def test_uninformative_images_do_not_claim_alignment(kind):
    scan, reference, image, _ = scene()
    if kind == "blank":
        image = replace(image, pixels=np.full_like(image.pixels, 80))
    elif kind == "invalid":
        image = replace(image, valid=np.zeros_like(image.valid))
    elif kind == "unrelated":
        image = replace(image, pixels=np.random.default_rng(17).integers(0, 255, image.pixels.shape, dtype=np.uint8))
    else:
        mask = np.zeros((180, 200), np.uint8)
        cv2.rectangle(mask, (45, 45), (154, 134), 255, 3)
        reference = replace(reference, masks=(mask,))
        image = replace(image, pixels=cv2.copyMakeBorder(mask, 38, 38, 28, 28, cv2.BORDER_CONSTANT))
    outcome = auto.estimate(scan, reference, image)
    assert not outcome.accepted, outcome
    assert outcome.alignment.pose == workspace.initial_placement(scan, reference).pose
    assert "adjust layout manually" in outcome.alignment.note


def test_deadline_and_cancellation_never_accept_partial_search():
    scan, reference, image, _ = scene()
    expired = auto.estimate(scan, reference, image, deadline=time.monotonic() - 1)
    assert not expired.accepted and expired.candidates == 0 and "budget" in expired.reason
    started = time.monotonic()
    early = auto.estimate(scan, reference, image, deadline=started + .08)
    assert not early.accepted and "budget" in early.reason
    assert time.monotonic() - started < .5

    def cancel():
        raise InterruptedError("cancelled by test")

    with pytest.raises(InterruptedError, match="cancelled by test"):
        auto.estimate(scan, reference, image, cancel_check=cancel)


def test_completed_search_repeatable_and_large_images_bounded():
    scan, reference, image, _ = scene(17, 1.12)
    a = auto.estimate(scan, reference, image)
    b = auto.estimate(scan, reference, image)
    assert a.accepted and a.alignment == b.alignment and a.score == b.score and a.candidates == b.candidates
    scale = 10
    big = replace(image, pixels=cv2.resize(image.pixels, (2560, 2560)),
                  valid=np.ones((2560, 2560), bool))
    big_ref = replace(reference, masks=(cv2.resize(reference.masks[0], (2000, 1800)),))
    outcome = auto.estimate(replace(scan, width=2560, height=2560), big_ref, big)
    assert outcome.accepted and outcome.elapsed_seconds < 5
    # Resampling maps account for pixel-center translations, rather than scaling offsets only.
    small_matrix = a.alignment.pose.matrix(200, 180)
    big_matrix = outcome.alignment.pose.matrix(2000, 1800)
    center = np.array([99.5, 89.5, 1])
    big_center = np.array([999.5, 899.5, 1])
    assert np.linalg.norm((big_matrix @ big_center)[:2] / scale - (small_matrix @ center)[:2]) < 3


def test_rejects_unverified_choice_or_unmatched_grid():
    scan, reference, image, _ = scene()
    for changed in (replace(image, choice=replace(image.choice, key="processed")),
                    replace(image, image_to_run=np.diag([2., 2., 1.])),
                    replace(image, pixels=image.pixels[:100])):
        with pytest.raises(ValueError, match="verified run-grid scan"):
            auto.estimate(scan, reference, changed)


def test_verified_cleanup_is_analysis_only_and_allowed():
    scan, reference, image, _ = scene(17, 1.12)
    choice = replace(image.choice, key="cleanup", label="Noise & Seam Cleanup")
    image = replace(image, choice=choice, artifact_class="NUMERICAL_VIEW")
    scan = replace(scan, choices=(*scan.choices, choice))
    assert auto.estimate(scan, reference, image).accepted
    with pytest.raises(ValueError, match="verified run-grid scan"):
        auto.estimate(scan, reference, replace(image, artifact_class="GENERATIVE_ILLUSTRATION"))


def macro_scene(angle=0., scale=1., mirror=False):
    """Different microtexture/polarity with a shared asymmetric arrangement of large blocks."""
    rng = np.random.default_rng(7601)
    h, w = 380, 440
    yy, xx = np.indices((h, w))
    quiet = np.zeros((h, w), np.uint8)
    for x, y, rw, rh in ((45, 65, 220, 70), (180, 115, 165, 130), (265, 55, 55, 90)):
        cv2.rectangle(quiet, (x, y), (x + rw, y + rh), 1, -1)
    layout = np.where(quiet, 110 + rng.normal(0, 16, (h, w)),
                      175 - 110 * (xx % 17 < 2) - 30 * (yy % 67 < 2))
    photo = np.where(quiet, 20 + rng.normal(0, 2, (h, w)),
                     80 + 55 * np.cos(xx * 2 * np.pi / 14) + rng.normal(0, 3, (h, w)))
    layout = np.clip(layout, 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(np.clip(photo, 0, 255).astype(np.uint8), (5, 5), 1)
    theta = np.radians(angle)
    matrix = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0., 0., 1.]])
    matrix[:2, :2] *= scale
    if mirror:
        matrix[:2, 0] *= -1
    matrix[:2, 2] = [310., 285.] - matrix[:2, :2] @ [(w-1)/2, (h-1)/2]
    pixels = cv2.warpAffine(photo, matrix[:2], (620, 590), borderValue=10)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), matrix[:2], (620, 590), flags=cv2.INTER_NEAREST) > 0
    choice = core.ImageChoice("cleanup", "Noise & Seam Cleanup", Path("cleanup.png"))
    scan = core.Scan(Path("public-scan"), {}, 620, 590, choice, Path("valid.png"), (choice,))
    reference = core.Reference(Path("public-layout"), {}, "", (layout,))
    image = core.InspectionImage(choice, pixels, valid, np.eye(3), "", "NUMERICAL_VIEW", "")
    return scan, reference, image, matrix


@pytest.mark.parametrize("angle,scale,mirror", [(0, 1., False), (181, .95, True), (27, 1.1, False), (272, .85, True)])
def test_large_regions_survive_different_fine_texture(angle, scale, mirror):
    scan, reference, image, expected = macro_scene(angle, scale, mirror)
    before = image.pixels.copy(), image.valid.copy(), reference.masks[0].copy()
    outcome = auto.estimate(scan, reference, image)
    assert outcome.accepted, outcome
    if angle == 27:
        assert outcome.reason.startswith("large-region match"), outcome
    points = np.array([[60, 60, 1], [360, 60, 1], [60, 300, 1], [360, 300, 1]]).T
    actual = outcome.alignment.pose.matrix(440, 380)
    # Cross-modality segmentation has uncertain boundaries: this is a coarse
    # placement, bounded to 5% of the layout's span rather than pixel metrology.
    assert np.max(np.linalg.norm((actual @ points - expected @ points)[:2], axis=0)) < .05 * 440 * scale, outcome
    assert outcome.elapsed_seconds < 5
    for a, b in zip(before, (image.pixels, image.valid, reference.masks[0]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_quarter_turn_swaps_rectangular_scale_search_bounds():
    scan, reference, image, _ = scene()
    mask = cv2.resize(reference.masks[0], (360, 90), interpolation=cv2.INTER_NEAREST)
    expected = np.array([[0., -1., 135.], [1., 0., 29.], [0., 0., 1.]])
    pixels = cv2.GaussianBlur(cv2.warpAffine(mask, expected[:2], (180, 420)), (5, 5), .8)
    scan = replace(scan, width=180, height=420)
    reference = replace(reference, masks=(mask,))
    image = replace(image, pixels=pixels, valid=np.ones(pixels.shape, bool))
    outcome = auto.estimate(scan, reference, image)
    assert outcome.accepted, outcome
    points = np.array([[20, 20, 1], [320, 20, 1], [20, 70, 1], [320, 70, 1.]]).T
    actual = outcome.alignment.pose.matrix(360, 90)
    assert np.max(np.linalg.norm((actual @ points - expected @ points)[:2], axis=0)) < 9, outcome
