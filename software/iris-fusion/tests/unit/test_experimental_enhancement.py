import cv2
import numpy as np
import pytest

from iris_core.experimental_enhancement import (
    Candidate,
    blur,
    reference_blur_fit,
    render,
    render_on_base,
    safe_support,
    transition_weights,
)


@pytest.mark.parametrize("cfg", [Candidate("A"), Candidate("A", strength=2), Candidate("B"),
                                 Candidate("B", guidance=.25), Candidate("C", sigma=2)])
def test_immutable_deterministic_bounded_and_no_painting(cfg):
    rng = np.random.default_rng(57)
    source = rng.integers(0, 256, (160, 180), np.uint8)
    original = source.copy()
    valid = np.ones(source.shape, bool)
    valid[0] = False
    safe = valid.copy()
    safe[:, :30] = False
    ref = rng.integers(0, 256, source.shape, np.uint8)
    a = render(source, valid, safe, cfg, ref, safe)
    assert np.array_equal(a, render(source, valid, safe, cfg, ref, safe))
    assert np.array_equal(source, original)
    assert not a[0].any()
    assert np.array_equal(a[valid & ~safe], source[valid & ~safe])
    assert np.abs(a[safe].astype(int) - source[safe]).max() <= 32
    flat = np.full(source.shape, 80, np.uint8)
    assert np.all(render(flat, valid, safe, cfg, ref, safe)[valid] == 80)


def test_zero_support_equals_scan_control():
    rng = np.random.default_rng(1)
    x = rng.integers(20, 180, (80, 90), np.uint8)
    yes, no = np.ones(x.shape, bool), np.zeros(x.shape, bool)
    a = render(x, yes, yes, Candidate("B"))
    b = render(x, yes, yes, Candidate("B", guidance=.25), x.T.copy().reshape(x.shape), no)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("value", [{"family": "A", "extra": 2}, {"family": "D"}, {"family": "A", "noise_dn": float("nan")},
                                   {"family": "B", "guidance": .26}, {"family": "C", "guidance": .1},
                                   {"family": "A", "strength": True}])
def test_strict_settings(value):
    with pytest.raises(ValueError):
        Candidate.from_json(value)


def test_missing_seam_evidence_is_excluded():
    shape = (300, 400)
    valid, status = np.ones(shape, bool), np.ones(shape, np.uint8)
    slots, residual = np.zeros(shape, np.uint16), np.zeros(shape, np.float32)
    slots[:, 200:] = 1
    residual[150, 90] = np.nan
    safe = safe_support(valid, slots, residual, status)
    assert not safe[150, 90] and not safe[:, 135:265].any()
    assert safe[150, 300]


def test_c_dependency_cannot_cross_64_pixel_guard():
    x = np.full((180, 200), 100, np.uint8)
    changed = x.copy()
    changed[:, :20] = 220
    yes = np.ones(x.shape, bool)
    a = render(x, yes, yes, Candidate("C", sigma=2))
    b = render(changed, yes, yes, Candidate("C", sigma=2))
    assert np.array_equal(a[:, 84:], b[:, 84:])


def test_reference_blur_refuses_flat_and_recovers_exact_model():
    flat = np.ones((120, 120), np.uint8) * 80
    assert not reference_blur_fit([flat] * 3, [flat] * 3)["supported"]
    ref = np.zeros((160, 180), np.uint8)
    for y in range(20, 140, 20):
        cv2.line(ref, (20, y), (150, y), 200, 3)
    observed = np.rint(blur(ref.astype(np.float32), 1.5, 2.)).astype(np.uint8)
    result = reference_blur_fit([observed] * 3, [ref] * 3)
    assert result["supported"] and result["sigma"] == 1.5


def test_wrong_reference_changes_only_bounded_directional_derivative():
    rng = np.random.default_rng(5701)
    ref = np.zeros((180, 180), np.uint8)
    ref[40:44, 20:160] = 160
    ref[75:79, 20:160] = 160
    x = np.clip(blur(ref.astype(np.float32), 1.3) + 25 + rng.normal(0, 4, ref.shape), 0, 255).astype(np.uint8)
    yes = np.ones(ref.shape, bool)
    good = render(x, yes, yes, Candidate("B", guidance=.25), ref, yes)
    wrong = render(x, yes, yes, Candidate("B", guidance=.25), ref.T.copy(), yes)
    assert np.count_nonzero(good != wrong) > 0
    assert np.max(np.abs(good.astype(int) - wrong.astype(int))) <= 8


def test_transition_has_zero_boundary_and_bounded_slope():
    safe = np.zeros((120, 160), bool)
    safe[10:110, 10:150] = True
    weights = transition_weights(safe)
    assert weights.dtype == np.float32 and not weights[~safe].any()
    assert weights[60, 10] == 0 and weights[60, 42] == 1
    assert np.all(np.diff(weights[60, 10:43]) >= 0)
    # A worst-case constant 32-DN correction introduces <=1.5 DN/pixel
    # through the fade, instead of a 32-DN discontinuity at its boundary.
    assert np.abs(np.diff(weights[60]) * 32).max() <= 1.5
    assert not transition_weights(np.zeros_like(safe)).any()
    all_true = transition_weights(np.ones_like(safe))
    assert not all_true[[0, -1]].any() and not all_true[:, [0, -1]].any()


def test_numerical_base_preserved_at_seams_and_zero_guidance_matches_control():
    rng = np.random.default_rng(5801)
    base = rng.integers(15, 230, (180, 220), np.uint8)
    valid = np.ones(base.shape, bool)
    valid[0] = False
    safe = valid.copy()
    safe[:, 90:130] = False
    weights = transition_weights(safe)
    ref = rng.integers(0, 256, base.shape, np.uint8)
    snapshots = [a.copy() for a in (base, valid, safe, weights, ref)]
    a = render_on_base(base, valid, safe, Candidate("B"), weights=weights)
    b = render_on_base(base, valid, safe, Candidate("B", guidance=.25), ref,
                       np.zeros_like(safe), weights=weights)
    assert np.array_equal(a, b)
    assert np.array_equal(a, render_on_base(base, valid, safe, Candidate("B"), weights=weights))
    assert np.array_equal(a[valid & (weights == 0)], base[valid & (weights == 0)])
    assert not a[~valid].any()
    assert np.abs(a.astype(int) - base.astype(int))[valid].max() <= 32
    for original, current in zip(snapshots, (base, valid, safe, weights, ref), strict=True):
        assert np.array_equal(original, current)
    flat = np.full_like(base, 70)
    output = render_on_base(flat, valid, safe, Candidate("B", guidance=.25), ref, safe, weights=weights)
    assert np.all(output[valid] == 70)


@pytest.mark.parametrize("width", [0, 257, True, 1.5])
def test_transition_rejects_invalid_width(width):
    with pytest.raises(ValueError):
        transition_weights(np.ones((10, 10), bool), width)


@pytest.mark.parametrize("bad", [float("nan"), -.1, 1.1])
def test_base_renderer_rejects_invalid_weights(bad):
    x = np.ones((8, 9), np.uint8)
    yes = np.ones(x.shape, bool)
    weights = np.full(x.shape, bad, np.float32)
    with pytest.raises(ValueError):
        render_on_base(x, yes, yes, Candidate("B"), weights=weights)


def test_base_renderer_rejects_weight_outside_support():
    x = np.ones((8, 9), np.uint8)
    yes, no = np.ones(x.shape, bool), np.zeros(x.shape, bool)
    with pytest.raises(ValueError):
        render_on_base(x, yes, no, Candidate("B"), weights=np.ones(x.shape, np.float32))
