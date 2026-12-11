"""Registration estimator tests on synthetic ground truth (r3 §9.3–§9.5; T12, T13, T13b, T41; AUD-02..05)."""

import math

import numpy as np
import pytest

from iris_core.analysis import dog, to_float
from iris_core.registration import estimate_translation, phase_correlate
from iris_testkit.synthetic import (
    fourier_shift,
    illuminate,
    modulated_lattice,
    periodic_lines,
    quantize,
    shifted_set,
    smooth_field,
    texture,
    to_uint8,
)

H, W = 384, 512


@pytest.fixture(scope="module")
def scene():
    return texture(H, W, seed=11)


@pytest.mark.parametrize("tx,ty", [(0, 0), (5, -3), (-12, 7), (0.5, -0.5), (2.3, 1.7), (-7.6, -3.4), (31, -18)])
def test_known_shift_recovered_and_sign_convention(scene, tx, ty):
    ref, src = shifted_set(scene, [(0, 0), (tx, ty)], noise_sigma_dn=1.5, seed=3)
    est = estimate_translation(ref, src, coarse=(round(tx), round(ty)) if abs(tx) > 20 else (0, 0))
    assert est.e1 is not None
    assert math.hypot(est.e1[0] - tx, est.e1[1] - ty) <= 0.25, est.e1  # r3 §19.4: synthetic-only accuracy claim
    # source(x + t) == reference(x): verify the convention on integer shifts directly
    if float(tx).is_integer() and float(ty).is_integer():
        assert est.applied == (tx, ty)


def test_cross_illumination_shift(scene):
    illum = [dict(gain=1.0), dict(gain=0.6, offset=0.1, gradient=(0.6, -0.4), gamma=1.4)]
    ref, src = shifted_set(scene, [(0, 0), (6.4, -2.2)], illum=illum, noise_sigma_dn=2.0, seed=5)
    est = estimate_translation(ref, src)
    assert math.hypot(est.e1[0] - 6.4, est.e1[1] + 2.2) <= 0.25
    assert est.disagreement <= 1.0 and not est.fixed_pattern_suspected


def _lattice_pair(scene_amp, lat_dn, gamma, noise, tx, ty, checkerboard=False):
    sc = texture(H, W, seed=21) * scene_amp + 0.4
    lat = (lat_dn * ((((np.arange(W)[None, :] % 2) ^ (np.arange(H)[:, None] % 2)) * 2) - 1.0) if checkerboard
           else modulated_lattice(H, W, lat_dn, seed=1))
    ref = to_uint8(illuminate(sc, gain=1.0), noise, 1, lat)
    src = to_uint8(illuminate(fourier_shift(sc, tx, ty), gain=0.8, gradient=(0.5, -0.3), gamma=gamma), noise, 9, lat)
    return ref, src


@pytest.mark.parametrize("lattice_dn", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("tx,ty", [(1.0, 0.0), (0.4, 0.3), (3.0, -1.0)])
def test_t41_static_sensor_lattice_does_not_capture_the_estimate(lattice_dn, tx, ty):
    ref, src = _lattice_pair(0.3, lattice_dn, 1.2, 1.0, tx, ty)
    est = estimate_translation(ref, src)
    assert math.hypot(est.e1[0] - tx, est.e1[1] - ty) <= 0.25, (est.e1, est.e0)


def test_t41_lock_detector_fires_when_full_band_estimate_is_captured():
    """Moderate scene under changed illumination + demosaic-like static lattice (the reference movie's situation):
    full-band PC (E0) is captured near zero while band-limited E1 tracks the scene and the detector fires."""
    ref, src = _lattice_pair(0.15, 4.0, 1.6, 3.0, 1.0, 1.0)
    est = estimate_translation(ref, src)
    assert math.hypot(est.e1[0] - 1.0, est.e1[1] - 1.0) <= 0.25
    assert math.hypot(est.e0[0] - 1.0, est.e0[1] - 1.0) > 0.5  # E0 captured by the sensor pattern
    assert est.lattice_e0 >= 3 and est.fixed_pattern_suspected


@pytest.mark.parametrize("pitch", [2, 4, 8, 16])
def test_t13_periodic_structure_is_flagged_ambiguous(pitch):
    lines = periodic_lines(256, 256, pitch, contrast=0.4)
    ref = quantize(lines, 1.0, seed=1)
    src = quantize(fourier_shift(lines, pitch / 2.0 if pitch > 2 else 1.0, 0.0), 1.0, seed=2)
    res, _ = phase_correlate(dog(to_float(ref), 0.5, 4.0), dog(to_float(src), 0.5, 4.0), band=(0.01, 0.5))
    assert res.ambiguity_ratio >= 0.7, (pitch, res)


def test_t13b_distinct_maxima_rule_catches_what_exclusion_window_and_forward_reverse_miss():
    # pitch-2 lines with a random vertical profile: y is determined, x is ambiguous by one period (2 px)
    lines = np.clip(periodic_lines(256, 256, 2, contrast=0.4) * (1 + 0.6 * smooth_field(256, 1, 3, 5)), 0, 1)
    ref = quantize(lines, 1.0, seed=1)
    src = quantize(np.clip(fourier_shift(lines, 1.0, 0.0), 0, 1), 1.0, seed=2)
    a, b = dog(to_float(ref), 0.5, 4.0), dog(to_float(src), 0.5, 4.0)
    fwd, _ = phase_correlate(a, b, band=(0.01, 0.5))
    rev, _ = phase_correlate(b, a, band=(0.01, 0.5))
    # forward/reverse consistency passes (it is antisymmetric by construction) ...
    assert math.hypot(fwd.shift[0] + rev.shift[0], fwd.shift[1] + rev.shift[1]) < 1e-3
    # ... and a competitor 2 px away would hide inside a 7x7 exclusion window, but the distinct-maxima rule sees it
    assert fwd.second_offset is not None and max(abs(fwd.second_offset[0]), abs(fwd.second_offset[1])) <= 3
    assert fwd.ambiguity_ratio >= 0.7


def test_ensemble_records_members_disagreement_and_integer_ambiguity(scene):
    ref, src = shifted_set(scene, [(0, 0), (0.5, 0.0)], noise_sigma_dn=1.0, seed=4)
    est = estimate_translation(ref, src)
    j = est.ensemble_json()
    assert set(j) == {"E0_fullband_lock_check", "E1_native_bandlimited_pc", "E2_proxy2x2_pc", "E3_ecc_dog2_8_diagnostic",
                      "E4_fitting_anchor_median"}
    assert j["E1_native_bandlimited_pc"] is not None and j["E2_proxy2x2_pc"] is not None
    assert est.disagreement < 0.5
    assert isinstance(est.integer_ambiguous, bool)  # a 0.5 px shift may straddle the rounding boundary across members


def test_no_overlap_reports_reason_instead_of_identity():
    a = np.zeros((64, 64), np.uint8)
    est = estimate_translation(a, a, coarse=(70, 0))
    assert est.e1 is None and est.applied is None and est.reasons  # never a silent zero
