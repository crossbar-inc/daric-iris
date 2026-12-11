"""Appearance-graph validation (r3 §8.3, §9.4, §9.7; T14–T16, T43, T44; audit AUD-01)."""

import math

import cv2
import numpy as np
import pytest

from iris_core.registration import estimate_translation
from iris_core.validation import ValidationParams, validate_edge, validate_graph
from iris_testkit.synthetic import fourier_shift, texture, to_uint8

H, W = 512, 640
P = ValidationParams(patch=128)


def layered(weights, shift=(0.0, 0.0), seed=0, noise=1.5):
    """Frame = mix of two rigidly attached appearance layers (illumination-dependent visibility), then shifted."""
    l1, l2 = texture(H, W, seed=31, features=80), texture(H, W, seed=77, features=80)
    img = weights[0] * l1 + weights[1] * l2 + 0.2 * (1 - sum(weights))
    return to_uint8(np.clip(fourier_shift(img, *shift), 0, 1), noise, seed)


@pytest.fixture(scope="module")
def chain():
    """A (reference) ~ B ~ C, while C shares little appearance with A: C can only be validated through B."""
    shifts = {0: (0.0, 0.0), 1: (2.0, -1.0), 2: (-3.0, 2.0)}
    frames = {0: layered((1.0, 0.0), shifts[0], 1), 1: layered((0.55, 0.45), shifts[1], 2), 2: layered((0.05, 0.95), shifts[2], 3)}
    direct = {f: estimate_translation(frames[0], frames[f]).e1 for f in frames}
    return frames, shifts, direct


def pair_est(frames):
    return lambda u, v: estimate_translation(frames[u], frames[v]).e1


def test_direct_edge_passes_for_similar_appearance(chain):
    frames, shifts, direct = chain
    e = validate_edge(frames[0], frames[1], 0, 1, direct[1], None, None, P)
    assert e.passed and e.weight >= 6 and e.holdout_median_residual < 0.5
    assert math.hypot(e.fit_median[0] - 2.0, e.fit_median[1] + 1.0) < 0.3  # E4: measured by fitting anchors


def test_dissimilar_frame_validated_only_through_the_graph(chain):
    frames, shifts, direct = chain
    direct_edge = validate_edge(frames[0], frames[2], 0, 2, direct[2], None, None, P)
    g = validate_graph(0, frames, direct, {1: [0, 2], 2: [1]}, {}, {0: "ok", 1: "ok", 2: "ok"}, P, pair_estimate=pair_est(frames))
    assert g.status[1] == "validated"
    if not direct_edge.passed:  # the situation of the reference movie: no direct local validation
        assert g.paths[2] == [2, 1, 0]
    assert g.status[2] == "validated" and g.loop_closure[2] < P.loop_closure_limit


def test_t43_injected_direct_error_is_not_validated(chain):
    frames, shifts, direct = chain
    bad = dict(direct)
    bad[2] = (direct[2][0] + 2.0, direct[2][1])  # applied shift would be wrong by 2 px
    g = validate_graph(0, frames, bad, {1: [0, 2], 2: [1]}, {}, {0: "ok", 1: "ok", 2: "ok"}, P, pair_estimate=pair_est(frames))
    assert g.status[2] != "validated"  # loop closure (independent edge measurements) exposes the error


def test_t14_rotation_is_unsupported_motion():
    a = layered((1.0, 0.0), (0, 0), 1)
    m = cv2.getRotationMatrix2D((W / 2, H / 2), 0.4, 1.0)  # 0.4 deg -> ~2.3 px at the corners
    b = cv2.warpAffine(a, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    e = validate_edge(a, b, 0, 1, estimate_translation(a, b).e1, None, None, P)
    assert not e.passed and any("unsupported motion" in r for r in e.reasons), e.reasons


def test_t44_non_rigid_interior_shift_creates_local_contradictions():
    """Production patch size (256 px). B is a second frame with INDEPENDENT noise: copying A's noise would create a
    static pattern that competes with the true motion (the fixed-pattern problem itself)."""
    h, w = 1024, 1280
    scene = texture(h, w, seed=31, features=160)
    a = to_uint8(scene, 1.5, 1)
    b = to_uint8(scene, 1.5, 2)
    moved = to_uint8(np.clip(fourier_shift(scene, 3.0, 0.0), 0, 1), 1.5, 2)
    b[256:768, 384:896] = moved[256:768, 384:896]  # interior moved 3 px, perimeter rigid
    e = validate_edge(a, b, 0, 1, (0.0, 0.0), None, None, ValidationParams())
    assert e.contradictions, "interior disagreement must be reported where reliable patches exist"
    for x0, y0, x1, y1 in e.contradictions:  # every contradiction overlaps the moved interior
        assert x1 > 384 and x0 < 896 and y1 > 256 and y0 < 768


def test_frame_without_any_validated_path_is_inferred_not_validated(chain):
    frames, shifts, direct = chain
    g = validate_graph(0, {0: frames[0], 2: frames[2]}, {0: direct[0], 2: direct[2]}, {}, {}, {0: "ok", 2: "ok"}, P,
                       pair_estimate=pair_est(frames))
    if not g.edges[(0, 2)].passed:
        assert g.status[2] == "inferred" and g.paths[2] is None


def test_rejected_frames_stay_rejected(chain):
    frames, shifts, direct = chain
    g = validate_graph(0, frames, direct, {1: [0], 2: [1]}, {}, {0: "ok", 1: "ok", 2: "rejected"}, P, pair_estimate=pair_est(frames))
    assert g.status[2] == "rejected" and g.status[0] == "reference"


def test_t44_frame_with_reliable_local_contradiction_is_inferred_not_validated():
    """r3 §6.3: 'validated' requires that no reliable local contradiction exists; the region is excluded and the
    frame stays eligible as 'inferred'."""
    h, w = 1024, 1280
    scene = texture(h, w, seed=31, features=160)
    a = to_uint8(scene, 1.5, 1)
    b = to_uint8(scene, 1.5, 2)
    moved = to_uint8(np.clip(fourier_shift(scene, 3.0, 0.0), 0, 1), 1.5, 2)
    b[320:704, 448:832] = moved[320:704, 448:832]  # small enough that the edge still passes its anchor rule
    frames = {0: a, 1: b}
    g = validate_graph(0, frames, {0: (0.0, 0.0), 1: (0.0, 0.0)}, {0: [1], 1: [0]}, {}, {0: "ok", 1: "ok"}, ValidationParams(),
                       pair_estimate=lambda u, v: (0.0, 0.0))
    assert g.edges[(0, 1)].passed and g.paths[1] is not None, "this case must exercise the contradiction rule, not 'no path'"
    assert g.contradictions[1], "the interior contradiction must be carried to the frame"
    assert g.status[1] == "inferred"
    assert any("contradiction" in r for r in g.reasons[1])
