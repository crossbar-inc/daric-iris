"""Observed order-statistic consensus (r3 §11; T19, T20, T40, T42; I06)."""

import numpy as np
import pytest

from iris_core.consensus import ConsensusEligibility, compute_consensus, count_boundaries
from iris_core.models import INVALID_SLOT, OutputGeometry


class ArrayFrames:
    def __init__(self, arrays):
        self.arrays = arrays

    def frame(self, slot):
        return self.arrays[slot]


def brute_force(frames, g, elig):
    """Independent per-pixel reference implementation of r3 §11.2."""
    h, w = g.height, g.width
    img = np.zeros((h, w), np.uint8)
    smap = np.full((h, w), INVALID_SLOT, np.uint16)
    cnt = np.zeros((h, w), np.uint16)
    for y in range(h):
        for x in range(w):
            obs = []
            for s in elig.slots:
                dx, dy = elig.offsets[s]
                sx, sy = g.origin_x + x + dx, g.origin_y + y + dy
                f = frames.frame(s)
                if not (0 <= sx < f.shape[1] and 0 <= sy < f.shape[0]):
                    continue
                if any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in elig.excluded_rects.get(s, ())):
                    continue
                obs.append((int(f[sy, sx]), s))
            cnt[y, x] = len(obs)
            if len(obs) >= elig.min_observations:
                vals = sorted(v for v, _ in obs)
                v = vals[(len(vals) - 1) // 2]
                img[y, x] = v
                smap[y, x] = min(s for vv, s in obs if vv == v)
    return img, smap, cnt


def _one_pixel(values):
    frames = ArrayFrames([np.full((1, 1), v, np.uint8) for v in values])
    g = OutputGeometry(0, 0, 1, 1)
    elig = ConsensusEligibility(tuple(range(len(values))), {s: (0, 0) for s in range(len(values))})
    r = compute_consensus(frames, g, elig)
    return int(r.image[0, 0]), int(r.slot_map[0, 0]), bool(r.valid[0, 0])


@pytest.mark.parametrize("values,expected_value,expected_slot", [
    ([10, 30, 20], 20, 2),                  # odd count: true median
    ([40, 10, 30, 20], 20, 3),              # even count: LOWER observed median (never 25)
    ([5, 5, 5, 5], 5, 0),                   # all equal: earliest ordinal
    ([20, 10, 20, 20, 30], 20, 0),          # ties straddling k: earliest ordinal holding the value
    ([30, 20, 10, 20, 20], 20, 1),
    ([9, 7, 7, 8], 7, 1),                   # even with tie at the lower middle
])
def test_order_statistic_and_tie_rule(values, expected_value, expected_slot):
    v, s, ok = _one_pixel(values)
    assert ok and v == expected_value and s == expected_slot


def test_even_count_never_averages_the_middle_pair():
    v, _, _ = _one_pixel([11, 20, 30, 40])
    assert v == 20  # numpy.median would give 25.0, which is not an observed sample (r3 §11.2, [S11])
    assert np.median([11, 20, 30, 40]) == 25.0


def test_minimum_support_three_and_insufficient_data_is_invalid():
    for n in (1, 2):
        _, s, ok = _one_pixel([50] * n)
        assert not ok and s == INVALID_SLOT
    with pytest.raises(ValueError):
        ConsensusEligibility((0, 1), {0: (0, 0), 1: (0, 0)}, min_observations=2)


@pytest.mark.parametrize("seed", range(6))
def test_matches_brute_force_with_shifts_borders_and_exclusions(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 8))
    frames = ArrayFrames([rng.integers(0, 6, (22, 26), dtype=np.uint8) for _ in range(n)])  # few levels -> many ties
    offsets = {s: (int(rng.integers(-4, 5)), int(rng.integers(-4, 5))) for s in range(n)}
    excluded = {int(rng.integers(0, n)): ((2, 3, 9, 8),), int(rng.integers(0, n)): ((10, 0, 14, 22),)}
    g = OutputGeometry(2, 2, 22, 18)
    elig = ConsensusEligibility(tuple(range(n)), offsets, excluded_rects=excluded)
    r = compute_consensus(frames, g, elig, block_rows=5)
    img, smap, cnt = brute_force(frames, g, elig)
    assert np.array_equal(r.sample_count, cnt)
    assert np.array_equal(r.slot_map, smap)
    assert np.array_equal(r.image, img)
    assert np.array_equal(r.valid, smap != INVALID_SLOT)


def test_support_boundaries_mark_every_count_change():
    c = np.array([[3, 3, 4], [3, 5, 5], [3, 5, 5]], np.uint16)
    b = count_boundaries(c)
    assert b.tolist() == [[False, True, True], [True, True, True], [True, True, False]]


def test_t42_support_steps_are_mapped_for_constant_scene():
    """Constant-appearance scene with 3/4/5 observations in adjacent regions: every count change is marked."""
    base = np.full((20, 30), 100, np.uint8)
    frames = ArrayFrames([base + i for i in range(5)])  # values 100..104
    g = OutputGeometry(0, 0, 30, 20)
    excl = {3: ((0, 0, 10, 20),), 4: ((0, 0, 20, 20),)}  # x<10: 3 obs, 10<=x<20: 4 obs, x>=20: 5 obs
    r = compute_consensus(frames, g, ConsensusEligibility((0, 1, 2, 3, 4), {s: (0, 0) for s in range(5)}, excl))
    assert set(np.unique(r.sample_count[:, :10])) == {3} and set(np.unique(r.sample_count[:, 20:])) == {5}
    assert r.support_boundaries[:, 9].all() and r.support_boundaries[:, 10].all() and r.support_boundaries[:, 19].all()
    # the value steps where support changes (101 with 3 or 4 observations, 102 with 5): a processing transition
    assert int(r.image[0, 5]) == 101 and int(r.image[0, 15]) == 101 and int(r.image[0, 25]) == 102


def test_validated_group_and_spread_maps():
    rng = np.random.default_rng(9)
    frames = ArrayFrames([rng.integers(0, 256, (8, 9), dtype=np.uint8) for _ in range(5)])
    g = OutputGeometry(0, 0, 9, 8)
    elig = ConsensusEligibility((0, 1, 2, 3, 4), {s: (0, 0) for s in range(5)}, validated_slots=frozenset({0, 2}),
                                appearance_groups={0: 0, 1: 0, 2: 1, 3: 2, 4: 2})
    r = compute_consensus(frames, g, elig)
    assert (r.validated_count == 2).all() and (r.group_count == 3).all()
    stack = np.stack([frames.frame(s) for s in range(5)])
    srt = np.sort(stack, axis=0)
    assert np.array_equal(r.spread, (srt[4] - srt[0]).astype(np.float32))  # nearest rank p90/p10 of 5 samples


def test_slots_must_be_ascending_unique():
    with pytest.raises(ValueError):
        ConsensusEligibility((2, 1, 0), {0: (0, 0), 1: (0, 0), 2: (0, 0)})
