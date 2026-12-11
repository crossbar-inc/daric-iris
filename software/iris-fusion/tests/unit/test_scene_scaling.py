"""Scene/appearance analysis that scales to long recordings (r3 §6.2, §7.5; VG-6).

Exact pairwise analysis up to REPRESENTATIVES_MAX usable frames; beyond that, temporally stratified representatives
plus nearest-representative assignment. The vectorised linkage keeps the original merge rule and tie order.
"""

import numpy as np

from iris_core.ingest import FrameIndexEntry
from iris_core.scene_roi import REPRESENTATIVES_MAX, appearance_groups, nearest_representative, representatives


def _reference_linkage(ordinals, sim, threshold=0.93):
    clusters = [[o] for o in sorted(ordinals)]
    while True:
        best, pair = threshold, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                avg = round(float(np.mean([sim[(a, b)] for a in clusters[i] for b in clusters[j]])), 9)
                if avg > best or (pair is not None and avg == best and (i, j) < pair):
                    best, pair = avg, (i, j)
        if pair is None:
            break
        i, j = pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        del clusters[j]
    clusters.sort(key=lambda c: c[0])
    return {o: g for g, c in enumerate(clusters) for o in c}


def test_vectorised_linkage_equals_the_reference_rule_including_ties():
    rng = np.random.default_rng(5)
    for trial in range(120):
        n = int(rng.integers(2, 25))
        ords = sorted(rng.choice(500, n, replace=False).tolist())
        base = rng.uniform(0.85, 1.0, (n, n))
        base = (base + base.T) / 2
        if trial % 2:
            base = np.round(base, 2)  # many exact ties
        sim = {(a, b): float(base[i, j]) for i, a in enumerate(ords) for j, b in enumerate(ords) if a != b}
        assert appearance_groups(ords, sim) == _reference_linkage(ords, sim), trial


def test_representatives_are_all_frames_when_few_and_stratified_when_many():
    few = list(range(0, 300, 3))[:REPRESENTATIVES_MAX]
    assert representatives(few) == few
    many = list(range(5, 5 + 1800))
    reps = representatives(many)
    assert len(reps) == REPRESENTATIVES_MAX and reps == sorted(reps)
    assert reps[0] == many[0] and reps[-1] == many[-1]
    gaps = np.diff(reps)
    assert gaps.max() - gaps.min() <= 1  # evenly spread over the whole recording, not just its beginning


def _entry(ordinal, desc):
    z = np.zeros((8, 8), np.float32)
    return FrameIndexEntry(ordinal, ordinal * 33.3, "0" * 64, 100.0, 0.0, 0.0, 10.0, 200.0, z, desc.astype(np.float32),
                           np.zeros((4, 4), np.float32), None, 0)


def test_nearest_representative_follows_appearance_not_just_time():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((54, 96))
    b = rng.standard_normal((54, 96))
    norm = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    entries = {}
    for o in range(40):
        look = a if (o // 10) % 2 == 0 else b  # appearance alternates every 10 frames
        entries[o] = _entry(o, norm(look + 0.05 * rng.standard_normal(look.shape)))
    reps = [0, 9, 10, 19, 20, 29, 30, 39]
    others = [o for o in range(40) if o not in reps]
    near = nearest_representative(entries, others, reps)
    for o, r in near.items():
        assert (o // 10) % 2 == (r // 10) % 2, (o, r)  # joins a representative with the same appearance


def test_reservoir_cut_follows_quota_priority_not_decode_order():
    """r3 §6.2: when the quotas exceed the budget, the end of the recording must not be the part that is dropped."""
    from iris_core.scene_roi import reservoir, spread_order

    assert sorted(spread_order(37)) == list(range(37))
    rng = np.random.default_rng(2)
    entries = []
    for o in range(1200):
        e = _entry(o, np.zeros((54, 96)))
        e.structure_cells = rng.uniform(0.5, 1.0, (8, 8)).astype(np.float32)
        entries.append(e)
    groups = {o: o // 6 for o in range(1200)}  # 200 appearance groups of 6 consecutive frames
    usable = dict.fromkeys(range(1200), True)
    keep, why = reservoir(entries, usable, groups, budget=192)
    assert len(keep) == 192 and set(why) == set(keep)
    quarters = np.histogram(keep, bins=4, range=(0, 1200))[0]
    assert quarters.min() >= 0.15 * len(keep), quarters  # every quarter of the recording keeps candidates
    within, why_w = reservoir(entries[:150], usable, groups, budget=192)
    assert within == list(range(150)) and set(why_w.values()) == {"retained (within budget)"}
