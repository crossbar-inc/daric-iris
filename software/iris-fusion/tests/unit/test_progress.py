"""Whole-run progress of an Auto run (owner request 2026-10-07, IRIS-035; r3 §17.2).

RunProgress weights the eleven steps by expected cost: the fraction runs from 0 to 1 and never moves backwards, quick
steps that are skipped count as done, and the reference step moves with its finished units of work. It reports the
elapsed time but no time left (measured too unreliable on a PC with varying load).
"""

import pytest

from iris_core import progress as P


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _run(**limits):
    seen = []
    clock = Clock()
    rp = P.RunProgress(lambda stage, done, total, **f: seen.append({"stage": stage, "done": done, "total": total, **f}),
                       limits, clock=clock)
    return rp, seen, clock


def test_steps_in_order_give_a_fraction_from_zero_to_one():
    rp, seen, clock = _run()
    rp.update("read", "indexing")
    assert seen[-1]["step"] == 1 and seen[-1]["steps"] == len(P.STEPS) == 11 and seen[-1]["overall"] == 0.0
    for key, _ in P.STEPS:
        clock.t += 1.0
        rp.update(key, f"in {key}", 1, 1)
    assert seen[-1]["overall"] == 1.0 and seen[-1]["step_name"] == "Building the processed fusion"
    overall = [s["overall"] for s in seen]
    assert overall == sorted(overall)


def test_quick_steps_that_are_not_reported_count_as_done():
    rp, seen, _ = _run()
    rp.know(frames=17, mp=8.29, candidates=14)
    rp.update("read", "indexing", 17, 17)
    rp.update("cache", "caching candidate frames", 0, 14)  # screen and scene were not reported
    costs = P.step_costs(rp.facts)
    expected = sum(costs[k] for k in ("read", "screen", "scene")) / sum(costs.values())
    assert seen[-1]["step"] == 4 and seen[-1]["overall"] == pytest.approx(expected, abs=1e-4)


def test_the_fraction_never_moves_backwards_when_a_count_raises_the_cost():
    rp, seen, _ = _run()
    rp.know(frames=17, mp=8.29)
    rp.update("read", "indexing", 17, 17)
    before = seen[-1]["overall"]
    rp.know(candidates=192, finalists=5, pool=192)  # much more work ahead than first predicted
    rp.update("cache", "caching candidate frames", 0, 192)
    assert seen[-1]["overall"] >= before


def test_reference_ticks_move_the_bar_but_not_past_the_step():
    rp, seen, _ = _run()
    rp.know(frames=17, mp=8.29, candidates=14, finalists=3, pool=14)
    rp.update("reference", "evaluating reference finalists", 0, 3)
    start = seen[-1]["overall"]
    rp.expect("reference", **P.reference_units(rp.facts))
    for _ in range(3 * 14):
        rp.tick("reference", "estimate", P.reference_tick_weight("estimate"))
    rp.tick("quality", "estimate")  # a tick for another step is ignored
    mid = rp.overall()
    costs = P.step_costs(rp.facts)
    step_share = costs["reference"] / sum(costs.values())
    assert start < mid < start + 0.99 * step_share + 1e-9
    for _ in range(10_000):  # more ticks than expected: capped below the end of the step
        rp.tick("reference", "edge", 1.0)
    assert rp.overall() <= start + 0.99 * step_share + 1e-9
    rp.update("reference", "evaluating reference finalists", 3, 3)
    assert rp.overall() == pytest.approx(start + step_share, abs=1e-4)


def test_elapsed_time_is_reported_and_no_time_left():
    rp, seen, clock = _run()
    rp.update("read", "indexing", 1, 17)
    clock.t = 40.0
    rp.update("reference", "evaluating reference finalists", 1, 3)
    assert seen[0]["elapsed_s"] == 0.0 and seen[-1]["elapsed_s"] == 40.0
    assert "remaining_s" not in seen[-1]  # measured too unreliable to show (IRIS-035 evidence)


def test_a_run_without_the_processed_fusion_still_reaches_the_end():
    rp, seen, _ = _run(processed=False)
    assert P.step_costs(rp.facts)["processed"] == 0.0
    rp.update("verify", "verifying the package", 6, 6)
    assert seen[-1]["overall"] == 1.0


def test_old_callbacks_get_three_arguments_and_new_ones_the_fields():
    plain = []
    P.RunProgress(lambda stage, done=None, total=None: plain.append((stage, done, total))).update("read", "indexing", 2, 9)
    assert plain == [("indexing", 2, 9)]
    rp, seen, _ = _run()
    rp.update("read", "indexing", 2, 9)
    assert {"step", "steps", "step_key", "step_name", "overall", "elapsed_s"} <= set(seen[-1])
    with pytest.raises(AttributeError):
        rp.know(speed=3)


def test_fine_ticks_are_sent_at_most_four_times_a_second():
    rp, seen, clock = _run()
    rp.know(finalists=3, pool=14)
    rp.update("reference", "evaluating reference finalists", 0, 3)
    rp.expect("reference", **P.reference_units(rp.facts))
    n = len(seen)
    for _ in range(20):
        rp.tick("reference", "estimate")
    assert len(seen) == n  # same instant: throttled
    clock.t += P.EMIT_INTERVAL_S
    rp.tick("reference", "estimate")
    assert len(seen) == n + 1


def test_candidates_are_predicted_from_the_reservoir_rule_until_known():
    """IRIS-039 (PT-8): before the reservoir has chosen them, a recording within the budget is predicted to keep every
    frame, and a longer one the budget's sixth plus the cell and group quotas (r3 §7.5), not the whole budget."""
    def costs(frames, candidates=None):
        return P.step_costs(P.Facts(frames=frames, mp=8.3, candidates=candidates, max_candidates=192))

    assert costs(17) == costs(17, candidates=17)
    assert costs(150) == costs(150, candidates=150)
    long = 192 // 6 + int(P.C["cand_quotas"])
    assert 60 < long < 192
    assert costs(1800) == costs(1800, candidates=long)
    assert costs(1800)["reference"] < costs(1800, candidates=192)["reference"]
