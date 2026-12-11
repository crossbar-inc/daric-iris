"""Pipelined reference trials (r3 §9.2; VG-6): the schedule changes when work runs, never the trials.

Direct estimates of later finalists overlap the graph validation of earlier ones, and graph pair estimates are
prefetched. Trials, gates, graph statuses and the shared edge cache must be identical for any number of heavy
(full-frame) and light (patch) threads, and a cancellation must stop the queued work.
"""

import dataclasses

import numpy as np
import pytest

from iris_core.config import resolve_config
from iris_core.orchestrator import _validation_params
from iris_core.reference import run_trials
from iris_testkit.synthetic import fourier_shift, texture, to_uint8

H, W = 384, 512


@pytest.fixture(scope="module")
def setup():
    l1, l2 = texture(H, W, seed=31, features=60), texture(H, W, seed=77, features=60)
    shifts = [(0, 0), (2, -1), (-3, 2), (1, 3), (-2, -2), (4, 1), (0, -3), (3, 2)]
    frames = {}
    for i, (dx, dy) in enumerate(shifts):
        w = (i % 4) / 3.0  # four lighting states: appearance changes along the sequence
        img = (1 - w) * l1 + w * l2
        frames[10 + i] = to_uint8(np.clip(fourier_shift(img, float(dx), float(dy)), 0, 1), 1.0, i)
    cand = sorted(frames)
    reg = resolve_config(None)["registration"]
    reg = {**reg, "validation_patch_px": 128}
    return {"frames": frames, "cand": cand, "groups": {o: (o - 10) % 4 for o in cand},
            "neighbours": {o: [p for p in sorted(cand, key=lambda p: (abs(p - o), p)) if p != o][:3] for o in cand},
            "noise": dict.fromkeys(cand), "quality": {o: 0.5 + 0.01 * (o % 7) for o in cand}, "reg": reg,
            "params": _validation_params(reg), "finalists": [12, 10, 15], "rois": {r: (0, 0, W, H) for r in (12, 10, 15)}}


def _run(s, heavy, light, cancel_check=None):
    return run_trials(s["finalists"], s["rois"], s["frames"], s["cand"], s["groups"], s["neighbours"], s["noise"], s["quality"],
                      s["reg"], s["params"], heavy=heavy, light=light, cancel_check=cancel_check)


def _norm(trials, edges):
    t = [repr({"reference": tr.reference, "score": tr.score, "components": tr.components, "gates": tr.gates,
               "estimates": {f: dataclasses.asdict(e) for f, e in tr.estimates.items()}, "status": tr.graph.status,
               "paths": tr.graph.paths, "closure": tr.graph.loop_closure, "reasons": tr.graph.reasons}) for tr in trials]
    return t, repr([(k, dataclasses.asdict(e)) for k, e in edges.items()])


def test_trials_do_not_depend_on_the_schedule(setup):
    sequential = _norm(*_run(setup, heavy=1, light=1))
    assert [t.reference for t in _run(setup, heavy=1, light=1)[0]] == setup["finalists"]
    for heavy, light in ((3, 3), (2, 4)):
        assert _norm(*_run(setup, heavy, light)) == sequential, (heavy, light)


def test_cancellation_and_errors_stop_the_pipeline(setup, monkeypatch):
    import iris_core.reference as reference

    class Stop(Exception):
        pass

    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        if calls["n"] > 12:
            raise Stop

    with pytest.raises(Stop):
        _run(setup, heavy=3, light=3, cancel_check=cancel)
    # An error while scoring the first finalist drops the queued direct estimates of the later ones (24 in all).
    computed = {"n": 0}
    real = reference.direct_estimate

    def counting(*a, **k):
        computed["n"] += 1
        return real(*a, **k)

    def boom(*a, **k):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(reference, "direct_estimate", counting)
    monkeypatch.setattr(reference, "score_trial", boom)
    with pytest.raises(RuntimeError):
        _run(setup, heavy=1, light=1)
    assert computed["n"] <= 10, computed  # the first finalist's 8, plus at most what was already running


# -- IRIS-037 P1.2: patch validation in worker processes ----------------------------------------------------------------
@pytest.fixture(scope="module")
def on_disk(setup, tmp_path_factory):
    """The frames as .npy files read back memory-mapped, as the frame store keeps them, for the worker processes."""
    d = tmp_path_factory.mktemp("frames")
    paths = {}
    for o, f in setup["frames"].items():
        paths[o] = d / f"frame_{o}.npy"
        np.save(paths[o], f, allow_pickle=False)
    return {**setup, "frames": {o: np.load(p, mmap_mode="r", allow_pickle=False) for o, p in paths.items()}, "paths": paths}


def _run_pool(s, pool, band_dir, heavy=2, cancel_check=None):
    return run_trials(s["finalists"], s["rois"], s["frames"], s["cand"], s["groups"], s["neighbours"], s["noise"],
                      s["quality"], s["reg"], s["params"], heavy=heavy, light=pool.processes, cancel_check=cancel_check,
                      edge_pool=pool, band_dir=band_dir)


def test_worker_processes_give_the_trials_and_edges_of_threads(setup, on_disk, tmp_path):
    """PT-3: the patch work of every edge in worker processes, reading memory-mapped frames and band-map files."""
    from iris_core.edge_pool import EdgePool

    threads = _norm(*_run(on_disk, heavy=2, light=2))
    assert threads == _norm(*_run(setup, heavy=2, light=2))  # memory-mapped frames: the same as in-memory frames
    pool = EdgePool(on_disk["paths"], 2)
    try:
        got = _norm(*_run_pool(on_disk, pool, tmp_path / "bands"))
    finally:
        pool.close()
    assert pool.broken is None and got == threads
    assert sorted(p.name for p in (tmp_path / "bands").iterdir()) == sorted(f"band_{o}.npy" for o in on_disk["cand"])


def test_a_failed_worker_falls_back_to_this_process_with_the_same_results(on_disk, tmp_path):
    import psutil

    from iris_core.edge_pool import EdgePool

    pool = EdgePool(on_disk["paths"], 2)
    for pid in pool.ready(timeout=120):  # the workers die before any edge: every edge is validated here instead
        psutil.Process(pid).kill()
    try:
        got = _norm(*_run_pool(on_disk, pool, tmp_path / "bands"))
    finally:
        pool.close()
    assert pool.broken and got == _norm(*_run(on_disk, heavy=2, light=2))


def test_a_cancelled_validation_leaves_no_worker_process(on_disk, tmp_path):
    import psutil

    from iris_core.edge_pool import EdgePool

    pool = EdgePool(on_disk["paths"], 2)
    pids = pool.ready(timeout=120)
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        if calls["n"] > 30:  # well inside the patch validation of the first finalist
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _run_pool(on_disk, pool, tmp_path / "bands", cancel_check=cancel)
    pool.close(cancel=True)
    alive = [p for p in pids if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE]
    assert not alive


def test_the_pool_is_used_only_for_large_frames_and_several_workers(monkeypatch):
    import iris_core.orchestrator as orch

    assert orch.edge_processes_for(3840, 2160, 8) == min(orch.EDGE_PROCESSES, __import__("os").cpu_count() or 1)
    assert orch.edge_processes_for(640, 480, 8) == 0 and orch.edge_processes_for(3840, 2160, 1) == 0
    big = orch.plan_memory(3840, 2160, 14, 8, 4 * 2**30, edge_processes=6)
    assert big.minimum == orch.plan_memory(3840, 2160, 14, 8, 4 * 2**30).minimum  # the pool never raises the minimum


def test_every_worker_starts_at_once_and_the_environment_is_left_unchanged(on_disk):
    """The workers get one BLAS thread (OpenBLAS would otherwise commit a buffer per core in each); the setting is in
    effect only while they are created, so no other process inherits it."""
    import os

    from iris_core.edge_pool import WORKER_ENV, EdgePool

    before = {k: os.environ.get(k) for k in WORKER_ENV}
    pool = EdgePool(on_disk["paths"], 2)
    try:
        assert len(set(pool.ready(timeout=120))) == 2
        assert {k: os.environ.get(k) for k in WORKER_ENV} == before
    finally:
        pool.close()



def test_shared_spectra_give_the_trials_of_separate_spectra(setup, on_disk, tmp_path):
    """IRIS-037 P1.1: the trials and edges with every frame's spectra shared, also together with the worker pool."""
    from iris_core.edge_pool import EdgePool

    reference = _norm(*_run(setup, heavy=2, light=2))
    args = (setup["finalists"], setup["rois"], setup["frames"], setup["cand"], setup["groups"], setup["neighbours"],
            setup["noise"], setup["quality"], setup["reg"], setup["params"])
    for heavy in (1, 3):
        assert _norm(*run_trials(*args, heavy=heavy, light=2, spectra_bytes=10**10)) == reference, heavy
    pool = EdgePool(on_disk["paths"], 2)
    try:
        both = run_trials(on_disk["finalists"], on_disk["rois"], on_disk["frames"], on_disk["cand"], on_disk["groups"],
                          on_disk["neighbours"], on_disk["noise"], on_disk["quality"], on_disk["reg"], on_disk["params"],
                          heavy=2, light=2, edge_pool=pool, band_dir=tmp_path / "bands", spectra_bytes=10**10)
    finally:
        pool.close()
    assert _norm(*both) == reference


def test_the_spectra_cache_never_raises_the_minimum_and_keeps_enough_estimates():
    import iris_core.orchestrator as orch

    gib = 2**30
    for frames, cap in ((14, 4 * gib), (93, 4 * gib), (14, int(2.2 * gib))):
        plain = orch.plan_memory(3840, 2160, frames, 8, cap)
        mem, _ = orch.run_memory_plan(3840, 2160, frames, 8, cap)
        assert mem.minimum == plain.minimum
        if mem.spectra_sets:
            assert mem.estimate_threads >= min(orch.MIN_ESTIMATES, plain.estimate_threads)
    big, workers = orch.run_memory_plan(3840, 2160, 14, 8, 4 * gib)  # the supplied recording's case
    assert workers == min(orch.EDGE_PROCESSES, __import__("os").cpu_count() or 1) and big.spectra_sets >= 12
    small, workers = orch.run_memory_plan(3840, 2160, 14, 8, int(2.2 * gib))  # a small cap: fewer workers, threads kept
    assert small.estimate_threads == orch.plan_memory(3840, 2160, 14, 8, int(2.2 * gib)).estimate_threads and workers < 6


# -- IRIS-037 P1.4: proxy spectra once, coarse shifts on threads --------------------------------------------------------
def _old_coarse_shift(ref_proxy, src_proxy, band=(0.01, 0.25)):
    """Oracle: coarse_shift as it was before P1.4."""
    from iris_core.analysis import dog
    from iris_core.registration import matched_band, phase_correlate

    a, b = dog(ref_proxy.image, 1.0, 4.0), dog(src_proxy.image, 1.0, 4.0)
    res, _ = phase_correlate(a, b, matched_band(band, 1.0, 4.0))
    return (res.shift[0] * ref_proxy.scale_x, res.shift[1] * ref_proxy.scale_y), res


def test_coarse_shifts_and_provisional_scores_equal_the_sequential_ones(setup):
    from iris_core.analysis import make_proxy
    from iris_core.reference import provisional_scores
    from iris_core.registration import coarse_shift

    proxies = {o: make_proxy(f, 128) for o, f in setup["frames"].items()}
    cand = setup["cand"]
    for a in cand[:3]:
        for b in cand:
            assert repr(coarse_shift(proxies[a], proxies[b])) == repr(_old_coarse_shift(proxies[a], proxies[b]))
    groups, quality = setup["groups"], setup["quality"]
    cover = {o: 0.25 * (o % 4) for o in cand}

    def old_scores(short, panel):  # the loop of provisional_scores before P1.4, with the oracle above
        gsize = {g: sum(1 for p in panel if groups[p] == g) for g in {groups[p] for p in panel}}
        out = {}
        for r in short:
            num = den = 0.0
            for p in panel:
                if p == r:
                    continue
                _, res = _old_coarse_shift(proxies[r], proxies[p])
                wgt = 1.0 / gsize[groups[p]]
                den += wgt
                if res.ambiguity_ratio < 0.7 and res.snr >= 8.0:
                    num += wgt
            out[r] = num / den if den else 0.0
        return out

    short = cand[:4]
    want = old_scores(short, cand)
    for workers in (1, 4):
        got = provisional_scores(short, cand, proxies, groups, quality, cover, workers=workers)
        assert {r: v["alignable_proxy"] for r, v in got.items()} == {r: round(v, 4) for r, v in want.items()}
