"""Resource and failure hardening (r3 §17; T30 low disk, T31 cancellation, T32 unwritable output, T33 oversized input).

Every failure must be explained, publish nothing that looks complete, leave no scratch behind and never touch the
original recording.
"""

import hashlib

import pytest

import iris_core.orchestrator as orch
from iris_core.decoders import UnsupportedInputError
from iris_core.orchestrator import run_auto
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("hard")
    return write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS) + [black()])


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _leftovers(out):
    if not out.exists():
        return []
    return sorted(p.name for p in out.iterdir() if (p / "manifest.json").exists() or p.name.startswith((".partial-", ".iris-scratch-")))


def test_t30_insufficient_disk_stops_before_writing(clip, tmp_path, monkeypatch):
    before = _sha(clip)

    class Tiny:
        total, used, free = 10**9, 10**9 - 10**6, 10**6

    monkeypatch.setattr(orch.shutil, "disk_usage", lambda p: Tiny)
    res = run_auto(clip, tmp_path / "out")
    assert res.path is None and res.status["job_status"] == "failed"
    assert res.status["failure"]["kind"] == "insufficient_disk" and "GB" in res.status["failure"]["message"]
    assert _leftovers(tmp_path / "out") == []
    assert _sha(clip) == before


def test_t30b_insufficient_memory_stops_with_an_explanation(clip, tmp_path, monkeypatch):
    """r3 §6.2/§17.1: below the minimum working memory the run pauses with an actionable message, never downscales."""
    before = _sha(clip)
    monkeypatch.setattr(orch.runtime, "memory_cap", lambda: 64 * 2**20)
    res = run_auto(clip, tmp_path / "out")
    assert res.path is None and res.status["job_status"] == "failed"
    assert res.status["failure"]["kind"] == "insufficient_memory" and "GiB" in res.status["failure"]["message"]
    assert _leftovers(tmp_path / "out") == []
    assert _sha(clip) == before


def test_memory_plan_bounds_concurrent_estimates():
    gib = 2**30
    four_k = (3840, 2160)
    px = four_k[0] * four_k[1]
    roomy = orch.plan_memory(*four_k, resident_frames=93, workers=8, cap=4 * gib)
    tight = orch.plan_memory(*four_k, resident_frames=192, workers=8, cap=int(2.98 * gib))
    assert 1 <= tight.estimate_threads < roomy.estimate_threads <= 8
    assert 1 <= tight.quality_threads <= roomy.quality_threads <= orch.QUALITY_WORKERS
    # each stage's model (baseline + resident frames + stage caches + concurrent operations) stays within the cap
    caches = (16 * 2 + 2 * orch.SPECTRA_BYTES_PER_PIXEL + orch.LIGHT_WORKERS * orch.LIGHT_BYTES_PER_PIXEL) * px
    for plan, frames in ((roomy, 93), (tight, 192)):
        trials = orch.ENGINE_BASELINE_BYTES + frames * px + caches + plan.estimate_threads * orch.ESTIMATE_BYTES_PER_PIXEL * px
        quality = orch.ENGINE_BASELINE_BYTES + frames * px + plan.quality_threads * orch.QUALITY_BYTES_PER_PIXEL * px
        assert trials <= plan.cap or plan.estimate_threads == 1
        assert quality <= plan.cap or plan.quality_threads == 1
    small = orch.plan_memory(640, 480, resident_frames=20, workers=8, cap=4 * gib)
    assert small.estimate_threads == 8 and small.quality_threads == orch.QUALITY_WORKERS and small.minimum < 1 * gib
    assert orch.plan_memory(*four_k, resident_frames=10, workers=8, cap=gib // 2).cap < roomy.minimum


def test_quality_threads_are_counted_on_the_output_raster():
    """IRIS-039: the quality features work on the output raster, so once the region of interest is known their threads
    are counted on it: more for a 2126 x 2157 region of a 4K frame (the supplied movie's), the start plan's number for a
    full-frame region, and always within the cap."""
    gib = 2**30
    frame_px = 3840 * 2160
    plan = orch.plan_memory(3840, 2160, resident_frames=14, workers=8, cap=4 * gib)
    assert plan.quality_threads == 5
    assert orch.quality_threads_for(plan, frame_px, 14, 2126 * 2157, 8) == orch.QUALITY_WORKERS == 8
    assert orch.quality_threads_for(plan, frame_px, 14, frame_px, 8) == plan.quality_threads
    assert orch.quality_threads_for(plan, frame_px, 14, 2126 * 2157, 3) == 3  # never more than the workers
    for cap, frames, out_px in ((4 * gib, 14, 2126 * 2157), (int(1.6 * gib), 14, frame_px), (gib, 120, frame_px)):
        tight = orch.plan_memory(3840, 2160, resident_frames=frames, workers=8, cap=cap)
        q = orch.quality_threads_for(tight, frame_px, frames, out_px, 8)
        assert q >= 1
        assert orch.ENGINE_BASELINE_BYTES + frames * frame_px + q * orch.QUALITY_BYTES_PER_PIXEL * out_px <= cap or q == 1


def test_t32_unwritable_output_is_explained(clip, tmp_path):
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x", encoding="utf-8")
    res = run_auto(clip, blocker / "out")  # a file sits where a folder would have to be created
    assert res.path is None and res.status["failure"]["kind"] == "output_not_writable"
    assert blocker.read_text(encoding="utf-8") == "x"


def test_t33_oversized_frames_are_refused(clip, tmp_path):
    with pytest.raises(UnsupportedInputError) as exc:
        run_auto(clip, tmp_path / "out", {"input_policy": {"max_frame_pixels": 10_000}})
    assert exc.value.code == "dimensions_exceed_limit"
    assert _leftovers(tmp_path / "out") == []


class Stop(Exception):
    pass


def test_t31_cancellation_at_any_stage_leaves_nothing_complete(clip, tmp_path):
    calls = {"n": 0}

    def count():
        calls["n"] += 1

    # The pipeline up to publication; the processed fusion built after publication has its own cancellation test
    # (test_processing.py::test_a_cancelled_processed_step_keeps_the_verified_package).
    pipeline_only = {"processing": {"processed_fusion_on_run": False}}
    res = run_auto(clip, tmp_path / "full", pipeline_only, cancel_check=count)
    assert res.status["job_status"] == "complete"
    assert _leftovers(tmp_path / "full") == [res.path.name]  # a completed run leaves no scratch behind
    total = calls["n"]
    assert total > 20
    before = _sha(clip)
    for frac in (0.02, 0.3, 0.6, 0.95):  # decode, registration, quality/composite, packaging
        limit = max(1, int(frac * total))
        seen = {"n": 0}

        def cancel(limit=limit, seen=seen):
            seen["n"] += 1
            if seen["n"] >= limit:
                raise Stop()

        out = tmp_path / f"cancel_{int(frac * 100)}"
        with pytest.raises(Stop):
            run_auto(clip, out, pipeline_only, cancel_check=cancel)
        orch.sweep_scratch(out)  # what the worker does once the cancellation has been handled
        assert _leftovers(out) == [], (frac, _leftovers(out))
    assert _sha(clip) == before
