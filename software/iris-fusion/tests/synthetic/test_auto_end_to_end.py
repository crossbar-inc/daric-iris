"""End-to-end Auto on synthetic chip recordings with ground truth (r3 §6, §19; T03, T10, T22, T32, T37, T38, T40).

Each clip is encoded to H.264, analysed by ``run_auto`` with no frame, crop or reference hints, published and
independently verified. Content identity is tracked through the generator, never through ordinals.
"""

import hashlib
import json
import shutil

import numpy as np
import pytest

from iris_core.orchestrator import run_auto
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, chip_scene, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2.5, 3), (-1, -4), (5, 2), (-3, -3), (1, 5)]
GAINS = [1.0, 0.9, 1.1, 0.95, 1.05, 0.85, 1.15, 1.0]
GRADS = [(0, 0), (0.6, 0), (-0.6, 0), (0, 0.5), (0, -0.5), (0.4, 0.4), (-0.4, -0.4), (0, 0)]


@pytest.fixture(scope="module")
def lit():
    return chip_frames(SHIFTS, gains=GAINS, gradients=GRADS)


@pytest.fixture(scope="module")
def base(tmp_path_factory, lit):
    """Blank, eight lit chip frames (content ids 0..7), blank."""
    d = tmp_path_factory.mktemp("auto_base")
    clip = write_clip(d / "chip.mp4", [black()] + lit + [black()])
    res = run_auto(clip, d / "runs")
    return clip, res, {o: o - 1 for o in range(1, 9)}  # ordinal -> content id


def _load(res):
    root = res.path
    reg = json.loads((root / "provenance/registration.json").read_text(encoding="utf-8"))
    frame_list = json.loads((root / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]
    frames = {f["source_slot"]: f["decoded_ordinal"] for f in frame_list}
    applied = {frames[t["source_slot"]]: (t["applied_dx"], t["applied_dy"]) for t in reg["translations"]}
    status = {frames[t["source_slot"]]: t["status"] for t in reg["translations"]}
    return frames[reg["reference_slot"]], applied, status


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_auto_completes_supported_and_verified(base):
    _, res, content = base
    assert res.status["job_status"] == "complete"
    assert res.status["source_verification"] == "passed"
    assert res.status["alignment_status"] == "supported"
    assert res.status["selection_status"] == "automatic"
    assert res.summary["selected_ordinals"] == list(range(1, 9))
    assert res.summary["excluded"] == [0, 9]  # T03: blank first and last frames never enter the fusion
    # T09: similar exposures with independent noise are not discarded as duplicates; all eight vote in the consensus
    count = np.load(res.path / "maps/consensus_sample_count.npy", allow_pickle=False)
    assert int(np.median(count)) == 8


def test_translations_match_ground_truth(base):
    _, res, content = base
    ref, applied, status = _load(res)
    tr = SHIFTS[content[ref]]
    for o, (dx, dy) in applied.items():
        t = SHIFTS[content[o]]
        exp = (t[0] - tr[0], t[1] - tr[1])  # reference -> source mapping offset
        for got, e in zip((dx, dy), exp, strict=True):
            if float(e).is_integer():
                assert got == e, (o, got, e)
            else:  # half-pixel truth: either neighbour is an honest integer choice; the record says it is ambiguous
                assert abs(got - e) <= 0.5 and got in (int(np.floor(e)), int(np.ceil(e)))
        assert applied[ref] == (0, 0)
    assert {s for o, s in status.items() if o != ref} == {"validated"}


def test_package_has_viewer_and_verifies_against_original(base):
    _, res, _ = base
    index = json.loads((res.path / "provenance/file_hashes.json").read_text(encoding="utf-8"))
    assert "viewer/viewer.html" in {e["path"] for e in index["files"]}
    rep = verify_run(res.path, "original")
    assert rep["passed"], [c for c in rep["checks"] if not c["passed"]][:3]


def test_t38_reference_and_selection_follow_content_not_ordinals(tmp_path, base, lit):
    """Leading blanks added and frame order reversed: the same content is chosen and the same geometry results."""
    _, res_a, content_a = base
    ref_a, applied_a, _ = _load(res_a)
    order = list(range(7, -1, -1))  # content ids in reversed order
    frames = [black(), black(), black()] + [lit[c] for c in order] + [black()]
    res_b = run_auto(write_clip(tmp_path / "reordered.mp4", frames), tmp_path / "runs")
    assert res_b.status["job_status"] == "complete"
    content_b = {3 + i: c for i, c in enumerate(order)}
    ref_b, applied_b, _ = _load(res_b)
    assert content_b[ref_b] == content_a[ref_a]
    assert sorted(content_b[o] for o in res_b.summary["selected_ordinals"]) == list(range(8))
    by_content_a = {content_a[o]: v for o, v in applied_a.items()}
    by_content_b = {content_b[o]: v for o, v in applied_b.items()}
    assert by_content_a.keys() == by_content_b.keys()
    tr = SHIFTS[content_a[ref_a]]
    for c, va in by_content_a.items():
        exp = (SHIFTS[c][0] - tr[0], SHIFTS[c][1] - tr[1])
        for a, b, e in zip(va, by_content_b[c], exp, strict=True):
            if float(e).is_integer():
                assert a == b == e, (c, va, by_content_b[c])
            else:  # exact half-pixel truth: each encode may honestly round to either neighbour
                assert {a, b} <= {int(np.floor(e)), int(np.ceil(e))}


def test_t37_renamed_input_gives_identical_decisions_and_pixels(tmp_path, base):
    """Same bytes under a different name/folder (spaces and non-ASCII, T32): identical decisions and primary samples.

    This is also the determinism check: the second run must reproduce every primary product byte for byte."""
    clip, res_a, _ = base
    other = tmp_path / "Ordner mit Leerzeichen ü" / "다른 이름 copy.mp4"
    other.parent.mkdir()
    shutil.copyfile(clip, other)
    res_b = run_auto(other, tmp_path / "Ausgabe ä")
    assert res_b.status == res_a.status
    for key in ("reference_ordinal", "selected_ordinals", "geometry", "validated", "inferred", "excluded"):
        assert res_b.summary[key] == res_a.summary[key], key
    assert _load(res_b) == _load(res_a)
    for rel in ("images/reference_source.png", "images/consensus_source.png", "images/best_region_source.png",
                "maps/consensus_source_slot.npy", "maps/composite_source_slot.npy"):
        assert _sha(res_b.path / rel) == _sha(res_a.path / rel), rel
    man = json.loads((res_b.path / "manifest.json").read_text(encoding="utf-8"))
    assert man["input"]["filename"] == other.name
    assert str(tmp_path) not in (res_b.path / "manifest.json").read_text(encoding="utf-8")  # no local path leakage


def test_t40_two_observations_is_an_honest_insufficient_outcome(tmp_path, lit):
    res = run_auto(write_clip(tmp_path / "two.mp4", [black(), lit[0], lit[3], black()]), tmp_path / "runs")
    assert res.status["job_status"] == "needs_review"
    if res.path is not None:  # source views and diagnostics, labelled; never a normal-looking completed fusion
        assert res.status["alignment_status"] == "insufficient"
        assert res.status["selection_status"] == "insufficient_candidates"
        assert verify_run(res.path, "canonical")["passed"]


def test_t22_flat_recording_reports_insufficient_observations(tmp_path):
    frames = [np.full((720, 1280), v, np.uint8) for v in (90, 90, 91, 90, 92, 90)]
    res = run_auto(write_clip(tmp_path / "flat.mp4", frames), tmp_path / "runs")
    assert res.path is None
    assert res.status["job_status"] == "needs_review"
    assert res.status["review_request"]["kind"] == "insufficient_observations"
    assert not any(p.name.startswith(".iris-scratch") for p in (tmp_path / "runs").iterdir())  # scratch removed


def test_t10_two_chips_request_a_scene_choice(tmp_path, lit):
    other = chip_frames(SHIFTS[:4], scene=chip_scene(seed=99, margin=(300, 120)))
    res = run_auto(write_clip(tmp_path / "two_scenes.mp4", lit[:4] + other), tmp_path / "runs")
    assert res.path is None
    assert res.status["review_request"]["kind"] == "scene_choice"


def test_t40_single_observation_does_not_crash_and_needs_review(tmp_path, lit):
    res = run_auto(write_clip(tmp_path / "one.mp4", [black(), lit[2], black()]), tmp_path / "runs")
    assert res.status["job_status"] == "needs_review"
    if res.path is not None:
        assert res.status["alignment_status"] == "insufficient"
        assert verify_run(res.path, "canonical")["passed"]


def test_worker_processes_give_the_same_package_and_print_nothing(tmp_path, base, monkeypatch, capfd):
    """IRIS-037 P1.2: with the patch validation in worker processes (forced here: frames this small use threads), the
    decisions and every primary sample are those of the thread run, and nothing is written to standard output (the
    worker's event channel to the GUI)."""
    import iris_core.orchestrator as orch

    clip, res_a, _ = base
    monkeypatch.setattr(orch, "EDGE_POOL_MIN_PIXELS", 0)
    monkeypatch.setattr(orch, "EDGE_PROCESSES", 2)  # retain coverage of the optional process implementation
    capfd.readouterr()
    res_b = run_auto(clip, tmp_path / "runs")
    assert capfd.readouterr().out == ""
    dec_a, dec_b = (json.loads((r.path / "decisions.json").read_text(encoding="utf-8")) for r in (res_a, res_b))
    assert dec_a["resources"]["edge_validation"] == "threads"
    assert dec_b["resources"]["edge_validation"].startswith("worker processes")
    for d in (dec_a, dec_b):
        d.pop("timings_s")
        d.pop("resources")
    assert dec_b == dec_a and _load(res_b) == _load(res_a)
    for rel in ("images/reference_source.png", "images/consensus_source.png", "images/best_region_source.png",
                "maps/consensus_source_slot.npy", "maps/composite_source_slot.npy", "provenance/registration.json"):
        assert _sha(res_b.path / rel) == _sha(res_a.path / rel), rel
