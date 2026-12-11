"""Advanced overrides as constraints on a full Auto rerun (r3 §2.2, §2.4, §15.3; X1, X2, X11).

Exclusions and the presentation-time interval apply before scene detection; the ROI can be given in a named frame's
raster; a preferred reference is analysed in detail when usable and refused with a reason when not. Every constrained
run is recorded as `user_adjusted`, with what was applied.
"""

import io
import json
import os
from contextlib import redirect_stdout

import pytest

from iris_core.orchestrator import run_auto
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2), (-3, -3), (1, 5)]
GAINS = [1.0, 0.9, 1.1, 0.95, 1.05, 0.85, 1.15, 1.0]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("constraints")
    # ordinals: 0 black, 1..8 lit, 9 black; 2 fps -> presentation times 0, 500, ..., 4500 ms
    return write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=GAINS) + [black()])


def _decisions(res):
    return json.loads((res.path / "decisions.json").read_text(encoding="utf-8"))


def _frames(res):
    return {f["ordinal"]: f for f in json.loads((res.path / "provenance/selection_report.json").read_text(encoding="utf-8"))["frames"]}


def test_time_interval_and_exclusions_apply_before_scene_detection(clip, tmp_path):
    res = run_auto(clip, tmp_path / "out", user_constraints={"time_interval_ms": [1000, 3500], "exclude": [4]})
    assert res.status["job_status"] == "complete" and res.status["selection_status"] == "user_adjusted"
    dec, fr = _decisions(res), _frames(res)
    assert set(dec["selected_ordinals"]) <= {2, 3, 5, 6, 7}  # 1000..3500 ms is ordinals 2..7, minus the excluded 4
    assert "outside the operator's time interval" in fr[1]["screening"] and "outside" in fr[8]["screening"]
    assert "excluded by the operator" in fr[4]["screening"]
    ap = dec["constraints_applied"]
    assert ap["excluded"] == [4] and set(ap["outside_time_interval"]) == {0, 1, 8, 9}
    assert verify_run(res.path, "canonical")["passed"]


def test_preferred_reference_is_used_when_usable(clip, tmp_path):
    res = run_auto(clip, tmp_path / "out", user_constraints={"reference": 6})
    dec = _decisions(res)
    assert dec["reference"]["ordinal"] == 6 and dec["constraints_applied"]["reference"] == 6
    assert res.status["selection_status"] == "user_adjusted"


@pytest.mark.parametrize("ref, phrase", [(0, "cannot be the alignment reference"), (99, "the recording has frames 0-9"),
                                         (3, "excluded by the operator")])
def test_unusable_preferred_reference_is_refused_with_a_reason(clip, tmp_path, ref, phrase):
    uc = {"reference": ref, **({"exclude": [3]} if ref == 3 else {})}
    res = run_auto(clip, tmp_path / "out", user_constraints=uc)
    assert res.path is None and res.status["job_status"] == "needs_review"
    req = res.status["review_request"]
    assert req["kind"] == "reference_unusable" and req["frame"] == ref and phrase in req["message"]


def test_preferred_reference_outside_the_candidate_budget_is_analysed(clip, tmp_path):
    small = {"analysis": {"max_detailed_candidates": 5}, "selection": {"max_selected_frames": 4}}
    first = run_auto(clip, tmp_path / "a", small)
    fr = _frames(first)
    outside = [o for o in range(1, 9) if fr[o]["usable"] and not fr[o]["candidate"]]
    assert outside, "the budget should leave a usable frame out of the detailed candidates"
    pref = outside[0]
    res = run_auto(clip, tmp_path / "b", small, user_constraints={"reference": pref})
    assert _decisions(res)["reference"]["ordinal"] == pref
    assert _frames(res)[pref]["candidate_reason"] == "operator-preferred reference"


def test_roi_in_a_named_frame_is_applied_and_recorded(clip, tmp_path):
    roi = [400, 200, 900, 520]
    res = run_auto(clip, tmp_path / "out", user_constraints={"roi": roi, "roi_frame": 5})
    dec = _decisions(res)
    assert dec["roi"]["used"] == roi and dec["constraints_applied"]["roi"] == {"rect": roi, "frame": 5, "frame_given": True}
    g = json.loads((res.path / "provenance/registration.json").read_text(encoding="utf-8"))["output_geometry"]
    assert abs(g["width"] - 500) <= 12 and abs(g["height"] - 320) <= 12  # ROI re-expressed in the reference raster
    assert verify_run(res.path, "canonical")["passed"]


def test_roi_beyond_the_frame_fails_with_an_explanation(clip, tmp_path):
    res = run_auto(clip, tmp_path / "out", user_constraints={"roi": [0, 0, 5000, 300]})
    assert res.path is None and res.status["job_status"] == "failed"
    assert res.status["failure"]["kind"] == "bad_parameter" and "beyond the 1280x720 frame" in res.status["failure"]["message"]
    res2 = run_auto(clip, tmp_path / "out2", user_constraints={"roi": [0, 0, 100, 100], "roi_frame": 42})
    assert res2.status["failure"]["kind"] == "bad_parameter" and "frame 42" in res2.status["failure"]["message"]


def test_cli_options_become_recorded_constraints_and_accept_relative_paths(clip, tmp_path):
    from iris_cli.main import main

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        (tmp_path / "in.mp4").write_bytes(clip.read_bytes())
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["analyze", "--input", "in.mp4", "--output", "runs", "--exclude", "2,3", "--exclude", "8",
                         "--reference", "5", "--time-interval", "0.5,4.0"])
    finally:
        os.chdir(cwd)
    assert code == 0, buf.getvalue()[-500:]
    run = next((tmp_path / "runs").glob("*/manifest.json")).parent
    dec = json.loads((run / "decisions.json").read_text(encoding="utf-8"))
    assert dec["user_constraints"] == {"exclude": [2, 3, 8], "reference": 5, "time_interval_ms": [500.0, 4000.0]}
    assert dec["reference"]["ordinal"] == 5 and set(dec["selected_ordinals"]).isdisjoint({2, 3, 8})


def test_cli_rejects_malformed_values():
    from iris_cli.main import main

    with pytest.raises(SystemExit):
        main(["analyze", "--input", "x.mp4", "--output", "o", "--roi", "1,2,3"])
    with pytest.raises(SystemExit):
        main(["analyze", "--input", "x.mp4", "--output", "o", "--time-interval", "a,b"])
