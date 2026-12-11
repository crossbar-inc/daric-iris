"""The difference report of IRIS-039 ([r3-D7]): tools/diff_packages.py says how a candidate package differs from its
baseline (reference, frames, translations, share of pixels whose source sample changed) and whether it is no worse."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "diff_packages.py"
INVALID = 65535


@pytest.fixture(scope="module")
def dp():
    spec = importlib.util.spec_from_file_location("diff_packages", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def _slot_map(h: int = 6, w: int = 8) -> np.ndarray:
    sm = np.zeros((h, w), np.uint16)
    sm[:, 3:6] = 1
    sm[:, 6:] = 2
    sm[0, 0] = INVALID
    return sm


def _package(root: Path, *, reference: int = 1, offsets=None, origin=(10, 20), slot_map=None, alignment="supported",
             validated=1.0, verification="passed", selected=(1, 2, 3), frac=(0.1, -0.1)) -> Path:
    """A package with frames of decoded ordinals ``selected`` in slots 0, 1, 2 ...; offsets by ordinal (dx, dy)."""
    pkg = root / "iris_run_20261009T000000Z_aaaaaa"
    offsets = offsets or {1: (0, 0), 2: (2, -1), 3: (-1, 1)}
    sm = _slot_map() if slot_map is None else slot_map
    frames = [{"source_slot": s, "decoded_ordinal": o, "geometry_status": "reference" if o == reference else "validated"}
              for s, o in enumerate(selected)]
    fx, fy = frac
    trs = [{"source_slot": s, "fitted_dx": offsets[o][0] + fx, "fitted_dy": offsets[o][1] + fy,
            "applied_dx": offsets[o][0], "applied_dy": offsets[o][1],
            "estimator_ensemble": {"E1_native_bandlimited_pc": [offsets[o][0] + fx, offsets[o][1] + fy],
                                   "E2_proxy2x2_pc": [offsets[o][0] + 2 * fx, offsets[o][1] + 2 * fy]}}
           for s, o in enumerate(selected)]
    _write_json(pkg / "manifest.json", {"products": [{"name": "reference", "slot_map": "maps/reference_source_slot.npy"},
                                                     {"name": "best_region", "slot_map": "maps/composite_source_slot.npy"},
                                                     {"name": "notes"}]})
    _write_json(pkg / "decisions.json", {"algorithm_id": "auto-source-fusion-v1", "reference": {"ordinal": reference},
                                         "selected_ordinals": list(selected), "roi": {"used": [origin[0], origin[1], 18, 26]},
                                         "statuses": {"job_status": "complete", "alignment_status": alignment,
                                                      "selection_status": "automatic"},
                                         "coverage": {"validated": validated, "supported": 1.0}})
    _write_json(pkg / "provenance/registration.json", {"output_geometry": {"origin_x": origin[0], "origin_y": origin[1]},
                                                       "translations": trs})
    _write_json(pkg / "provenance/frames.json", {"frames": frames})
    _write_json(pkg / "provenance/verification.json", {"status": verification})
    (pkg / "maps").mkdir(parents=True, exist_ok=True)
    ref_slot = list(selected).index(reference)
    np.save(pkg / "maps/reference_source_slot.npy", np.full(sm.shape, ref_slot, np.uint16))
    np.save(pkg / "maps/composite_source_slot.npy", sm)
    return pkg


def test_identical_packages_have_no_differences(dp, tmp_path):
    rep = dp.diff(_package(tmp_path / "a"), _package(tmp_path / "b"))
    assert rep["status"]["no_worse"]["passed"]
    assert rep["reference"]["same"] and rep["canvas_shift"] == [0, 0]
    assert rep["selected"]["added"] == [] and rep["selected"]["removed"] == []
    t = rep["translations"]
    assert t["applied_changed"] == [] and t["largest_fitted_change_px"] == 0.0 and not t["re_expressed"]
    for p in rep["products"].values():
        assert p["source_changed_share"] == 0.0 and p["other_source"] == 0 and p["no_longer_valid"] == p["newly_valid"] == 0
    assert set(rep["products"]) == {"reference", "best_region"}


def test_a_changed_offset_changes_exactly_that_frames_pixels(dp, tmp_path):
    base = _package(tmp_path / "a")
    cand = _package(tmp_path / "b", offsets={1: (0, 0), 2: (2, -1), 3: (0, 1)})  # frame 3: dx -1 -> 0
    rep = dp.diff(base, cand)
    assert rep["translations"]["applied_changed"] == [{"ordinal": 3, "baseline": [-1, 1], "candidate": [0, 1]}]
    assert rep["translations"]["largest_fitted_change_px"] == pytest.approx(1.0)
    p = rep["products"]["best_region"]
    n_frame3 = int((_slot_map() == 2).sum())
    assert p["other_source"] == n_frame3 and p["baseline_valid_pixels"] == 47
    assert p["source_changed_share"] == pytest.approx(round(n_frame3 / 47, 6))
    assert rep["products"]["reference"]["source_changed_share"] == 0.0
    assert rep["status"]["no_worse"]["passed"]  # a different but verified decision is allowed ([r3-D7])


def test_a_new_reference_is_compared_in_the_reference_raster(dp, tmp_path):
    """Frame 2 becomes the reference and the region loses one column: the same samples, re-expressed, are unchanged."""
    base = _package(tmp_path / "a", frac=(0.0, 0.0))  # whole-pixel fits, so re-expression is exact
    # Baseline reference coordinate q is q + (2, -1) in frame 2's raster; the candidate's origin moves by that, plus
    # one column of the region dropped on the left.
    cand = _package(tmp_path / "b", reference=2, offsets={1: (-2, 1), 2: (0, 0), 3: (-3, 2)}, origin=(13, 19),
                    slot_map=_slot_map()[:, 1:], frac=(0.0, 0.0))
    rep = dp.diff(base, cand)
    assert not rep["reference"]["same"]
    assert rep["canvas_shift"] == [-1, 0]
    t = rep["translations"]
    assert t["re_expressed"] and t["applied_changed"] == [] and t["largest_fitted_change_px"] == pytest.approx(0.0)
    assert t["largest_estimator_change_px"] == {"E1_native_bandlimited_pc": 0.0, "E2_proxy2x2_pc": 0.0}
    p = rep["products"]["best_region"]
    assert p["other_source"] == 0 and p["newly_valid"] == 0
    assert p["no_longer_valid"] == 5  # baseline column 0 is outside the candidate's canvas (its row 0 was invalid)
    assert p["source_changed_share"] == pytest.approx(round(5 / 47, 6))


def test_a_reference_the_baseline_did_not_select_is_not_compared_pixel_by_pixel(dp, tmp_path):
    base = _package(tmp_path / "a")
    cand = _package(tmp_path / "b", reference=4, selected=(1, 2, 4), offsets={1: (0, 0), 2: (2, -1), 4: (0, 0)})
    rep = dp.diff(base, cand)
    assert rep["canvas_shift"] is None and rep["products"] == {} and rep["translations"] is None
    assert rep["selected"]["added"] == [4] and rep["selected"]["removed"] == [3]
    text = "\n".join(dp.plain_words("x", rep))
    assert "not compared pixel by pixel" in text and "added [4]" in text and "removed [3]" in text


@pytest.mark.parametrize("change, failed", [({"alignment": "partially_validated"}, "alignment_status"),
                                            ({"validated": 0.95}, "validated_coverage"),
                                            ({"verification": "failed"}, "candidate_verified")])
def test_a_worse_candidate_is_reported_and_fails_the_exit_code(dp, tmp_path, monkeypatch, change, failed):
    _package(tmp_path / "a")
    _package(tmp_path / "b", **change)
    rep = dp.diff(next((tmp_path / "a").iterdir()), next((tmp_path / "b").iterdir()))
    assert not rep["status"]["no_worse"]["passed"] and not rep["status"]["no_worse"][failed]
    out, text = tmp_path / "r.json", tmp_path / "r.md"
    monkeypatch.setattr("sys.argv", ["diff_packages", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out),
                                     "--text", str(text)])
    assert dp.main() == 1
    assert json.loads(out.read_text(encoding="utf-8"))["no_worse"] is False
    assert "WORSE" in text.read_text(encoding="utf-8")


def test_a_better_candidate_is_no_worse(dp, tmp_path):
    rep = dp.diff(_package(tmp_path / "a", alignment="partially_validated", validated=0.8),
                  _package(tmp_path / "b", validated=0.9))
    assert rep["status"]["no_worse"]["passed"]
