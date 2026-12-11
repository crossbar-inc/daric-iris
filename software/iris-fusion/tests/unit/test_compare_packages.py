"""The byte-identity gate of the performance work (IRIS-037, plan P0.2): tools/compare_packages.py reports every real
difference between two packages and ignores only the fields that are volatile by nature."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from iris_core.imageio import encode_png

TOOL = Path(__file__).resolve().parents[2] / "tools" / "compare_packages.py"


@pytest.fixture(scope="module")
def cp():
    spec = importlib.util.spec_from_file_location("compare_packages", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def _package(root: Path, name: str = "iris_run_20261007T000000Z_aaaaaa") -> Path:
    pkg = root / name
    img = (np.arange(64, dtype=np.uint8).reshape(8, 8) * 3).astype(np.uint8)
    _write_json(pkg / "manifest.json", {"schema": "iris.run.v1", "run_id": name, "created_utc": "2026-10-07T00:00:00+00:00",
                                        "app_build": {"git_commit": "a" * 40}, "runtime": {"opencv_threads": 8},
                                        "products": [{"name": "reference"}], "file_hash_index_sha256": "0" * 64})
    _write_json(pkg / "decisions.json", {"reference": {"ordinal": 3}, "resources": {"estimate_threads": 8},
                                         "timings_s": {"total": 10.0}, "selected_ordinals": [1, 2, 3]})
    _write_json(pkg / "provenance/verification.json", {"status": "passed", "elapsed_s": 1.0, "checks": [{"check": "a"}]})
    _write_json(pkg / "provenance/file_hashes.json", {"files": []})
    _write_json(pkg / "views/v1.json", {"view_id": "v1", "elapsed_s": 2.0, "timing_s": {"layers": 1.0}, "statistics": {}})
    (pkg / "images").mkdir(parents=True, exist_ok=True)
    (pkg / "images/reference_source.png").write_bytes(encode_png(img))
    (pkg / "maps").mkdir(parents=True, exist_ok=True)
    np.save(pkg / "maps/reference_source_slot.npy", np.zeros((8, 8), np.uint16))
    (pkg / "logs").mkdir()
    (pkg / "logs/operator_review.json").write_text("{}", encoding="utf-8")
    return pkg


def test_identical_packages_pass_and_volatile_fields_are_ignored(cp, tmp_path):
    _package(tmp_path / "a")
    b = _package(tmp_path / "b", "iris_run_20261008T111111Z_bbbbbb")
    for rel, key, value in (("manifest.json", "created_utc", "2026-10-08T11:11:11+00:00"),
                            ("manifest.json", "app_build", {"git_commit": "b" * 40}),
                            ("decisions.json", "timings_s", {"total": 4.0}),
                            ("decisions.json", "resources", {"estimate_threads": 4}),
                            ("provenance/verification.json", "elapsed_s", 0.2),
                            ("views/v1.json", "elapsed_s", 0.5)):
        obj = json.loads((b / rel).read_text(encoding="utf-8"))
        obj[key] = value
        _write_json(b / rel, obj)
    _write_json(b / "provenance/file_hashes.json", {"files": [{"path": "x"}]})  # derived: not compared
    (b / "logs/operator_review.json").write_text('{"x": 1}', encoding="utf-8")  # operator activity: not compared
    rep = cp.compare(tmp_path / "a", tmp_path / "b")
    assert rep["identical"], rep


def test_a_changed_pixel_a_reordered_record_and_a_missing_file_are_reported(cp, tmp_path):
    _package(tmp_path / "a")
    b = _package(tmp_path / "b")
    img = (np.arange(64, dtype=np.uint8).reshape(8, 8) * 3).astype(np.uint8)
    img[2, 5] += 1
    (b / "images/reference_source.png").write_bytes(encode_png(img))
    dec = json.loads((b / "decisions.json").read_text(encoding="utf-8"))
    _write_json(b / "decisions.json", {"selected_ordinals": dec.pop("selected_ordinals"), **dec})  # same values, new order
    (b / "maps/reference_source_slot.npy").unlink()
    rep = cp.compare(tmp_path / "a", tmp_path / "b")
    diffs = {d["path"]: d for d in rep["packages"]["."]["differences"]}
    assert not rep["identical"]
    assert diffs["images/reference_source.png"]["values"] == "differ"
    assert diffs["images/reference_source.png"]["differing_values"] == 1
    assert diffs["decisions.json"]["kind"] == "json differs"
    assert diffs["maps/reference_source_slot.npy"]["kind"] == "missing in candidate"


def test_a_recompressed_png_is_reported_with_equal_pixels(cp, tmp_path):
    a = _package(tmp_path / "a")
    b = _package(tmp_path / "b")
    img = (np.random.default_rng(1).integers(0, 255, (64, 64))).astype(np.uint8)
    (a / "images/reference_source.png").write_bytes(encode_png(img, 6))
    (b / "images/reference_source.png").write_bytes(encode_png(img, 0))
    d = cp.compare(tmp_path / "a", tmp_path / "b")["packages"]["."]["differences"]
    assert d == [{"path": "images/reference_source.png", "kind": "bytes differ", "values": "equal", "differing_values": 0}]


def test_folders_of_packages_are_paired_by_location(cp, tmp_path):
    for side in ("a", "b"):
        for name in ("runs/original", "runs/c_blanks_reversed"):
            _package(tmp_path / side / name, f"iris_run_{side}_{name[-3:]}")
    shutil.rmtree(next((tmp_path / "b" / "runs/original").iterdir()))
    rep = cp.compare(tmp_path / "a", tmp_path / "b")
    assert rep["packages"]["runs/c_blanks_reversed"]["identical"]
    assert rep["unpaired"]["baseline_only"] == ["runs/original"] and not rep["identical"]
    with pytest.raises(ValueError):
        cp.compare(tmp_path / "a", tmp_path / "empty")


def test_nested_parent_processing_timing_only_is_ignored(cp, tmp_path):
    a, b = _package(tmp_path / "a"), _package(tmp_path / "b")
    for pkg, seconds in ((a, 10), (b, 2)):
        _write_json(pkg / "views/base.json", {"processing_metadata": {"parent_processing": {
            "timing_s": {"layers": seconds}, "statistics": {"changed": 12}}}})
    assert cp.compare(a, b)["identical"]
    _write_json(b / "views/base.json", {"processing_metadata": {"parent_processing": {
        "timing_s": {"layers": 2}, "statistics": {"changed": 13}}}})
    assert not cp.compare(a, b)["identical"]
