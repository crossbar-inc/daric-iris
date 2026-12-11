"""Worker jobs and CLI entry points for viewing aids and export (r3 §14, §16.3; IRIS-022, IRIS-017)."""

import io
import json
import shutil
import subprocess
import sys

import pytest

from iris_core import protocol
from iris_core.hashing import file_sha256
from iris_worker.main import run_job

from .test_package_verify import _build


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("jobs"), seed=8)
    assert report["passed"]
    return path


def _events(buf):
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_enhance_job_writes_a_labelled_view_and_keeps_parents(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    parent = file_sha256(pkg / "images/consensus_source.png")
    job = protocol.new_job("enhance", None, str(tmp_path), run=str(pkg), product="consensus",
                           unsharp={"amount": 0.5, "sigma": 1.0, "threshold": 2 / 255})
    out = io.StringIO()
    assert run_job(job, out) == protocol.EXIT_COMPLETE
    ev = _events(out)
    art = next(e for e in ev if e["event"] == "artifact")
    assert art["role"] == "view" and art["path"].endswith(".png")
    res = next(e for e in ev if e["event"] == "result")
    assert res["view"]["class"] == "NUMERICAL_VIEW" and res["view"]["parent"]["sha256"] == parent
    assert file_sha256(pkg / "images/consensus_source.png") == parent


def test_enhance_job_rejects_out_of_range_parameters(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    job = protocol.new_job("enhance", None, str(tmp_path), run=str(pkg), product="best_region",
                           unsharp={"amount": 3.0, "sigma": 1.0, "threshold": 0.0})
    out = io.StringIO()
    assert run_job(job, out) == protocol.EXIT_FAILED
    assert any(e["event"] == "error" and e.get("code") == "bad_parameter" for e in _events(out))
    assert not (pkg / "views").exists()


def test_export_job_writes_and_rechecks_the_zip(package, tmp_path):
    z = tmp_path / "exported.zip"
    job = protocol.new_job("export", None, str(tmp_path), run=str(package), zip=str(z))
    out = io.StringIO()
    assert run_job(job, out) == protocol.EXIT_COMPLETE
    res = next(e for e in _events(out) if e["event"] == "result")
    assert res["export"]["passed"] and z.is_file()


def test_cli_enhance_and_verify_round_trip(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    r = subprocess.run([sys.executable, "-m", "iris_cli", "enhance", "--run", str(pkg), "--product", "reference",
                        "--gamma", "1.5", "--amount", "0.6"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    view = json.loads(r.stdout)
    assert view["class"] == "NUMERICAL_VIEW" and (pkg / view["output"]["path"]).is_file()
    v = subprocess.run([sys.executable, "-m", "iris_cli", "verify", "--run", str(pkg)], capture_output=True, text=True)
    assert v.returncode == 0, v.stdout  # views are outside the primary index and their lineage checks pass


def test_analyze_of_a_missing_input_is_explained_not_an_internal_error(tmp_path):
    """Found by the feature-acceptance self-check (ERR-3): indexing read the file size before the decoder's existence
    check, so a missing movie surfaced as internal_error with a Python traceback."""
    job = protocol.new_job("analyze", str(tmp_path / "no_such_movie.mp4"), str(tmp_path / "out"), budget="standard")
    out = io.StringIO()
    assert run_job(job, out) == protocol.EXIT_FAILED
    ev = _events(out)
    err = next(e for e in ev if e["event"] == "error")
    assert err["code"] == "not_found" and "does not exist" in err["message"] and "traceback" not in err
    assert next(e for e in ev if e["event"] == "result")["reason"] == "not_found"
    assert not any((tmp_path / "out").glob("*/manifest.json"))
