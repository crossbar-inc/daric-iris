"""Worker jobs, CLI and export for the processed derivative tier (r3 §14.5 [r3-D2], §16.3).

An analyze job reports the processed fusion views it built; an enhance job creates the presets, previews a processed
view into a separate folder and saves it by adoption, and refuses group averaging for the consensus. The CLI's
``process`` and processed ``enhance`` options do the same. Export re-checks view images against their records.
"""

import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from iris_core import protocol
from iris_core.export import export_zip, verify_zip
from iris_core.imageio import write_png
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, write_clip
from iris_worker.main import run_job

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


def _events(buf):
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    d = tmp_path_factory.mktemp("processing_jobs")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    out = io.StringIO()
    assert run_job(protocol.new_job("analyze", str(clip), str(d / "out"), budget="standard"), out) == protocol.EXIT_COMPLETE
    return _events(out)


@pytest.fixture
def run(analyzed, tmp_path):
    pkg = next(e for e in analyzed if e["event"] == "result")["package"]
    copy = tmp_path / "pkg"
    shutil.copytree(pkg, copy)
    return copy


def test_analyze_job_reports_the_processed_fusion_views(analyzed):
    views = [e for e in analyzed if e["event"] == "artifact" and e["role"] == "view"]
    assert [v["preset"] for v in views] == ["strong", None, None]
    assert all(v["path"].endswith(".png") and "views" in v["path"] for v in views)
    res = next(e for e in analyzed if e["event"] == "result")
    assert [v["preset"] for v in res["summary"]["processed_views"]] == ["strong", None, None]
    assert not list((Path(res["package"]) / "images").glob("*_processed.png"))
    assert res["timings"]["processed_views"] > 0 and not any(e["event"] == "warning" for e in analyzed)


def test_analyze_job_announces_the_package_before_its_processed_fusion(analyzed):
    """IRIS-039 P2.1: the verified package is announced once, before the processed fusion's progress and views; the
    result still comes last."""
    at = list(enumerate(analyzed))
    pk = [i for i, e in at if e["event"] == "artifact" and e["role"] == "run_package"]
    processed = [i for i, e in at if e["event"] == "progress" and e.get("step_key") == "processed"]
    views = [i for i, e in at if e["event"] == "artifact" and e["role"] == "view"]
    res = next(i for i, e in at if e["event"] == "result")
    assert len(pk) == 1 and processed and views
    assert pk[0] < min(processed) and max(views) < res
    assert analyzed[pk[0]]["processed_pending"] is True and analyzed[pk[0]]["path"] == analyzed[res]["package"]
    from iris_core.verification_reuse import from_publication_event

    event = analyzed[pk[0]]
    receipt = from_publication_event(event, {"kind": "analyze", "job_id": event["job_id"],
                                            "output_dir": str(Path(event["path"]).parent)})
    assert receipt is not None
    receipt.check(Path(event["path"]))


def test_enhance_job_creates_presets_previews_and_adopts(run, tmp_path):
    shutil.rmtree(run / "views")
    for named in (run / "images").glob("*_processed.*"):
        named.unlink()
    out = io.StringIO()
    assert run_job(protocol.new_job("enhance", None, str(tmp_path), run=str(run), presets=["strong"]), out) == 0
    res = next(e for e in _events(out) if e["event"] == "result")
    assert [v["preset"] for v in res["views"]] == ["strong"] and (run / res["views"][0]["output"]["path"]).is_file()
    preview = tmp_path / "preview"
    proc = {"group_mean": True, "deconvolve": {"method": "richardson_lucy", "sigma": 1.0, "iterations": 5}}
    out = io.StringIO()
    job = protocol.new_job("enhance", None, str(tmp_path), run=str(run), product="reference", processing=proc,
                           preview_dir=str(preview))
    assert run_job(job, out) == 0
    res = next(e for e in _events(out) if e["event"] == "result")
    vid = res["view"]["view_id"]
    assert res["preview"] and (preview / "views" / f"{vid}.png").is_file() and not (run / "views" / f"{vid}.png").exists()
    out = io.StringIO()
    job = protocol.new_job("enhance", None, str(tmp_path), run=str(run), product="reference",
                           adopt={"staged_root": str(preview), "view_id": vid})
    assert run_job(job, out) == 0
    assert (run / "views" / f"{vid}.json").is_file() and verify_run(run)["passed"]


def test_enhance_job_refuses_group_averaging_of_the_consensus(run, tmp_path):
    out = io.StringIO()
    job = protocol.new_job("enhance", None, str(tmp_path), run=str(run), product="consensus", processing={"group_mean": True})
    assert run_job(job, out) == protocol.EXIT_FAILED
    err = next(e for e in _events(out) if e["event"] == "error")
    assert err["code"] == "bad_parameter" and "never across groups" in err["message"]


def test_cli_process_and_processed_enhance(run):
    shutil.rmtree(run / "views")
    for named in (run / "images").glob("*_processed.*"):
        named.unlink()
    r = subprocess.run([sys.executable, "-m", "iris_cli", "process", "--run", str(run), "--preset", "gentle"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert [v["preset"] for v in out] == ["gentle"] and out[0]["label"].startswith("Processed fusion (gentle)")
    r = subprocess.run([sys.executable, "-m", "iris_cli", "enhance", "--run", str(run), "--product", "reference",
                        "--group-mean", "--deconvolve", "wiener", "--blur-sigma", "1.2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    view = json.loads(r.stdout)
    assert view["operation_order"] == ["group_mean", "deconvolve"] and (run / view["output"]["path"]).is_file()
    r = subprocess.run([sys.executable, "-m", "iris_cli", "enhance", "--run", str(run), "--product", "consensus",
                        "--group-mean"], capture_output=True, text=True)
    assert r.returncode == 2 and "never across groups" in json.loads(r.stdout)["error"]
    assert subprocess.run([sys.executable, "-m", "iris_cli", "verify", "--run", str(run)], capture_output=True).returncode == 0


def test_export_rechecks_view_images_against_their_records(run, tmp_path):
    rep = export_zip(run, tmp_path / "ok.zip")
    assert rep["passed"] and rep["members"] > rep["checked"]  # views travel outside the primary index
    write_png(run / "views/stray.png", np.zeros((4, 4), np.uint8))
    target = tmp_path / "stray.zip"
    with pytest.raises(ValueError, match="without a record"):
        export_zip(run, target, allow_unverified=True)
    assert not target.exists() and not list(tmp_path.glob("*.partial"))
    # A third-party archive with an unclaimed view must also fail when opened.
    with zipfile.ZipFile(tmp_path / "ok.zip", "a") as z:
        z.write(run / "views/stray.png", "IRIS/views/stray.png")
    rep = verify_zip(tmp_path / "ok.zip")
    assert not rep["passed"] and any("without a record" in p for p in rep["problems"])
