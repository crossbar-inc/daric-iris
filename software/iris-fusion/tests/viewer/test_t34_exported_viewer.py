"""T34: the exported viewer, opened from an extracted ZIP in installed Edge and Chrome, reports canonical values (r3 §15.4)."""

from importlib import resources

import pytest

from iris_core.export import export_zip, safe_extract

from ..unit.test_package_verify import _build

pytest.importorskip("playwright")


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("t34")
    viewer = resources.files("iris_core").joinpath("assets/viewer.html").read_bytes()
    # with appearance-group views (X3): the viewer must read every product, including the supplementary ones
    path, report = _build(tmp, seed=5, extra_files={"viewer/viewer.html": viewer}, groups={0: 0, 1: 0, 2: 0, 3: 1, 4: 1})
    assert report["passed"]
    assert export_zip(path, tmp / "package.zip")["passed"]
    return safe_extract(tmp / "package.zip", tmp / "recipient") / "IRIS"


@pytest.mark.parametrize("channel", ["msedge", "chrome"])
@pytest.mark.parametrize("viewport,scheme", [((1600, 900), "light"), ((1280, 720), "dark"), ((900, 480), "dark")])
def test_t34_viewer_lookups_equal_canonical_values(extracted, channel, viewport, scheme):
    from iris_testkit.viewer_check import check_viewer

    try:
        report = check_viewer(extracted, channel, viewport=viewport, color_scheme=scheme)
    except Exception as exc:  # noqa: BLE001 - only a missing browser is a skip; anything else fails below
        if "Executable doesn't exist" in str(exc) or "not found" in str(exc).lower():
            pytest.skip(f"{channel} is not installed: {exc}")
        raise
    assert report["passed"], report["problems"]
    assert all(p["valid_points_compared"] >= 100 for p in report["products"])
    assert {p["name"] for p in report["products"]} == {"reference", "consensus", "best_region", "group_consensus_g0"}
    assert report["requests"]["non_file"] == []


@pytest.fixture(scope="module", params=[90, 270])
def rotated(request, tmp_path_factory):
    """A package whose recording asks for display rotation: the viewer turns the view; coordinates stay canonical."""
    tmp = tmp_path_factory.mktemp(f"t34rot{request.param}")
    viewer = resources.files("iris_core").joinpath("assets/viewer.html").read_bytes()
    path, report = _build(tmp, seed=6, extra_files={"viewer/viewer.html": viewer},
                          decoder_extra={"orientation_meta_deg": float(request.param)})
    assert report["passed"]
    return path, request.param


@pytest.mark.parametrize("channel", ["msedge", "chrome"])
def test_t34_viewer_with_display_rotation(rotated, channel):
    from iris_testkit.viewer_check import check_viewer

    path, rot = rotated
    try:
        report = check_viewer(path, channel, viewport=(900, 480), color_scheme="light" if rot == 90 else "dark")
    except Exception as exc:  # noqa: BLE001
        if "Executable doesn't exist" in str(exc) or "not found" in str(exc).lower():
            pytest.skip(f"{channel} is not installed: {exc}")
        raise
    assert report["passed"], report["problems"]
    assert report["display_rotation"] == rot and report["frame_comparisons"] > 0
