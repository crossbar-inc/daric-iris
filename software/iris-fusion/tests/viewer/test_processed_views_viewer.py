"""The exported viewer shows the processed fusion as a labelled view (r3 §14.5 [r3-D2], §15.4).

From an extracted ZIP in installed Edge and Chrome: the package's processed fusion views are listed for the composite,
the displayed values are the processed image's, hold-to-compare shows the unchanged composite, and the inspector keeps
reporting the composite's unchanged samples while it says what the processed view shows
(``iris_testkit.viewer_check.check_viewer_views``).
"""

import pytest

from iris_core.export import export_zip, safe_extract
from iris_core.image_bases import records, result_title
from iris_core.orchestrator import run_auto
from iris_testkit.chipclip import black, chip_frames, write_clip

pytest.importorskip("playwright")


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("viewer_processed")
    clip = write_clip(tmp / "c.mp4", [black()] + chip_frames([(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)],
                                                             gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, tmp / "out")
    assert [result_title(r) for r in records(res.path)] == [
        "Noise & Seam Cleanup", "Contrast & Sharpen", "Contrast & Deblur"]
    assert export_zip(res.path, tmp / "p.zip")["passed"]
    return safe_extract(tmp / "p.zip", tmp / "recipient") / "IRIS"


@pytest.mark.parametrize("channel", ["msedge", "chrome"])
def test_viewer_lists_and_labels_the_processed_fusion(extracted, channel):
    from iris_testkit.viewer_check import check_viewer_views

    try:
        report = check_viewer_views(extracted, channel)
    except Exception as exc:  # noqa: BLE001 - only a missing browser is a skip; anything else fails below
        if "Executable doesn't exist" in str(exc) or "not found" in str(exc).lower():
            pytest.skip(f"{channel} is not installed: {exc}")
        raise
    assert report["passed"], (report["problems"][:10], report["page_errors"])
    assert report["views"] == ["Contrast & Deblur", "Contrast & Sharpen", "Noise & Seam Cleanup"]
    assert report["points"] == 25
