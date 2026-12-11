"""A frozen app must carry the exact logo and component glyphs."""

import runpy
import shutil
from pathlib import Path


def test_bundle_check_rejects_missing_and_stale_gui_assets(tmp_path):
    root = Path(__file__).resolve().parents[2]
    check = runpy.run_path(str(root / "packaging/release_checks.py"))["check_bundle"]
    assets = root / "src/iris_gui/assets"
    destination = tmp_path / "_internal/iris_gui/assets"
    destination.mkdir(parents=True)

    def problems():
        report = check(tmp_path)
        return [problem for problem in report["problems"] if problem.startswith("GUI asset")]

    assert len(problems()) == len(list(assets.glob("*.png")))
    for source in assets.glob("*.png"):
        shutil.copyfile(source, destination / source.name)
    assert not problems()
    (destination / "crossbar.png").write_bytes(b"outdated")
    assert problems() == ["GUI asset missing or stale: crossbar.png"]
