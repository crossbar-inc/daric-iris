"""The shipped qualification entry point exercises the real native ZIP-review widgets."""

import json
import os
import re
import tomllib
from pathlib import Path

import pytest

from iris_core.package_archive import publish_archive
from iris_gui.release_selftest import run

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_package_archive import archive_source  # noqa: F401


@pytest.mark.parametrize(("option", "runner"), [("--selftest", "run_selftest"), ("--selftest-analyze", "run_selftest_analyze")])
def test_movie_diagnostic_isolates_operator_preferences_and_cache(monkeypatch, option, runner):
    from PySide6.QtCore import QSettings

    from iris_core.package_storage import cache_root
    from iris_gui import app

    def settings():
        return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "IRIS Fusion", "IRIS Fusion")

    # The suite already redirects QSettings to a test directory.
    operator_path = settings().fileName()
    operator_cache = os.environ.get("LOCALAPPDATA")
    settings().setValue("selftest_sentinel", "operator")

    def probe(movie, output):
        assert (movie, output) == ("movie.mp4", "result")
        assert settings().fileName() != operator_path
        assert not settings().contains("selftest_sentinel")
        assert cache_root().is_relative_to(Path(settings().fileName()).parent.parent)
        settings().setValue("selftest_sentinel", "diagnostic")
        return 0

    monkeypatch.setattr(app, runner, probe)
    assert app.main([option, "movie.mp4", "result"]) == 0
    assert settings().fileName() == operator_path and settings().value("selftest_sentinel") == "operator"
    assert os.environ.get("LOCALAPPDATA") == operator_cache
    settings().remove("selftest_sentinel")


def test_distribution_version_resources_agree():
    from iris_core import __version__

    root = Path(__file__).resolve().parents[2]
    assert tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"] == __version__
    lock = tomllib.loads((root / "uv.lock").read_text())
    assert next(p["version"] for p in lock["package"] if p["name"] == "iris-fusion") == __version__
    resource = (root / "packaging/version_info.txt").read_text()
    assert re.findall(r"StringStruct\('(?:File|Product)Version', '([^']+)'\)", resource) == [__version__] * 2
    for key in ("filevers", "prodvers"):
        components = re.search(rf"{key}=\(([^)]+)\)", resource).group(1)
        assert tuple(map(int, components.split(","))) == (*map(int, __version__.split(".")), 0)
    assert f'$Version = "{__version__}"' in (root / "packaging/build_windows.ps1").read_text()
    assert f'#define AppVersion "{__version__}"' in (root / "packaging/installer.iss").read_text()


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_package_qualification(archive_source, inspection_data, tmp_path, mode):  # noqa: F811
    archive = tmp_path / f"{mode}.zip"
    publish_archive(archive_source, archive, mode)
    out = tmp_path / "qualification"
    result = run(str(archive), str(inspection_data[2]), str(out))
    report = json.loads((out / "package-selftest.json").read_text())
    assert result == 0, report
    assert report["passed"] and report["mode"] == mode
