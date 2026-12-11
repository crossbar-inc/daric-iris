"""The exported viewer's script parses (a syntax error stops the whole page; found while adding the processed views)."""

import re
import subprocess
from importlib import resources
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright")


def test_viewer_script_parses(tmp_path):
    node = Path(playwright.__file__).parent / "driver" / "node.exe"
    if not node.is_file():
        pytest.skip("Playwright's bundled node is not available")
    html = resources.files("iris_core").joinpath("assets/viewer.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    js = tmp_path / "viewer.js"
    js.write_text(scripts[0], encoding="utf-8")
    r = subprocess.run([str(node), "--check", str(js)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    ids = re.findall(r'id="([^"]+)"', html)
    assert len(ids) == len(set(ids)), "element ids must be unique"
