"""IRIS-061 shared base creation: exact trial recipes, immutable lineage and cancellation."""
import json

import numpy as np
import pytest

from iris_core import gds_inspection as gi
from iris_core import image_bases as bases
from iris_core.hashing import file_sha256
from iris_core.strong_enhancement import StrongConfig, render

from .test_gds_inspection import inspection_data  # noqa: F401


@pytest.mark.parametrize("recipe", bases.TITLES)
def test_base_matches_scan_only_trial_and_reopens(inspection_data, tmp_path, recipe):  # noqa: F811
    scan = gi.load_scan(inspection_data[1])
    before = {p: file_sha256(p) for p in scan.root.rglob("*") if p.is_file()}
    light = gi.load_image(scan, next(c for c in scan.choices if c.key == "gentle_processed"))
    result = bases.prepare(scan, recipe, tmp_path / "bases")
    np.testing.assert_array_equal(result.pixels, render(light.pixels, light.valid, StrongConfig(recipe)))
    assert result.artifact_class == "NUMERICAL_VIEW" and result.grid_id == light.grid_id
    assert result.choice.label == bases.TITLES[recipe]
    assert result.choice.metadata.is_file() and result.choice.path.is_file()
    assert bases.prepare(scan, recipe, tmp_path / "bases").sha256 == result.sha256
    assert {p: file_sha256(p) for p in before} == before
    lineage = json.loads((result.choice.path.parent / "lineage.json").read_text())
    assert lineage["gds_contribution"] == 0 and lineage["recipe"] == recipe


def test_cancel_never_publishes_and_changed_cache_fails(inspection_data, tmp_path):  # noqa: F811
    scan = gi.load_scan(inspection_data[1])
    with pytest.raises(InterruptedError):
        bases.prepare(scan, "D-strong", tmp_path / "cancelled", cancel_check=lambda: (_ for _ in ()).throw(InterruptedError()))
    assert not (tmp_path / "cancelled").exists()
    result = bases.prepare(scan, "D-strong", tmp_path / "bases")
    result.choice.path.write_bytes(result.choice.path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash"):
        bases.prepare(scan, "D-strong", tmp_path / "bases")
    with pytest.raises(ValueError, match="outside"):
        bases.prepare(scan, "D-strong", scan.root / "new-bases")


def test_stale_light_and_missing_parent_fail(inspection_data, tmp_path):  # noqa: F811
    import shutil
    from dataclasses import replace

    copy = tmp_path / "run"
    shutil.copytree(inspection_data[1], copy)
    scan = gi.load_scan(copy)
    light = next(c for c in scan.choices if c.key == "gentle_processed")
    light.path.write_bytes(light.path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash"):
        bases.prepare(scan, "D-strong", tmp_path / "bases")
    empty = replace(scan, choices=(scan.source,))
    assert not bases.virtual_choices(empty)
    with pytest.raises(ValueError, match="unavailable"):
        bases.prepare(empty, "D-strong", tmp_path / "bases")
    assert not (tmp_path / "bases").exists()


def test_saved_recipe_mismatch_is_not_silently_reused(inspection_data, tmp_path):  # noqa: F811
    scan = gi.load_scan(inspection_data[1])
    result = bases.prepare(scan, "D-strong", tmp_path / "bases")
    path = result.choice.path.parent / "lineage.json"
    rec = json.loads(path.read_text())
    rec["recipe"] = "D-very"
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="recipe/parent"):
        bases.prepare(scan, "D-strong", tmp_path / "bases")
