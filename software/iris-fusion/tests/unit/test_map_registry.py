"""Map registry and package-map schema validation (r3 §13.2.1; IRIS-017)."""

import shutil

import numpy as np
import pytest

from iris_core.imageio import read_png, write_png
from iris_core.map_registry import REGISTRY, validate_maps

from .test_package_verify import _build


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("reg"), seed=4)
    assert report["passed"]
    return path


def _geom(pkg):
    m = read_png(pkg / "maps/composite_valid.png")
    return m.shape


def _failed(checks, needle):
    return [c for c in checks if not c["passed"] and needle in c["check"]]


def test_published_package_maps_all_pass(package):
    h, w = _geom(package)
    checks = validate_maps(package, h, w, 5)
    assert checks and all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]
    assert any("sentinel 65535" in c["check"] for c in checks)


def test_every_map_written_by_the_pipeline_is_registered():
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src" / "iris_core"
    written = set()
    for py in ("products.py", "orchestrator.py"):
        written |= set(re.findall(r'"(maps/[a-z_]+\.(?:npy|png))"', (src / py).read_text(encoding="utf-8")))
    assert written and written <= set(REGISTRY), written - set(REGISTRY)


@pytest.mark.parametrize("corruption", ["big_endian", "fortran", "wrong_dtype", "wrong_shape", "slot_out_of_range",
                                        "mask_value", "unregistered", "sentinel_mismatch", "count_order", "spread_nan_rule"])
def test_corruptions_are_detected(package, tmp_path, corruption):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    h, w = _geom(pkg)
    slot = np.load(pkg / "maps/composite_source_slot.npy")
    if corruption == "big_endian":
        np.save(pkg / "maps/composite_source_slot.npy", slot.astype(">u2"))
        needle = "composite_source_slot"
    elif corruption == "fortran":
        np.save(pkg / "maps/composite_source_slot.npy", np.asfortranarray(slot))
        needle = "composite_source_slot"
    elif corruption == "wrong_dtype":
        np.save(pkg / "maps/consensus_sample_count.npy", np.load(pkg / "maps/consensus_sample_count.npy").astype(np.int32))
        needle = "consensus_sample_count"
    elif corruption == "wrong_shape":
        np.save(pkg / "maps/composite_source_slot.npy", slot[:-1])
        needle = "composite_source_slot"
    elif corruption == "slot_out_of_range":
        bad = slot.copy()
        bad[5, 10] = 7  # only slots 0..4 exist
        np.save(pkg / "maps/composite_source_slot.npy", bad)
        needle = "composite_source_slot"
    elif corruption == "mask_value":
        m = read_png(pkg / "maps/consensus_valid.png")
        m[0, 0] = 7
        write_png(pkg / "maps/consensus_valid.png", m)
        needle = "consensus_valid"
    elif corruption == "unregistered":
        np.save(pkg / "maps/extra_scores.npy", np.zeros((h, w), np.float32))
        needle = "extra_scores"
    elif corruption == "sentinel_mismatch":
        m = read_png(pkg / "maps/composite_valid.png")
        y, x = np.argwhere(m == 255)[0]
        m[y, x] = 0  # mask says invalid where the slot map names a source
        write_png(pkg / "maps/composite_valid.png", m)
        needle = "sentinel 65535"
    elif corruption == "count_order":
        vc = np.load(pkg / "maps/consensus_validated_count.npy")
        sc = np.load(pkg / "maps/consensus_sample_count.npy")
        vc[0, 0] = min(255, int(sc[0, 0]) + 1)
        np.save(pkg / "maps/consensus_validated_count.npy", vc)
        needle = "consensus_validated_count.npy <="
    else:
        sp = np.load(pkg / "maps/appearance_spread.npy")
        sc = np.load(pkg / "maps/consensus_sample_count.npy")
        ys, xs = np.nonzero(sc >= 3)
        sp[ys[0], xs[0]] = np.nan  # NaN although three observations exist
        np.save(pkg / "maps/appearance_spread.npy", sp)
        needle = "appearance_spread"
    assert _failed(validate_maps(pkg, h, w, 5), needle), corruption
