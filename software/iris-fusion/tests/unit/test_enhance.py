"""Viewing derivatives (r3 §14; IRIS-022; T28, T29; I07, I12)."""

import json
import shutil

import numpy as np
import pytest

from iris_core.enhance import GENTLE, EnhanceError, ViewParams, create_view, render_view, suppression_weights
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png
from iris_core.verify import verify_run

from .test_package_verify import _build


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("enh"), seed=6)
    assert report["passed"]
    return path


def _hashes(pkg):
    idx = json.loads((pkg / "provenance/file_hashes.json").read_text(encoding="utf-8"))
    return {e["path"]: file_sha256(pkg / e["path"]) for e in idx["files"]} | {"manifest.json": file_sha256(pkg / "manifest.json")}


def test_t28_views_never_change_primary_bytes_and_record_lineage(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    before = _hashes(pkg)
    settings = [ViewParams(unsharp=GENTLE["unsharp"]), ViewParams(gamma=1.6), ViewParams(clahe={"clip_limit": 2.0, "tile_px": 64}),
                ViewParams(gamma=0.8, clahe={"clip_limit": 1.5, "tile_px": 128}, unsharp={"amount": 1.2, "sigma": 2.0, "threshold": 0.0})]
    for p in settings:  # repeated "slider" updates on every product
        for product in ("reference", "consensus", "best_region"):
            rec = create_view(pkg, product, p)
            assert rec["class"] == "NUMERICAL_VIEW" and rec["parent"]["sha256"] == before[rec["parent"]["path"]]
            assert file_sha256(pkg / rec["output"]["path"]) == rec["output"]["sha256"]
            assert rec["operation_order"] == [op for op in ("gamma", "clahe", "unsharp") if op in rec["statistics"]["operations_applied"]]
    assert _hashes(pkg) == before  # I07: byte-identical parents, maps and manifest
    rep = verify_run(pkg, "canonical")
    assert rep["passed"], [c for c in rep["checks"] if not c["passed"]][:3]
    assert any("view" in c["check"] for c in rep["checks"])  # view lineage is checked, not ignored


def test_t28_tampered_view_or_relabelled_class_fails_verification(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    rec = create_view(pkg, "consensus", ViewParams(unsharp=GENTLE["unsharp"]))
    meta = pkg / f"views/{rec['view_id']}.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    data["class"] = "SOURCE_COMPOSITE"  # I12: a derivative may never claim to be primary
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert not verify_run(pkg, "canonical")["passed"]


def test_t29_sharpening_is_suppressed_at_seams_and_invalid_pixels():
    rng = np.random.default_rng(1)
    img = rng.integers(40, 200, (64, 96)).astype(np.uint8)
    valid = np.ones_like(img, bool)
    valid[:, :6] = False
    img[~valid] = 0
    seam = np.zeros_like(valid)
    seam[:, 48] = True
    w = suppression_weights(valid, [seam], distance_px=3)
    assert w[:, 48].max() == 0 and w[:, :6].max() == 0 and w[:, 60:].min() == 1.0
    out, stats = render_view(img, valid, w, ViewParams(unsharp={"amount": 1.5, "sigma": 1.0, "threshold": 0.0}))
    assert np.array_equal(out[:, 48], img[:, 48])  # no sharpening on the seam itself
    assert np.all(out[~valid] == 0)  # invalid pixels stay 0, never measured black turned grey
    assert not np.array_equal(out[:, 60:], img[:, 60:])  # sharpening does act away from transitions
    assert {"clipped_fraction_added", "clip_warning"} <= set(stats)


def test_t29_strong_settings_warn_about_clipping():
    img = np.tile(np.where((np.arange(64) // 4) % 2 == 0, 20, 235).astype(np.uint8), (64, 1))
    valid = np.ones_like(img, bool)
    out, stats = render_view(img, valid, np.ones(img.shape, np.float32),
                             ViewParams(unsharp={"amount": 4.0, "sigma": 2.0, "threshold": 0.0}, advanced=True))
    assert stats["clip_warning"] and stats["clipped_fraction_added"] > 0.005


def test_parameter_ranges_are_enforced():
    with pytest.raises(EnhanceError):
        ViewParams(unsharp={"amount": 3.0, "sigma": 1.0, "threshold": 0.0}).validate()  # needs advanced
    ViewParams(unsharp={"amount": 3.0, "sigma": 1.0, "threshold": 0.0}, advanced=True).validate()
    with pytest.raises(EnhanceError):
        ViewParams().validate()
    with pytest.raises(EnhanceError):
        ViewParams(gamma=10.0).validate()


def test_render_view_is_deterministic():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (80, 80)).astype(np.uint8)
    valid = np.ones_like(img, bool)
    p = ViewParams(gamma=1.3, clahe={"clip_limit": 2.0, "tile_px": 32}, unsharp=GENTLE["unsharp"])
    a, _ = render_view(img, valid, np.ones(img.shape, np.float32), p)
    b, _ = render_view(img.copy(), valid.copy(), np.ones(img.shape, np.float32), p)
    assert np.array_equal(a, b)


def test_view_image_reads_back(package, tmp_path):
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    rec = create_view(pkg, "best_region", ViewParams(gamma=2.0))
    v = read_png(pkg / rec["output"]["path"])
    parent = read_png(pkg / rec["parent"]["path"])
    assert v.shape == parent.shape and v.dtype == np.uint8


def _texture(h: int = 1040, w: int = 1100) -> np.ndarray:
    """A dark, textured 8-bit image like a chip recording, as floats in [0, 1]."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w]
    img = 60 + 35 * np.sin(xx / 23.0) * np.cos(yy / 31.0) + 20 * np.sin(xx / 97.0 + yy / 71.0) + rng.normal(0, 3, (h, w))
    return (np.clip(np.round(img), 0, 255) / 255.0).astype(np.float32)


def test_every_clip_limit_and_tile_size_gives_its_own_local_contrast():
    """Owner finding R3-11 (2026-10-08): adjusting Clip limit worked a few times, then stopped. On a 16-bit histogram
    the clip limit collapsed to its minimum below 256-px tiles, and the tile grid was rounded down."""
    from iris_core.enhance import local_contrast

    x = _texture()
    u8 = lambda a: np.round(a * 255).astype(np.uint8)  # noqa: E731
    distinct = lambda imgs: all(not np.array_equal(a, b) for a, b in zip(imgs, imgs[1:], strict=False))  # noqa: E731
    for tile in (128, 256):  # the slider's steps of 0.25 over the normal range
        assert distinct([u8(local_contrast(x, 1.0 + 0.25 * i, tile)) for i in range(13)]), tile
    assert distinct([u8(local_contrast(x, 2.0, t)) for t in range(32, 513, 16)])  # the slider's steps of 16 px


def test_local_contrast_is_opencvs_8bit_clahe_on_tiles_of_exactly_tile_px():
    import cv2

    from iris_core.enhance import local_contrast

    x = _texture(1024, 1152)  # whole 128-px tiles: nothing to complete
    want = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(9, 8)).apply(np.round(x * 255).astype(np.uint8))
    assert np.array_equal(np.round(local_contrast(x, 2.5, 128) * 255).astype(np.uint8), want)
    assert local_contrast(_texture(1040, 1100), 2.5, 128).shape == (1040, 1100)  # completed to whole tiles, cropped back
    assert local_contrast(x[:100, :90], 2.0, 512).shape == (100, 90)  # smaller than one tile: the image is the tile


def test_a_view_with_local_contrast_never_takes_an_earlier_views_id(package, tmp_path):
    """Local contrast changed in R3-11: a view using it names the new version in its id, so saving it never overwrites
    or passes for a view saved before. Ids of views without local contrast, the presets included, do not change."""
    import hashlib

    from iris_core.processing import ProcessParams

    clahe = ViewParams(clahe={"clip_limit": 2.0, "tile_px": 128})
    before = json.dumps(clahe.canonical(), sort_keys=True, separators=(",", ":"))
    assert clahe.view_id("reference") != f"reference-{hashlib.sha256(before.encode()).hexdigest()[:12]}"
    assert ViewParams(unsharp=GENTLE["unsharp"]).view_id("reference") == "reference-7777d2429b65"
    assert ProcessParams.preset("gentle").view_id("best_region", "gentle") == "best_region-gentle-2705facf7137"
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    rec = create_view(pkg, "reference", clahe)
    assert rec["local_contrast"]["version"] == 2 and verify_run(pkg)["passed"]
    assert "local_contrast" not in create_view(pkg, "reference", ViewParams(gamma=1.5))
