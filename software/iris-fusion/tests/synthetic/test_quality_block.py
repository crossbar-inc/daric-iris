"""Block-grid energy is not structure (r3 §7.4 'Compression frame type'; T46)."""

import cv2
import numpy as np
import pytest

from iris_core.ingest import grid_dominance
from iris_core.models import OutputGeometry
from iris_core.quality import CellGrid, frame_features, quality_scores
from iris_testkit.synthetic import texture, to_uint8

H, W = 512, 640


def _jpeg(img, q=4):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


@pytest.fixture(scope="module")
def frames():
    scene = texture(H, W, seed=5, features=120)
    natural = [to_uint8(scene, 2.0, s) for s in (1, 2, 3)]
    return natural, _jpeg(natural[0])


def test_grid_dominance_separates_block_frames(frames):
    natural, blocky = frames
    assert float(np.median(grid_dominance(natural[0]))) < 0.15
    assert float(np.median(grid_dominance(blocky))) > 0.5


def test_block_feature_uses_source_raster_phase(frames):
    """Sampling with a non-multiple-of-8 origin and offset must still find the coded grid of the SOURCE raster."""
    natural, blocky = frames
    geom = OutputGeometry(origin_x=5, origin_y=3, width=W - 40, height=H - 40)
    grid = CellGrid(geom, 32)
    fb = frame_features(blocky, grid, 2, 1, None, 8, 247, (128,))
    fn = frame_features(natural[0], grid, 2, 1, None, 8, 247, (128,))
    assert float(np.nanmedian(fb.contexts[128]["block"])) > 0.5
    assert float(np.nanmedian(fn.contexts[128]["block"])) < 0.15


def test_t46_block_artifact_frame_does_not_win_on_artifact_energy(monkeypatch):
    """Natural frames are softer than the blocky one, so on raw band-pass energy the blocky frame would win; the
    block-grid discount is what prevents it."""
    import iris_core.quality as quality

    scene = texture(H, W, seed=5, features=120)
    soft = cv2.GaussianBlur(scene, (0, 0), 1.6)
    natural = [to_uint8(soft, 2.0, s) for s in (1, 2)]
    blocky = _jpeg(to_uint8(np.clip((scene - 0.5) * 1.6 + 0.5, 0, 1), 2.0, 3), q=4)
    geom = OutputGeometry(origin_x=0, origin_y=0, width=W, height=H)
    grid = CellGrid(geom, 32)
    srcs = {0: natural[0], 1: natural[1], 2: blocky}

    def blocky_wins():
        feats = {s: frame_features(img, grid, 0, 0, None, 8, 247) for s, img in srcs.items()}
        elig = {s: np.ones(grid.shape, bool) for s in srcs}
        rep = {s: np.zeros(grid.shape, np.float32) for s in srcs}
        q = quality_scores(feats, elig, rep, {s: 0.0 for s in srcs}).q
        return float(np.mean(np.argmax(q, axis=0) == 2))

    with_discount = blocky_wins()
    monkeypatch.setattr(quality, "BLOCK_EPS", 1e9)  # block -> 0: the undiscounted definition
    without_discount = blocky_wins()
    assert without_discount > 0.5, without_discount  # the test case really is artifact-energy dominated
    assert with_discount < 0.10, with_discount


def test_t45_unique_superior_source_keeps_bounded_headroom():
    """With a small pool p90 is the runner-up; a source with twice its structure must still score clearly higher,
    within the bounded cap (r3 §12.2 [r3-M2])."""
    from iris_core.quality import NORM_CAP

    scene = texture(H, W, seed=8, features=120)
    soft = [to_uint8(cv2.GaussianBlur(scene, (0, 0), s), 1.0, i) for i, s in enumerate((1.8, 2.0, 2.2, 2.4, 2.6))]
    sharp = to_uint8(scene, 1.0, 9)
    geom = OutputGeometry(origin_x=0, origin_y=0, width=W, height=H)
    grid = CellGrid(geom, 32)
    srcs = dict(enumerate(soft + [sharp]))
    feats = {s: frame_features(img, grid, 0, 0, 2.0 / 255, 8, 247) for s, img in srcs.items()}
    elig = {s: np.ones(grid.shape, bool) for s in srcs}
    res = quality_scores(feats, elig, {s: np.zeros(grid.shape, np.float32) for s in srcs}, {s: 0.0 for s in srcs})
    st = res.components["structure"]
    assert float(np.median(st[5])) > 1.2 and float(st.max()) <= NORM_CAP + 1e-6
    assert float(np.median(res.q[5] - np.max(res.q[:5], axis=0))) > 0.15
