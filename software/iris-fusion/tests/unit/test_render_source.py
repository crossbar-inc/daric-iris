"""Integer renderer tests (r3 §9.5; T12, T20; I02, I04, I05)."""

import numpy as np
import pytest

from iris_core.models import INVALID_SLOT, OutputGeometry
from iris_core.render_source import RenderError, render_assignment, render_reference, source_window


class ArrayFrames:
    def __init__(self, arrays):
        self.arrays = arrays

    def frame(self, slot):
        return self.arrays[slot]


def _coords_frame(h=40, w=50):
    """Frame whose value encodes its own coordinate (mod 256) so any sign/offset error is visible."""
    yy, xx = np.mgrid[0:h, 0:w]
    return ((yy * 7 + xx * 3) % 256).astype(np.uint8)


@pytest.mark.parametrize("dx,dy", [(0, 0), (3, -2), (-4, 5), (7, 7), (-9, -1)])
def test_source_window_follows_reference_to_source_convention(dx, dy):
    f = _coords_frame()
    g = OutputGeometry(origin_x=10, origin_y=8, width=20, height=15)
    vals, valid = source_window(f, g, dx, dy)
    for y in range(g.height):
        for x in range(g.width):
            sx, sy = g.origin_x + x + dx, g.origin_y + y + dy
            inside = 0 <= sx < f.shape[1] and 0 <= sy < f.shape[0]
            assert valid[y, x] == inside
            assert vals[y, x] == (f[sy, sx] if inside else 0)


def test_source_window_partial_and_fully_outside():
    f = _coords_frame()
    g = OutputGeometry(0, 0, 50, 40)
    vals, valid = source_window(f, g, -45, 0)  # mostly outside to the left
    assert valid[:, :45].sum() == 0 and valid[:, 45:].all()
    vals, valid = source_window(f, g, 0, 100)  # completely outside
    assert not valid.any() and not vals.any()


def test_source_window_rejects_fractional_offsets():
    with pytest.raises(RenderError):
        source_window(_coords_frame(), OutputGeometry(0, 0, 5, 5), 0.5, 0)  # type: ignore[arg-type]


def test_render_assignment_exact_samples_random_property():
    rng = np.random.default_rng(3)
    frames = ArrayFrames([rng.integers(0, 256, (60, 70), dtype=np.uint8) for _ in range(5)])
    offsets = {s: (int(rng.integers(-3, 4)), int(rng.integers(-3, 4))) for s in range(5)}
    g = OutputGeometry(5, 6, 55, 48)
    slot_map = rng.integers(0, 5, (g.height, g.width)).astype(np.uint16)
    slot_map[rng.random(slot_map.shape) < 0.1] = INVALID_SLOT
    img, valid = render_assignment(frames, g, offsets, slot_map, block_rows=7)
    for y, x in zip(*np.nonzero(slot_map != INVALID_SLOT), strict=False):
        s = int(slot_map[y, x])
        dx, dy = offsets[s]
        assert img[y, x] == frames.frame(s)[g.origin_y + y + dy, g.origin_x + x + dx]
    assert np.array_equal(valid, slot_map != INVALID_SLOT)
    assert not img[slot_map == INVALID_SLOT].any()


def test_render_assignment_refuses_out_of_raster_assignment():
    frames = ArrayFrames([_coords_frame()])
    g = OutputGeometry(0, 0, 50, 40)
    slot_map = np.zeros((40, 50), np.uint16)
    with pytest.raises(RenderError, match="outside the raster"):
        render_assignment(frames, g, {0: (2, 0)}, slot_map)  # right edge would read x = 50, 51


def test_render_assignment_requires_offsets_and_uint16():
    frames = ArrayFrames([_coords_frame()])
    g = OutputGeometry(0, 0, 10, 10)
    with pytest.raises(RenderError):
        render_assignment(frames, g, {}, np.zeros((10, 10), np.uint16))
    with pytest.raises(RenderError):
        render_assignment(frames, g, {0: (0, 0)}, np.zeros((10, 10), np.int32))


def test_render_reference_is_identity_crop():
    f = _coords_frame()
    g = OutputGeometry(30, 25, 40, 30)  # extends past the raster on the right and bottom
    img, valid, smap = render_reference(ArrayFrames([f, f]), g, 1)
    assert valid[:15, :20].all() and not valid[15:, :].any() and not valid[:, 20:].any()
    assert np.array_equal(img[:15, :20], f[25:40, 30:50])
    assert set(np.unique(smap[valid])) == {1} and set(np.unique(smap[~valid])) == {INVALID_SLOT}


def test_aud15_scorer_samples_exactly_what_the_renderer_renders(tmp_path):
    """r3 §12.2 'score what is rendered' (audit AUD-15): quality features read the same integer coordinate table."""
    from iris_core.frame_store import FrameStore
    from iris_core.quality import CellGrid, frame_features

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (200, 300), dtype=np.uint8)
    store = FrameStore.build(tmp_path / "s", [(0, frame, 0.0)])
    geom = OutputGeometry(17, 9, 256, 160)
    dx, dy = -5, 7
    img, valid = render_assignment(store, geom, {0: (dx, dy)}, np.zeros((160, 256), np.uint16))
    assert valid.all()
    feats = frame_features(frame, CellGrid(geom, 32), dx, dy, None, 8, 247, (128,))
    rendered_cell_means = img.astype(np.float64).reshape(5, 32, 8, 32).mean(axis=(1, 3)) / 255.0
    assert np.allclose(feats.cell_mean, rendered_cell_means, atol=1e-6)
    shifted = frame_features(frame, CellGrid(geom, 32), dx + 1, dy, None, 8, 247, (128,))
    assert not np.allclose(shifted.cell_mean, rendered_cell_means, atol=1e-6)  # a one-pixel offset change is visible
