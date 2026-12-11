"""The ONLY primary source-pixel renderer (r3 §4.2, §9.5; I02, I04, I05).

Primary samples are produced exclusively by integer slicing of immutable canonical frames:

    source_x = origin_x + output_x + applied_dx[slot]
    source_y = origin_y + output_y + applied_dy[slot]

No interpolation, normalisation, blending, reflection or inpainting can occur here. Out-of-raster locations are
invalid (slot 65535, value 0, mask 0); they are never extrapolated.
"""

from __future__ import annotations

import numpy as np

from .models import INVALID_SLOT, OutputGeometry


class RenderError(RuntimeError):
    pass


def source_window(frame: np.ndarray, geometry: OutputGeometry, dx: int, dy: int,
                  row0: int = 0, row1: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Values and in-raster validity for output rows [row0, row1) of one source under an integer translation.

    Returns (values uint8 (h, W), valid bool (h, W)). Pixels whose source coordinate lies outside the raster are
    value 0 / valid False. Implemented as a single rectangular slice copy: an exact integer lookup.
    """
    if not (isinstance(dx, (int, np.integer)) and isinstance(dy, (int, np.integer))):
        raise RenderError("applied offsets must be integers (I04)")
    row1 = geometry.height if row1 is None else row1
    h, w = row1 - row0, geometry.width
    src_h, src_w = frame.shape
    values = np.zeros((h, w), dtype=np.uint8)
    valid = np.zeros((h, w), dtype=bool)
    # Source rectangle for this output block, then intersect with the raster.
    sy0, sx0 = geometry.origin_y + row0 + int(dy), geometry.origin_x + int(dx)
    cy0, cy1 = max(sy0, 0), min(sy0 + h, src_h)
    cx0, cx1 = max(sx0, 0), min(sx0 + w, src_w)
    if cy0 < cy1 and cx0 < cx1:
        oy0, ox0 = cy0 - sy0, cx0 - sx0
        values[oy0:oy0 + (cy1 - cy0), ox0:ox0 + (cx1 - cx0)] = frame[cy0:cy1, cx0:cx1]
        valid[oy0:oy0 + (cy1 - cy0), ox0:ox0 + (cx1 - cx0)] = True
    return values, valid


def render_assignment(frames, geometry: OutputGeometry, offsets: dict[int, tuple[int, int]],
                      slot_map: np.ndarray, block_rows: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Render a primary image from a per-pixel source-slot assignment.

    ``frames`` is anything with ``frame(slot)`` (e.g. FrameStore). Every pixel with a real slot must map inside that
    source's raster; an out-of-raster assignment is a decision bug and raises instead of being silently invalidated.
    Returns (image uint8, valid bool); invalid pixels are 0 / False.
    """
    if slot_map.dtype != np.uint16 or slot_map.shape != (geometry.height, geometry.width):
        raise RenderError(f"slot map must be uint16 {(geometry.height, geometry.width)}")
    image = np.zeros(slot_map.shape, dtype=np.uint8)
    valid = np.zeros(slot_map.shape, dtype=bool)
    for r0 in range(0, geometry.height, block_rows):
        r1 = min(r0 + block_rows, geometry.height)
        sm = slot_map[r0:r1]
        for slot in np.unique(sm):
            slot = int(slot)
            if slot == INVALID_SLOT:
                continue
            if slot not in offsets:
                raise RenderError(f"slot {slot} has no applied translation")
            dx, dy = offsets[slot]
            vals, inb = source_window(frames.frame(slot), geometry, dx, dy, r0, r1)
            sel = sm == slot
            if not np.all(inb[sel]):
                raise RenderError(f"slot {slot}: assignment references source coordinates outside the raster")
            image[r0:r1][sel] = vals[sel]
            valid[r0:r1][sel] = True
    return image, valid


def render_reference(frames, geometry: OutputGeometry, reference_slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SOURCE_REFERENCE: the reference frame on the output field (identity translation). Returns image, valid, slot map."""
    vals, valid = source_window(frames.frame(reference_slot), geometry, 0, 0)
    slot_map = np.where(valid, np.uint16(reference_slot), np.uint16(INVALID_SLOT)).astype(np.uint16)
    vals[~valid] = 0
    return vals, valid, slot_map
