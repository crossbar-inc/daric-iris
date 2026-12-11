"""Experimental, reference-only KLayout geometry. Never called by a primary renderer."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

BACKEND_VERSION = "0.30.9"
MAX_PIXELS = 16_000_000
TILE_PIXELS = 64
MAX_TILE_SHAPES = 250_000
MIN_TILE_PIXELS = 8
MAX_SUBDIVISION_DEPTH = 3


class TileShapeLimitError(ValueError):
    """A bounded geometry query could not be rendered even after subdivision."""


def read_selected(path: Path, pairs: list[list[int]], inventory: dict):
    import klayout.db as db

    if db.__version__ != BACKEND_VERSION:
        raise ValueError("unqualified KLayout version")
    options = db.LoadLayoutOptions()
    options.text_enabled = False
    mapping = db.LayerMap()
    for i, (layer, datatype) in enumerate(pairs):
        mapping.map(db.LayerInfo(layer, datatype), i)
    options.set_layer_map(mapping, False)
    layout = db.Layout()
    layout.read(str(path), options)
    if not math.isclose(layout.dbu, inventory["units"]["db_meters"] * 1e6, rel_tol=1e-12):
        raise ValueError("backend database units disagree with record inventory")
    if layout.cells() != inventory["cell_count"]:
        raise ValueError("backend cell count disagrees with record inventory")
    counts = []
    for pair in pairs:
        index = layout.find_layer(*pair)
        if index is None:
            raise ValueError("selected layer/datatype is absent")
        observed = sum(c.shapes(index).size() for c in layout.each_cell())
        expected = sum(e["count"] for e in inventory["layers"] if [e["layer"], e["datatype"]] == pair)
        if not expected or observed != expected:
            raise ValueError("backend stored shape counts disagree with independent record inventory")
        counts.append(observed)
    instances = sum(c.child_instances() for c in layout.each_cell())
    if instances != sum(inventory["elements"].get(k, 0) for k in ("SREF", "AREF")):
        raise ValueError("backend reference count disagrees with record inventory")
    return layout, {"stored_layer_shapes": counts, "stored_instances": instances}


def grid_for(layout, cell, pairs: list[list[int]], pitch_um: float, extent_um: list[float] | None) -> dict:
    import klayout.db as db

    pitch = round(pitch_um / layout.dbu)
    if pitch < 1 or not math.isclose(pitch * layout.dbu, pitch_um, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("pixel pitch must be an integer number of database units")
    bounds = db.Box()
    for pair in pairs:
        bounds += cell.bbox(layout.find_layer(*pair))
    if bounds.empty():
        raise ValueError("selected cell/layers contain no geometry")
    requested = extent_um or [v * layout.dbu for v in (bounds.left, bounds.bottom, bounds.right, bounds.top)]
    x0, y0, x1, y1 = requested
    # Snap outwards, anchored to the design origin. Values within float roundoff of a grid line stay on it.
    def snap(v, upper):
        q = v / (pitch * layout.dbu)
        if abs(q - round(q)) < 1e-10:
            q = round(q)
        return (math.ceil(q) if upper else math.floor(q)) * pitch
    x0, y0, x1, y1 = snap(x0, False), snap(y0, False), snap(x1, True), snap(y1, True)
    width, height = (x1 - x0) // pitch, (y1 - y0) // pitch
    if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
        raise ValueError("reference grid must contain 1..16 million pixels; increase pitch or request a smaller extent")
    if min(x0, y0) < -(2**30) or max(x1, y1) > 2**30:
        raise ValueError("reference extent exceeds the qualified integer-coordinate range")
    p = pitch * layout.dbu
    return {"width": width, "height": height, "pitch_dbu": pitch, "extent_dbu": [x0, y0, x1, y1],
            "dbu_um": layout.dbu, "requested_extent_um": requested, "scope": "roi" if extent_um else "selected_cell_extent",
            "pixel_center_to_design_um": [[p, 0, x0 * layout.dbu + p / 2], [0, -p, y1 * layout.dbu - p / 2]],
            "row_order": "top_to_bottom", "tile_pixels": TILE_PIXELS}


def render_coverage(layout, cell, pairs: list[list[int]], grid: dict, *, progress=None, journal=None,
                    case: str = "render", profile: bool = False) -> tuple[list[np.ndarray], dict]:
    import klayout.db as db

    say = progress or (lambda *_: None)
    w, h, pitch = grid["width"], grid["height"], grid["pitch_dbu"]
    x0, y0, _, _ = grid["extent_dbu"]
    masks = [np.zeros((h, w), np.uint8) for _ in range(len(pairs) + 1)]
    total = math.ceil(w / TILE_PIXELS) * math.ceil(h / TILE_PIXELS)
    completed, maximum_shapes, leaves, subdivisions, covered_pixels = 0, 0, 0, 0, 0
    maximum_depth = 0
    base_seconds = []

    def stage(name, **context):
        return journal.stage(name, case=case, profile=profile, **context) if journal else nullcontext({})

    def render_tile(left, bottom, nx, ny, depth, base_index):
        nonlocal maximum_shapes, leaves, subdivisions, covered_pixels, maximum_depth
        maximum_depth = max(maximum_depth, depth)
        box = db.Box(x0 + left * pitch, y0 + bottom * pitch,
                     x0 + (left + nx) * pitch, y0 + (bottom + ny) * pitch)
        extent = [box.left, box.bottom, box.right, box.top]
        context = {"base_index": base_index, "pixel_xywh_bottom_up": [left, bottom, nx, ny],
                   "extent_dbu": extent, "extent_um": [v * grid["dbu_um"] for v in extent], "depth": depth}
        counts = []
        overflow = False
        # Count each layer before materializing. The iterator is a bounding-box query, not a coverage test.
        for pair in pairs:
            with stage("geometry_query_count", layer=pair, **context) as outcome:
                iterator = cell.begin_shapes_rec_touching(layout.find_layer(*pair), box)
                count = 0
                while not iterator.at_end():
                    count += 1
                    if count > MAX_TILE_SHAPES:
                        break
                    iterator.next()
                counts.append(count)
                overflow |= count > MAX_TILE_SHAPES
                maximum_shapes = max(maximum_shapes, count)
                outcome.update(shape_count=count, count_exact=count <= MAX_TILE_SHAPES)
        if overflow:
            if depth >= MAX_SUBDIVISION_DEPTH or max(nx, ny) <= MIN_TILE_PIXELS:
                raise TileShapeLimitError(f"tile shape limit {MAX_TILE_SHAPES} exceeded at minimum subdivision: "
                                          f"{context}; layers={pairs}; counts_lower_bounds={counts}")
            subdivisions += 1
            if journal:
                journal.emit("subdivide", "geometry_query_count", case=case, counts=counts, layers=pairs, **context)
            # Partition original integer pixel indices; never change grid, resample, or discard geometry.
            widths = [nx] if nx <= MIN_TILE_PIXELS else [nx // 2, nx - nx // 2]
            heights = [ny] if ny <= MIN_TILE_PIXELS else [ny // 2, ny - ny // 2]
            y = bottom
            for height in heights:
                x = left
                for width in widths:
                    render_tile(x, y, width, height, depth + 1, base_index)
                    x += width
                y += height
            return
        regions = []
        for pair, count in zip(pairs, counts, strict=True):
            with stage("geometry_query_materialize", layer=pair, shape_count=count, **context):
                region = db.Region(cell.begin_shapes_rec_touching(layout.find_layer(*pair), box))
            if profile:
                with stage("hierarchy_expansion", layer=pair, shape_count=count, **context) as outcome:
                    # Force lazy input evaluation before timing Boolean union separately.
                    region.flatten()
                    outcome.update(materialized_shapes=region.count(), random_access=region.has_valid_polygons())
            with stage("union", layer=pair, shape_count=count, **context):
                # Integer Boolean clipping introduces rounded vertices on sloping edges,
                # changing coverage when tile size changes. Rasterize the original union;
                # rasterize's pixel window limits area without rounding new clip vertices.
                regions.append(region.merged())
            del region
        with stage("union", layer="combined", shape_count=sum(counts), **context):
            combined = db.Region()
            for region in regions:
                combined += region
            regions.append(combined.merged())
        for mask, region, layer in zip(masks, regions, [*pairs, "combined"], strict=True):
            with stage("rasterization", layer=layer, shape_count=region.count(), **context):
                area = np.asarray(region.rasterize(box.p1, db.Vector(pitch, pitch), nx, ny), dtype=np.float64)
                fraction = area / (pitch * pitch)
                if (fraction.shape != (ny, nx) or not np.isfinite(fraction).all() or
                        fraction.min() < -1e-9 or fraction.max() > 1 + 1e-9):
                    raise ValueError("backend produced invalid union coverage")
                values = np.floor(255 * np.clip(fraction, 0, 1) + .5).astype(np.uint8)
                mask[h-bottom-ny:h-bottom, left:left+nx] = values[::-1]
        covered_pixels += nx * ny
        leaves += 1

    for bottom in range(0, h, TILE_PIXELS):
        ny = min(TILE_PIXELS, h - bottom)
        for left in range(0, w, TILE_PIXELS):
            nx = min(TILE_PIXELS, w - left)
            started = time.perf_counter()
            with stage("base_tile", base_index=completed, pixel_xywh_bottom_up=[left, bottom, nx, ny]):
                render_tile(left, bottom, nx, ny, 0, completed)
            base_seconds.append(round(time.perf_counter() - started, 6))
            completed += 1
            say(completed, total)
    if covered_pixels != w * h:
        raise ValueError("adaptive tile partition did not cover the complete output grid")
    return masks, {"complete": True, "completed_tiles": completed, "expected_tiles": total,
                   "leaf_tiles": leaves, "subdivisions": subdivisions, "maximum_depth": maximum_depth,
                   "covered_pixels": covered_pixels, "base_tile_seconds": base_seconds,
                   "maximum_tile_shapes_per_layer": maximum_shapes, "tile_shape_limit": MAX_TILE_SHAPES,
                   "coverage": "union area / pixel area; round half up to uint8; no optical model",
                   "backend": "KLayout", "backend_version": BACKEND_VERSION, "profile_expansion": profile,
                   "rasterizer": "iris.klayout-region-area.v2", "annotations": "TEXT excluded, inventoried separately"}
