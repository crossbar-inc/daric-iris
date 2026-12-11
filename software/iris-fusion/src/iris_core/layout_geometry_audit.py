"""Independent Boolean areas on KLayout polygons; not an independent parser audit.

GDSTK and KLayout remain development dependencies excluded from the installer.
"""

from __future__ import annotations

import math

from .layout_geometry import MAX_TILE_SHAPES, TILE_PIXELS

PROBES = (0, 7, 8, 15, 16, 31, 32, 47, 48, 55, 56, 63)


def check_pixels(layout, cell, pairs, grid, masks, journal, case):
    import gdstk
    import klayout.db as db

    if gdstk.__version__ != "1.0.1":
        raise ValueError("unqualified independent area oracle version")
    w, h, pitch = grid["width"], grid["height"], grid["pitch_dbu"]
    x0, y0, _, _ = grid["extent_dbu"]
    samples = []
    for bottom in range(0, h, TILE_PIXELS):
        for left in range(0, w, TILE_PIXELS):
            for dy in PROBES:
                for dx in PROBES:
                    col, by = left + dx, bottom + dy
                    if col >= w or by >= h:
                        continue
                    x, y = x0 + col * pitch, y0 + by * pitch
                    box = db.Box(x, y, x + pitch, y + pitch)
                    rect = gdstk.rectangle((x, y), (x + pitch, y + pitch))
                    polygons = []
                    with journal.stage("independent_pixel_check", case=case, pixel_bottom_up=[col, by],
                                       extent_dbu=[x, y, x + pitch, y + pitch]) as outcome:
                        for pair in pairs:
                            iterator = cell.begin_shapes_rec_touching(layout.find_layer(*pair), box)
                            found = []
                            while not iterator.at_end():
                                if len(found) >= MAX_TILE_SHAPES:
                                    raise ValueError("independent pixel query exceeds shape limit")
                                polygon = iterator.shape().polygon
                                if polygon is None:
                                    raise ValueError("oracle encountered unsupported non-polygon geometry")
                                polygon = polygon.transformed(iterator.itrans()).to_simple_polygon()
                                found.append(gdstk.Polygon([(p.x, p.y) for p in polygon.each_point()]))
                                iterator.next()
                            polygons.append(found)
                        combined = [p for layer in polygons for p in layer]
                        counts, errors = [], []
                        for i, found in enumerate([*polygons, combined]):
                            clipped = gdstk.boolean(found, rect, "and", precision=1) if found else []
                            expected = sum(p.area() for p in clipped) / (pitch * pitch) * 255
                            observed = int(masks[i][h - 1 - by, col])
                            error = abs(observed - expected)
                            if not math.isfinite(expected):
                                raise ValueError("nonfinite independent oracle area")
                            counts.append(len(found))
                            errors.append(error)
                            samples.append({"layer_index": i, "col": col, "row": h - 1 - by,
                                            "observed": observed, "expected": round(expected, 6),
                                            "absolute_error": round(error, 6)})
                        outcome.update(shape_counts=counts, absolute_errors=errors)
    maximum = max(s["absolute_error"] for s in samples)
    return {"passed": maximum <= 2, "max_error_codes": maximum,
            "rms_error_codes": round(math.sqrt(sum(s["absolute_error"]**2 for s in samples) / len(samples)), 6),
            "sample_count": len(samples), "tolerance_codes": 2, "samples": samples,
            "boundary": "independent GDSTK Boolean areas on KLayout transformed polygons; shared parser/hierarchy"}
