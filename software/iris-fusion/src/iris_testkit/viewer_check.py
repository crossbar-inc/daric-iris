"""T34: drive the exported offline viewer in a real installed browser and compare its lookups with canonical values.

The page is opened from the extracted package on disk (``file://``) in an offline browser context. The run folder is
selected through the viewer's own folder input. For every product, the values the viewer reports at random
coordinates are compared with values computed here independently from the persisted files: product PNG, slot map,
registration record and canonical source-frame PNG. Clicks at 100% and 200% check the pointer-to-pixel mapping.

Test-only (needs Playwright and an installed Edge/Chrome). Never bundled.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from iris_core.imageio import read_png
from iris_core.models import INVALID_SLOT

LOOKUP_JS = """async pts => {
  const out = [];
  for (const [x, y] of pts) { window.lastLookup = undefined; await window.irisInspect(x, y); out.push(window.lastLookup); }
  return out;
}"""


def to_display(x: int, y: int, w: int, h: int, rot: int) -> tuple[int, int]:
    """Canonical (x, y) -> displayed (u, v) for a clockwise display rotation (independent of the viewer's code)."""
    return {0: (x, y), 90: (h - 1 - y, x), 180: (w - 1 - x, h - 1 - y), 270: (y, w - 1 - x)}[rot]


def _points(smap: np.ndarray, rng: np.random.Generator, n_random: int, n_valid: int) -> list[tuple[int, int]]:
    h, w = smap.shape
    pts = {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}
    while len(pts) < 4 + n_random:
        pts.add((int(rng.integers(w)), int(rng.integers(h))))
    vy, vx = np.nonzero(smap != INVALID_SLOT)
    for i in rng.choice(len(vy), size=min(n_valid, len(vy)), replace=False):
        pts.add((int(vx[i]), int(vy[i])))
    iy, ix = np.nonzero(smap == INVALID_SLOT)
    for i in rng.choice(len(iy), size=min(10, len(iy)), replace=False):
        pts.add((int(ix[i]), int(iy[i])))
    return sorted(pts)


def check_viewer(run_dir: str | Path, channel: str, *, n_random: int = 60, n_valid: int = 110, seed: int = 0,
                 headless: bool = True, viewport: tuple[int, int] = (1400, 900),
                 color_scheme: str = "light") -> dict:
    from playwright.sync_api import sync_playwright

    run_dir = Path(run_dir).resolve()
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    reg = json.loads((run_dir / "provenance/registration.json").read_text(encoding="utf-8"))
    frames = {f["source_slot"]: f for f in json.loads((run_dir / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]}
    geom = reg["output_geometry"]
    trans = {t["source_slot"]: t for t in reg["translations"]}
    sources: dict[int, np.ndarray] = {}

    def source(slot: int) -> np.ndarray:
        if slot not in sources:
            sources[slot] = read_png(run_dir / frames[slot]["png"])
        return sources[slot]

    rng = np.random.default_rng(seed)
    report: dict = {"test": "T34", "channel": channel, "viewer": "viewer/viewer.html", "products": [], "problems": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=headless)
        report["browser_version"] = browser.version
        context = browser.new_context(offline=True, viewport={"width": viewport[0], "height": viewport[1]},
                                      color_scheme=color_scheme)
        page = context.new_page()
        requests: list[str] = []
        page.on("request", lambda r: requests.append(r.url))
        console_errors: list[str] = []
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.goto((run_dir / "viewer" / "viewer.html").as_uri())
        # Keyboard activation reaches the existing directory input handler. Playwright intercepts
        # the picker; a DOM cancel event checks unchanged state, not the real OS Cancel button.
        page.keyboard.press("Tab")
        focused = page.locator("#folder").evaluate("el => el === document.activeElement")
        report["folder_keyboard_focus"] = focused
        if not focused:
            report["problems"].append("folder picker is not first in keyboard navigation")
        for key in ("Enter", "Space"):
            with page.expect_file_chooser() as chooser:
                page.locator("#folder").press(key)
            if key == "Enter":
                chooser.value.element.dispatch_event("cancel")
                if page.locator("#folder").evaluate("el => el.files.length") != 0:
                    report["problems"].append("cancelled folder selection changed the input")
            else:
                chooser.value.set_files(str(run_dir))
        report["viewport"] = list(viewport)
        report["color_scheme"] = color_scheme
        page.wait_for_function("window.irisLoaded !== undefined", timeout=180_000)
        report["load_status"] = page.evaluate("window.irisLoaded")
        if report["load_status"] != "ok":
            report["problems"].append(f"viewer did not load the package: {report['load_status']}")
        else:
            cons = next((p for p in man["products"] if p["name"] == "consensus"), {})
            for prod in man["products"]:
                img = read_png(run_dir / prod["image"])
                smap = np.load(run_dir / prod["slot_map"], allow_pickle=False)
                supp_rel = prod.get("sample_count") or cons.get("sample_count")  # local support shown for every product
                supp = np.load(run_dir / supp_rel, allow_pickle=False) if supp_rel else None
                pts = _points(smap, rng, n_random, n_valid)
                page.evaluate("name => window.irisShow(name)", prod["name"])
                got = page.evaluate(LOOKUP_JS, [list(pt) for pt in pts])
                checked = invalid = 0
                for (x, y), g in zip(pts, got, strict=True):
                    slot = int(smap[y, x])
                    if g is None:
                        report["problems"].append(f"{prod['name']} ({x},{y}): no lookup result")
                        continue
                    if slot == INVALID_SLOT:
                        invalid += 1
                        if g.get("slot") is not None:
                            report["problems"].append(f"{prod['name']} ({x},{y}): invalid pixel reported as slot {g['slot']}")
                        continue
                    t = trans[slot]
                    sx, sy = geom["origin_x"] + x + t["applied_dx"], geom["origin_y"] + y + t["applied_dy"]
                    expect = {"slot": slot, "ordinal": frames[slot]["decoded_ordinal"], "sx": sx, "sy": sy,
                              "output_value": int(img[y, x]), "source_value": int(source(slot)[sy, sx])}
                    if supp is not None:
                        expect["support"] = int(supp[y, x])
                    diff = {k: (g.get(k), v) for k, v in expect.items() if g.get(k) != v}
                    if diff:
                        report["problems"].append(f"{prod['name']} ({x},{y}): viewer != canonical {diff}")
                    checked += 1
                report["products"].append({"name": prod["name"], "points": len(pts), "valid_points_compared": checked,
                                           "invalid_points_compared": invalid})
                if checked < 100:
                    report["problems"].append(f"{prod['name']}: only {checked} valid coordinates compared (need >= 100)")
            # Original-frame comparison at the same location (r3 §12.5), for every frame of the package.
            first = man["products"][-1]
            page.evaluate("name => window.irisShow(name)", first["name"])
            smap = np.load(run_dir / first["slot_map"], allow_pickle=False)
            vy, vx = np.nonzero(smap != INVALID_SLOT)
            compared = 0
            for k in rng.choice(len(vy), size=min(8, len(vy)), replace=False):
                x, y = int(vx[k]), int(vy[k])
                page.evaluate("async ([x, y]) => { await window.irisInspect(x, y); }", [x, y])
                for slot in sorted(frames):
                    got = page.evaluate("async s => await window.irisCompare(s)", slot)
                    t = trans[slot]
                    sx, sy = geom["origin_x"] + x + t["applied_dx"], geom["origin_y"] + y + t["applied_dy"]
                    src = source(slot)
                    want = int(src[sy, sx]) if 0 <= sy < src.shape[0] and 0 <= sx < src.shape[1] else None
                    if [got["sx"], got["sy"], got["center"]] != [sx, sy, want]:
                        report["problems"].append(f"compare frame slot {slot} at ({x},{y}): {got} != {(sx, sy, want)}")
                    compared += 1
            report["frame_comparisons"] = compared
            if compared == 0:
                report["problems"].append("no original-frame comparison was exercised")
            rot = int(page.evaluate("window.irisDisplayRotation()"))
            report["display_rotation"] = rot
            # Pointer mapping at 100% and 200% (the operator's actual interaction path), through any display rotation.
            page.evaluate("name => window.irisShow(name)", man["products"][0]["name"])
            clicks = []
            for zoom_button, zoom in (("#z1", 1), ("#z2", 2)):
                page.click(zoom_button)
                for x, y in ((3, 2), (17, 11), (40, 25)):
                    page.evaluate("window.lastLookup = undefined")
                    # Centre of the painted pixel: the canvas is painted at its origin rounded to a whole pixel.
                    u, v = to_display(x, y, geom["width"], geom["height"], rot)
                    page.evaluate("([a, b]) => { const s = document.getElementById('stage');"
                                  " s.scrollLeft = Math.max(0, a - 60); s.scrollTop = Math.max(0, b - 60); }", [u * zoom, v * zoom])
                    r = page.evaluate("(() => { const r = document.getElementById('view').getBoundingClientRect();"
                                      " return [r.left, r.top]; })()")
                    report.setdefault("canvas_origin_css_px", r)
                    page.mouse.click(round(r[0]) + (u + 0.5) * zoom, round(r[1]) + (v + 0.5) * zoom)
                    page.wait_for_function("window.lastLookup !== undefined", timeout=30_000)
                    got = page.evaluate("[window.lastLookup.x, window.lastLookup.y]")
                    clicks.append({"zoom": zoom, "clicked": [x, y], "reported": got})
                    if got != [x, y]:
                        report["problems"].append(f"click at zoom {zoom} on ({x},{y}) reported {got}")
            page.keyboard.press("ArrowRight")
            page.keyboard.press("ArrowDown")
            u, v = to_display(40, 25, geom["width"], geom["height"], rot)  # arrows move one pixel on screen
            inv = {to_display(a, b, geom["width"], geom["height"], rot): (a, b)
                   for a in range(38, 43) for b in range(23, 28)}
            ex, ey = inv[(u + 1, v + 1)]
            page.wait_for_function(f"window.lastLookup && window.lastLookup.x === {ex} && window.lastLookup.y === {ey}",
                                   timeout=30_000)
            clicks.append({"keys": ["ArrowRight", "ArrowDown"], "from": [40, 25], "reported": [ex, ey]})
            report["clicks"] = clicks
        non_file = [u for u in requests if not u.startswith("file:")]
        report["requests"] = {"total": len(requests), "non_file": non_file}
        if non_file:
            report["problems"].append(f"viewer made non-local requests: {non_file[:5]}")
        report["page_errors"] = console_errors
        if console_errors:
            report["problems"].append(f"page errors: {console_errors[:3]}")
        browser.close()
    report["passed"] = not report["problems"]
    return report


def check_viewer_views(run_dir: str | Path, channel: str, *, n_points: int = 25, seed: int = 3, headless: bool = True) -> dict:
    """The exported viewer's derivative views (r3 §14.5 [r3-D2]): every processed fusion view of the composite is
    listed with its label, displays the processed image's values, shows the unchanged composite while held, and the
    inspector keeps reporting the composite's unchanged samples while it says what the view shows."""
    from playwright.sync_api import sync_playwright

    from iris_core.image_bases import result_title
    from iris_core.processing import list_views, shown_label

    run_dir = Path(run_dir).resolve()
    recs = {r["view_id"]: r for r in list_views(run_dir)
            if r.get("kind") in ("processed_fusion", "saved_scan_base")}
    faithful = read_png(run_dir / "images/best_region_source.png")
    smap = np.load(run_dir / "maps/composite_source_slot.npy", allow_pickle=False)
    ys, xs = np.nonzero(smap != INVALID_SLOT)
    rng = np.random.default_rng(seed)
    pts = [(int(xs[i]), int(ys[i])) for i in rng.choice(len(xs), min(n_points, len(xs)), replace=False)]
    report: dict = {"channel": channel, "views": sorted(shown_label(result_title(r)) for r in recs.values()),
                   "points": len(pts), "problems": []}
    if not recs:
        report["problems"].append("the package has no processed fusion views")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=headless)
        report["browser_version"] = browser.version
        page = browser.new_context(offline=True).new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((run_dir / "viewer" / "viewer.html").as_uri())
        page.set_input_files("#folder", str(run_dir))
        page.wait_for_function("window.irisLoaded !== undefined", timeout=180_000)
        if page.evaluate("window.irisLoaded") != "ok":
            report["problems"].append(f"viewer did not load: {page.evaluate('window.irisLoaded')}")
        else:
            listed = {(v["view_id"], v["product"]) for v in page.evaluate("window.irisViews()")}
            missing = {(k, "best_region") for k in recs} - listed
            if missing:
                report["problems"].append(f"processed views not listed: {sorted(missing)}")
            page.evaluate("name => window.irisShow(name)", "best_region")
            for preset, rec in recs.items():
                processed = read_png(run_dir / rec["output"]["path"])
                page.evaluate("id => window.irisShowView(id)", rec["view_id"])
                if page.evaluate("window.irisBadge()") != shown_label(rec["label"]):
                    report["problems"].append(f"{preset}: badge is not the record's label")
                title = shown_label(result_title(rec))
                if page.locator("#viewsel option:checked").inner_text() != title:
                    report["problems"].append(f"{preset}: menu name is not {title}")
                for x, y in pts:
                    if page.evaluate("([x, y]) => window.irisDisplayed(x, y)", [x, y]) != int(processed[y, x]):
                        report["problems"].append(f"{preset} ({x},{y}): displayed value is not the processed value")
                    look = page.evaluate("async ([x, y]) => { await window.irisInspect(x, y); return window.lastLookup; }", [x, y])
                    if not (look and look["output_value"] == int(faithful[y, x]) == look["source_value"]):
                        report["problems"].append(f"{preset} ({x},{y}): the inspector did not report the unchanged sample")
                    if f"Displayed: {title}" not in page.inner_text("#info"):
                        report["problems"].append(f"{preset} ({x},{y}): the inspector does not say what the view shows")
                x, y = pts[0]
                page.evaluate("window.irisHold(true)")
                if page.evaluate("([x, y]) => window.irisDisplayed(x, y)", [x, y]) != int(faithful[y, x]):
                    report["problems"].append(f"{preset}: hold-to-compare did not show the unchanged composite")
                page.evaluate("window.irisHold(false)")
        browser.close()
    report["page_errors"] = errors
    report["passed"] = not report["problems"] and not errors
    return report
