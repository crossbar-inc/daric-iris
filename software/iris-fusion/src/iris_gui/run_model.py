"""Read-only model of a published run package for the native inspector (r3 §15.2; IRIS-020).

All lookups use the persisted metadata only (never engine objects), with the documented convention
``source = origin + output + applied``. Invalid pixels report "No valid composite sample", never source frame zero.
"""

from __future__ import annotations

import dataclasses
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from iris_core.imageio import read_png

INVALID = 65535
PRODUCTS = ("reference", "consensus", "best_region")


@dataclasses.dataclass
class Lookup:
    product: str
    x: int
    y: int
    valid: bool
    value: int | None = None
    slot: int | None = None
    ordinal: int | None = None
    time_ms: float | None = None
    source_x: int | None = None
    source_y: int | None = None
    source_value: int | None = None
    applied: tuple[int, int] | None = None
    geometry_status: str | None = None
    estimator_disagreement: float | None = None
    integer_ambiguous: bool | None = None
    fixed_pattern_suspected: bool | None = None
    sample_count: int | None = None
    validated_count: int | None = None
    near_seam: bool = False
    near_support_change: bool = False
    localized_alternative: bool = False   # another source shows localized fine detail here (T23)
    selection_margin: float | None = None  # best-region: Q(winner) - Q(runner-up); None = fewer than 2 eligible
    message: str = ""


class RunModel:
    compact = False
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest = self._json("manifest.json")
        if self.manifest.get("schema") != "iris.run.v1":
            raise ValueError("not an IRIS Fusion run package")
        self.frames = {int(f["source_slot"]): f for f in self._json("provenance/frames.json")["frames"]}
        self.registration = self._json("provenance/registration.json")
        self.geometry = self.registration["output_geometry"]
        self.offsets = {int(t["source_slot"]): (int(t["applied_dx"]), int(t["applied_dy"])) for t in self.registration["translations"]}
        self.translations = {int(t["source_slot"]): t for t in self.registration["translations"]}
        self.products = {p["name"]: p for p in self.manifest["products"]}
        self._maps: dict[str, np.ndarray] = {}

    @property
    def display_rotation(self) -> int:
        """Clockwise display rotation from the recording's orientation metadata (0, 90, 180 or 270)."""
        meta = float((self.manifest.get("decoder") or {}).get("orientation_meta_deg") or 0.0)
        return int(round(meta / 90.0)) % 4 * 90

    def source_label(self, ordinal: int) -> str:
        inp = self.manifest.get("input", {})
        if inp.get("kind") == "image_set":
            return f"image {ordinal + 1}: {inp['files'][ordinal]['filename']}"
        return f"frame {ordinal}"

    def _json(self, rel: str):
        return json.loads((self.root / rel).read_text(encoding="utf-8"))

    @property
    def status(self) -> dict:
        return self.manifest.get("status", {})

    def optional_json(self, rel: str):
        p = self.root / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def image(self, product: str) -> np.ndarray:
        return self._cached_png(self.products[product]["image"])

    def map(self, rel: str) -> np.ndarray | None:
        if rel not in self._maps:
            p = self.root / rel
            if not p.is_file():
                return None
            self._maps[rel] = np.load(p, allow_pickle=False) if rel.endswith(".npy") else read_png(p)
        return self._maps[rel]

    def slot_map(self, product: str) -> np.ndarray:
        return self.map(self.products[product]["slot_map"])

    def valid_mask(self, product: str) -> np.ndarray:
        return self.map(self.products[product]["valid"]) > 0

    def source_frame(self, slot: int) -> np.ndarray:
        return self._cached_png(self.frames[slot]["png"])

    @lru_cache(maxsize=8)  # noqa: B019 - one model per package; bounded cache of decoded PNGs
    def _cached_png(self, rel: str) -> np.ndarray:
        return read_png(self.root / rel)

    def boundaries(self, product: str) -> np.ndarray | None:
        p = self.products[product]
        rel = p.get("source_boundaries") or p.get("support_boundaries")
        m = self.map(rel) if rel else None
        return None if m is None else m == 255

    def lookup(self, product: str, x: int, y: int) -> Lookup:
        g = self.geometry
        if not (0 <= x < g["width"] and 0 <= y < g["height"]):
            return Lookup(product, x, y, False, message="outside the output field")
        sm = self.slot_map(product)
        slot = int(sm[y, x])
        img = self.image(product)
        if slot == INVALID:
            return Lookup(product, x, y, False, message="No valid composite sample (unsupported here; not measured black)")
        dx, dy = self.offsets[slot]
        sx, sy = int(g["origin_x"]) + x + dx, int(g["origin_y"]) + y + dy
        frame = self.source_frame(slot)
        sv = int(frame[sy, sx]) if 0 <= sy < frame.shape[0] and 0 <= sx < frame.shape[1] else None
        t = self.translations[slot]
        fr = self.frames[slot]
        res = Lookup(product, x, y, True, value=int(img[y, x]), slot=slot, ordinal=int(fr["decoded_ordinal"]),
                     time_ms=fr.get("time_ms"), source_x=sx, source_y=sy, source_value=sv, applied=(dx, dy),
                     geometry_status=t.get("status"), estimator_disagreement=t.get("estimator_disagreement_px"),
                     integer_ambiguous=t.get("integer_ambiguous"), fixed_pattern_suspected=t.get("fixed_pattern_suspected"))
        # Local support (r3 §15.2) for every product: a consensus-type product reports its own eligible observations
        # (the main consensus also its validated contributors); other products report the location's eligible and
        # validated observations from the main consensus maps.
        own = self.products[product]
        cons = self.products.get("consensus", {})
        sc = self.map(own["sample_count"]) if own.get("sample_count") else self.map(cons.get("sample_count", ""))
        vc_rel = own.get("validated_count") or (None if own.get("sample_count") else cons.get("validated_count"))
        vc = self.map(vc_rel) if vc_rel else None
        res.sample_count = None if sc is None else int(sc[y, x])
        res.validated_count = None if vc is None else int(vc[y, x])
        b = self.boundaries(product)
        if b is not None:
            y0, y1, x0, x1 = max(0, y - 2), y + 3, max(0, x - 2), x + 3
            if b[y0:y1, x0:x1].any():
                if product == "best_region":
                    res.near_seam = True
                else:
                    res.near_support_change = True
        if product == "best_region":
            alt = self.map("maps/localized_alternative.png")
            res.localized_alternative = bool(alt is not None and alt[y, x] > 0)
            mg = self.map("maps/selection_margin.npy")
            if mg is not None and np.isfinite(mg[y, x]):
                res.selection_margin = round(float(mg[y, x]), 4)
        if sv is None or sv != res.value:
            res.message = "PROVENANCE MISMATCH — run the verifier"  # should never happen for a verified package
        return res
