"""Viewing derivatives: gamma → optional CLAHE → thresholded unsharp mask (r3 §14; IRIS-022; I07, I12).

A derivative is a NUMERICAL_VIEW: a processed viewing aid, never unchanged source pixels. It is computed from an
immutable parent product image and written to ``views/<view id>.png`` + ``views/<view id>.json`` inside the run
folder. Views are outside the primary hash index (like ``logs/``); each view records its parent's SHA-256, the
complete parameters, the operation order, the mask policy, clipping statistics and its own output SHA-256, and the
verifier checks those lineage claims. Creating a view never modifies any existing file.

Sharpening is reduced smoothly near processing transitions (r3 §14.2): source-switch boundaries and alignment
ambiguities for the best-region composite, support-count boundaries for the consensus, and invalid pixels for every
product. Invalid pixels stay 0 and never feed the filters (mask-aware normalised convolution).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import ALGORITHM_ID, __version__, runtime
from .hashing import file_sha256
from .imageio import atomic_write_bytes, encode_png, read_png

VIEW_CLASS = "NUMERICAL_VIEW"
ORDER = ("gamma", "clahe", "unsharp")
NORMAL = {"amount": (0.0, 1.5), "sigma": (0.4, 3.0), "threshold": (0.0, 0.1), "gamma": (0.25, 4.0),
          "clahe_clip": (1.0, 4.0), "clahe_tile_px": (32, 512)}
ADVANCED = {"amount": (0.0, 4.0), "sigma": (0.3, 8.0)}
CLIP_WARNING_FRACTION = 0.005   # r3 §14.2: warn when >0.5 % of valid pixels are newly clipped
# Local contrast (CLAHE), version 2 (owner finding R3-11, 2026-10-08): OpenCV's 8-bit CLAHE on tiles of exactly tile_px.
# Version 1 equalised a 16-bit histogram: the clip limit, counted per bin of 65,536, collapsed to its minimum below
# 256-px tiles (every clip limit gave the same image), and the tile grid was rounded down (most steps from 256 px up
# changed nothing). A view using local contrast names the version in its id, so it never passes for an earlier view.
LOCAL_CONTRAST = {"version": 2, "implementation": "OpenCV CLAHE on the image rounded to 8 bits; the clip limit is relative "
                  "to the mean count of a 256-bin tile histogram; tiles of exactly tile_px, the last row and column "
                  "completed by mirroring (BORDER_REFLECT_101)"}
GENTLE = {"unsharp": {"amount": 0.5, "sigma": 1.0, "threshold": 2.0 / 255.0}}

PRODUCT_MASKS = {  # product -> (image, validity mask, transition masks)
    "reference": ("images/reference_source.png", "maps/reference_valid.png", ()),
    "consensus": ("images/consensus_source.png", "maps/consensus_valid.png", ("maps/consensus_support_boundaries.png",)),
    "best_region": ("images/best_region_source.png", "maps/composite_valid.png",
                    ("maps/composite_source_boundaries.png",)),
}


class EnhanceError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class ViewParams:
    gamma: float | None = None
    clahe: dict | None = None          # {"clip_limit": float, "tile_px": int}
    unsharp: dict | None = None        # {"amount": float, "sigma": float, "threshold": float}
    advanced: bool = False

    def validate(self) -> None:
        def within(name, value, rng):
            if not (rng[0] <= value <= rng[1]):
                raise EnhanceError(f"{name}={value} is outside the {'advanced' if self.advanced else 'normal'} range {rng}")

        if self.gamma is None and self.clahe is None and self.unsharp is None:
            raise EnhanceError("no operation selected")
        if self.gamma is not None:
            within("gamma", float(self.gamma), NORMAL["gamma"])
        if self.clahe is not None:
            within("clahe clip_limit", float(self.clahe["clip_limit"]), NORMAL["clahe_clip"])
            within("clahe tile_px", int(self.clahe["tile_px"]), NORMAL["clahe_tile_px"])
        if self.unsharp is not None:
            rng = ADVANCED if self.advanced else NORMAL
            within("amount", float(self.unsharp["amount"]), rng["amount"])
            within("sigma", float(self.unsharp["sigma"]), rng["sigma"])
            within("threshold", float(self.unsharp["threshold"]), NORMAL["threshold"])

    def canonical(self) -> dict:
        return {"gamma": self.gamma, "clahe": self.clahe, "unsharp": self.unsharp, "advanced": self.advanced}

    def view_id(self, product: str) -> str:
        blob = json.dumps({**self.canonical(), **id_tags(self.clahe)}, sort_keys=True, separators=(",", ":"))
        return f"{product}-{hashlib.sha256(blob.encode()).hexdigest()[:12]}"


def id_tags(clahe: dict | None) -> dict:
    """What a view id names besides the settings: the local-contrast version when it is used (ids without it keep
    their value)."""
    return {"local_contrast_version": LOCAL_CONTRAST["version"]} if clahe is not None else {}


def local_contrast(x: np.ndarray, clip_limit: float, tile_px: int) -> np.ndarray:
    """CLAHE of a float image in [0, 1] (r3 §14.1), as OpenCV defines it for 8-bit images: tiles of exactly ``tile_px``
    (the image is completed to whole tiles by mirroring, then cropped back) and a clip limit relative to the mean count
    of a 256-bin histogram, so every clip limit and tile size in the normal range gives its own result."""
    h, w = x.shape
    gy, gx = max(1, -(-h // tile_px)), max(1, -(-w // tile_px))
    pad_y, pad_x = (gy * tile_px - h) if gy > 1 else 0, (gx * tile_px - w) if gx > 1 else 0
    u8 = np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)
    if pad_y or pad_x:
        u8 = cv2.copyMakeBorder(u8, 0, pad_y, 0, pad_x, cv2.BORDER_REFLECT_101)
    out = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(gx, gy)).apply(u8)[:h, :w]
    return out.astype(np.float32) / 255.0


def suppression_weights(valid: np.ndarray, transitions: list[np.ndarray], distance_px: int) -> np.ndarray:
    """1 far from any transition or invalid pixel, ramping linearly to 0 at it (r3 §14.2 'reduce smoothly')."""
    band = ~valid
    for t in transitions:
        band |= t
    if not band.any():
        return np.ones(valid.shape, np.float32)
    dist = cv2.distanceTransform((~band).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(dist / max(1, distance_px), 0.0, 1.0).astype(np.float32)


def _masked_blur(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    m = valid.astype(np.float32)
    num = cv2.GaussianBlur(x * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), x)


def apply_view_ops(x: np.ndarray, valid: np.ndarray, weights: np.ndarray, params: ViewParams) -> tuple[np.ndarray, list[str]]:
    """Gamma → optional CLAHE → thresholded unsharp mask on a float image in [0, 1] (r3 §14.1, §14.3). Returns the
    unclipped result and the operations applied. Shared by the viewing aids and the processed tier (processing.py)."""
    applied = []
    if params.gamma is not None:
        x = np.power(np.clip(x, 0.0, 1.0), 1.0 / float(params.gamma))
        applied.append("gamma")
    if params.clahe is not None:
        x = local_contrast(x, float(params.clahe["clip_limit"]), int(params.clahe["tile_px"]))
        applied.append("clahe")
    if params.unsharp is not None:
        u = params.unsharp
        detail = x - _masked_blur(x, valid, float(u["sigma"]))
        soft = np.sign(detail) * np.maximum(np.abs(detail) - float(u["threshold"]), 0.0)
        x = x + float(u["amount"]) * soft * weights
        applied.append("unsharp")
    return x, applied


def render_view(image: np.ndarray, valid: np.ndarray, weights: np.ndarray, params: ViewParams) -> tuple[np.ndarray, dict]:
    """Pure function: parent uint8 image -> derivative uint8 image plus statistics. Invalid pixels stay 0."""
    params.validate()
    pre_clip, applied = apply_view_ops(image.astype(np.float32) / 255.0, valid, weights, params)
    out = np.clip(pre_clip, 0.0, 1.0)
    out_u8 = np.where(valid, np.round(out * 255.0), 0).astype(np.uint8)
    nvalid = max(1, int(valid.sum()))
    parent_clipped = int(np.count_nonzero(valid & ((image == 0) | (image == 255))))
    view_clipped = int(np.count_nonzero(valid & ((out_u8 == 0) | (out_u8 == 255))))
    added = max(0, view_clipped - parent_clipped) / nvalid
    stats = {"operations_applied": applied, "valid_pixels": int(valid.sum()),
             "clipped_fraction_parent": round(parent_clipped / nvalid, 6), "clipped_fraction_view": round(view_clipped / nvalid, 6),
             "clipped_fraction_added": round(added, 6), "clip_warning": added > CLIP_WARNING_FRACTION}
    return out_u8, stats


def product_files(run_dir: str | Path, product: str) -> tuple[str, str, tuple[str, ...]]:
    """(image, validity mask, transition masks) of a primary product: the three main products, or any further
    source-derived product of the package (appearance-group consensus views) as declared in its manifest."""
    if product in PRODUCT_MASKS:
        return PRODUCT_MASKS[product]
    root = Path(run_dir)
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {"products": []}
    for p in manifest.get("products", []):
        if p.get("name") == product and p.get("output_class") in ("SOURCE_REFERENCE", "SOURCE_COMPOSITE"):
            trans = tuple(t for t in (p.get("support_boundaries"), p.get("source_boundaries")) if t)
            return p["image"], p["valid"], trans
    names = [p.get("name") for p in manifest.get("products", [])]
    raise EnhanceError(f"unknown product {product!r}; this package has {names}")


def product_transitions(run_dir: str | Path, product: str) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    """Validity and the processing transitions near which sharpening is reduced (r3 §14.2): source switches and
    alignment ambiguities for the best-region composite, support-count changes for consensus-type products."""
    root = Path(run_dir)
    _, valid_rel, transition_rels = product_files(root, product)
    valid = read_png(root / valid_rel) > 0
    transitions = [read_png(root / rel) > 0 for rel in transition_rels if (root / rel).is_file()]
    used = [rel for rel in transition_rels if (root / rel).is_file()]
    if product == "best_region" and (root / "maps/local_alignment_status.png").is_file():
        transitions.append(np.isin(read_png(root / "maps/local_alignment_status.png"), (3, 4)))  # contradiction/ambiguous
        used.append("maps/local_alignment_status.png codes 3,4")
    return valid, transitions, used


def view_inputs(run_dir: str | Path, product: str, params: ViewParams) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Parent image, validity, suppression weights and the mask policy for one product (shared by GUI preview and
    create_view, so the GUI contains no enhancement logic)."""
    root = Path(run_dir)
    image_rel, valid_rel, _ = product_files(root, product)
    image = read_png(root / image_rel)
    valid, transitions, used = product_transitions(root, product)
    distance = int(math.ceil(3 * float(params.unsharp["sigma"]))) if params.unsharp else 0
    weights = suppression_weights(valid, transitions, distance) if params.unsharp else np.ones(valid.shape, np.float32)
    policy = {"invalid": valid_rel, "transitions": used, "suppression_distance_px": distance,
              "ramp": "linear from 0 at a transition or invalid pixel to 1 at the suppression distance"}
    return image, valid, weights, policy


def create_view(run_dir: str | Path, product: str, params: ViewParams) -> dict:
    """Write views/<id>.png and views/<id>.json for one product of a published package. Never modifies a parent."""
    runtime.configure()
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status", {}).get("source_verification") != "passed":
        raise EnhanceError("views are created only from packages whose source verification passed")
    params.validate()
    image_rel = product_files(root, product)[0]
    parent_sha = file_sha256(root / image_rel)
    image, valid, weights, policy = view_inputs(root, product, params)
    out, stats = render_view(image, valid, weights, params)
    vid = params.view_id(product)
    png_rel, json_rel = f"views/{vid}.png", f"views/{vid}.json"
    png_bytes = encode_png(out)
    record = {
        "schema": "iris.view.v1", "view_id": vid, "class": VIEW_CLASS,
        "label": "Processed viewing aid",
        "parent": {"product": product, "path": image_rel, "sha256": parent_sha},
        "parameters": params.canonical(), "operation_order": [op for op in ORDER if op in stats["operations_applied"]],
        "mask_policy": policy, "statistics": stats, "app_version": __version__, "algorithm_id": ALGORITHM_ID,
        **({"local_contrast": LOCAL_CONTRAST} if params.clahe is not None else {}),
        "output": {"path": png_rel, "sha256": hashlib.sha256(png_bytes).hexdigest()},
    }
    atomic_write_bytes(root / png_rel, png_bytes)
    atomic_write_bytes(root / json_rel, json.dumps(record, indent=1).encode("utf-8"))
    if file_sha256(root / image_rel) != parent_sha:  # I07: belt and braces
        raise EnhanceError("parent image changed while creating a view")
    return record
