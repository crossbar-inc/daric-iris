"""Display-only PNG grouping and bounded thumbnails; never changes input ordinals."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .decoders import UnsupportedInputError
from .image_inputs import ImageSetDecoder, PinnedImages, ordered_images


@dataclass(frozen=True)
class GalleryImage:
    path: Path
    ordinal: int
    cr: int | None
    level: int | None


@dataclass(frozen=True)
class Gallery:
    images: tuple[GalleryImage, ...]
    ignored: tuple[Path, ...]
    cr_values: tuple[int, ...]
    # Each slot aligns the same level/occurrence across every CR, including missing captures.
    slots: tuple[tuple[int, int], ...]
    cells: tuple[tuple[GalleryImage | None, ...], ...]
    ungrouped: tuple[GalleryImage, ...]


def image_gallery(paths) -> Gallery:
    images, ignored = [], []
    for ordinal, path in enumerate(ordered_images(paths)):
        tokens = re.split(r"[_\W]+", path.stem.casefold())
        if "dark" in tokens:
            ignored.append(path)
            continue
        cr = [int(t[2:]) for t in tokens if re.fullmatch(r"cr[0-9]+", t)]
        level = [int(t[1:]) for t in tokens if re.fullmatch(r"l[0-9]+", t)]
        images.append(GalleryImage(path, ordinal, cr[0] if len(cr) == 1 else None,
                                   level[0] if len(level) == 1 else None))
    grouped: dict[tuple[int, int], list[GalleryImage]] = {}
    ungrouped = []
    for item in images:
        if item.cr is None or item.level is None:
            ungrouped.append(item)
        else:
            grouped.setdefault((item.cr, item.level), []).append(item)
    cr_values = tuple(sorted({cr for cr, _ in grouped}))
    slots = tuple((level, occurrence) for level in sorted({level for _, level in grouped})
                  for occurrence in range(max(len(items) for (_, lev), items in grouped.items() if lev == level)))
    cells = tuple(tuple(grouped[(cr, level)][occurrence] if occurrence < len(grouped.get((cr, level), ())) else None
                        for level, occurrence in slots) for cr in cr_values)
    return Gallery(tuple(images), tuple(ignored), cr_values, slots, cells, tuple(ungrouped))


def read_gallery_image(path: Path, expected_sha256: str | None = None) -> tuple[np.ndarray, str, int]:
    """Use the same strict canonical decoder as fusion, pinning bytes before decoding."""
    pinned = PinnedImages.pin([path])
    source = pinned.sources[0]
    if expected_sha256 is not None and source.sha256 != expected_sha256:
        raise UnsupportedInputError("input_changed", "This PNG changed after its preview loaded. Reselect the images to refresh.")
    gray, _ = ImageSetDecoder(pinned).read(source)
    return gray, source.sha256, source.size


def thumbnail(gray: np.ndarray, max_edge: int = 1024) -> np.ndarray:
    """Downsample for display only. Full-resolution expansion decodes the original again."""
    h, w = gray.shape
    scale = min(1., max_edge / max(h, w))
    return cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
