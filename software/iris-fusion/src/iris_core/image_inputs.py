"""Pinned direct PNG collections (r3 §21.4aa); no video encoding or sample transforms."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .decoders import DecodedFrame, StreamInfo, UnsupportedInputError, canonical_gray_from_bgr
from .hashing import file_sha256


def ordered_images(paths) -> tuple[Path, ...]:
    def key(p):
        chunks = tuple((1, int(s)) if s.isdigit() else (0, s.casefold()) for s in re.split(r"(\d+)", p.name))
        return chunks, p.name, str(p).casefold(), str(p)
    resolved = [Path(p).resolve() for p in paths]
    if not 1 <= len(resolved) < 10000 or len(set(resolved)) != len(resolved):
        raise ValueError("Select 1–9999 distinct PNG files.")
    return tuple(sorted(resolved, key=key))


def collection_digest(files: list[dict]) -> str:
    identity = [{k: f[k] for k in ("ordinal", "filename", "sha256", "size")} for f in files]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_image_input(inp: dict) -> dict:
    from .archive_paths import relative_path

    if set(inp) != {"kind", "filename", "sha256", "size", "original_embedded", "files", "ordering"}:
        raise ValueError("Invalid image-set input fields")
    if (inp["kind"] != "image_set" or inp["original_embedded"] is not True
            or inp["ordering"] != "natural_filename_then_absolute_path_v1"
            or not isinstance(inp["files"], list) or not 1 <= len(inp["files"]) < 10000):
        raise ValueError("Invalid image-set identity/order")
    for ordinal, f in enumerate(inp["files"]):
        if set(f) != {"ordinal", "filename", "sha256", "size", "embedded_relpath"}:
            raise ValueError("Invalid image source fields")
        if (type(f["ordinal"]) is not int or f["ordinal"] != ordinal or type(f["size"]) is not int or f["size"] < 1
                or not isinstance(f["sha256"], str) or re.fullmatch("[0-9a-f]{64}", f["sha256"]) is None
                or not isinstance(f["filename"], str) or "/" in f["filename"] or "\\" in f["filename"]
                or not f["filename"].lower().endswith(".png")):
            raise ValueError("Invalid image source identity")
        relative_path(f["embedded_relpath"])
        if f["embedded_relpath"] not in {f"sources/{ordinal:04d}.png",
                                         f"sources/images/{ordinal:06d}/{f['filename']}"}:
            raise ValueError("Invalid image source path")
    if (inp["sha256"] != collection_digest(inp["files"]) or type(inp["size"]) is not int
            or inp["size"] != sum(f["size"] for f in inp["files"]) or inp["filename"] != f"{len(inp['files'])} PNG images"):
        raise ValueError("Image collection digest/size/name mismatch")
    return inp


def png_gray(data: bytes, name: str = "PNG") -> tuple[np.ndarray, int]:
    def fail(message):
        raise UnsupportedInputError("unsupported_png", f"{name}: {message}")
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        fail("not a PNG file")
    pos, dimensions, ended = 8, None, False
    while pos + 12 <= len(data):
        n = int.from_bytes(data[pos:pos + 4], "big")
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + n]
        if pos + 12 + n > len(data) or zlib.crc32(tag + payload) != int.from_bytes(data[pos + 8 + n:pos + 12 + n], "big"):
            fail("truncated or corrupt PNG chunk")
        if pos == 8 and tag != b"IHDR":
            fail("missing PNG header")
        if tag == b"IHDR":
            if n != 13 or dimensions is not None:
                fail("invalid PNG header")
            w, h, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if depth != 8 or color not in (0, 2):
                fail("only 8-bit grayscale or RGB PNGs without transparency are supported")
            if not 0 < w * h <= 16_000_000 or compression or filtering or interlace not in (0, 1):
                fail("unsupported PNG dimensions or encoding")
            dimensions = (h, w)
        if tag in (b"tRNS", b"acTL"):
            fail("transparency and animated PNGs are not supported")
        pos += n + 12
        if tag == b"IEND":
            if n != 0:
                fail("invalid PNG end chunk")
            ended = True
            break
    if not ended or pos != len(data) or dimensions is None:
        fail("incomplete PNG or trailing data")
    raster = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raster is None or raster.dtype != np.uint8 or raster.shape[:2] != dimensions:
        fail("invalid PNG raster")
    if raster.ndim == 3:
        return canonical_gray_from_bgr(raster)
    if raster.ndim != 2:
        fail("unsupported channel layout")
    gray = np.ascontiguousarray(raster)
    gray.flags.writeable = False
    return gray, 0


@dataclass(frozen=True)
class ImageSource:
    path: Path
    ordinal: int
    sha256: str
    size: int

    def record(self) -> dict:
        return {"ordinal": self.ordinal, "filename": self.path.name, "sha256": self.sha256, "size": self.size,
                "embedded_relpath": f"sources/{self.ordinal:04d}.png"}


@dataclass(frozen=True)
class PinnedImages:
    sources: tuple[ImageSource, ...]

    @classmethod
    def pin(cls, paths, cancel_check=None) -> PinnedImages:
        sources = []
        for ordinal, path in enumerate(ordered_images(paths)):
            if cancel_check:
                cancel_check()
            if not path.is_file():
                raise UnsupportedInputError("not_found", f"Image is missing: {path}")
            if path.suffix.lower() != ".png":
                raise UnsupportedInputError("unsupported_png", f"Select PNG files only: {path.name}")
            sources.append(ImageSource(path, ordinal, file_sha256(path, cancel_check), path.stat().st_size))
        result = cls(tuple(sources))
        validate_image_input(result.manifest())
        result.check(cancel_check)
        return result

    @property
    def sha256(self):
        return collection_digest([s.record() for s in self.sources])

    @property
    def size(self):
        return sum(s.size for s in self.sources)

    def check(self, cancel_check=None):
        for s in self.sources:
            if not s.path.is_file() or s.path.stat().st_size != s.size or file_sha256(s.path, cancel_check) != s.sha256:
                raise UnsupportedInputError("input_changed", f"Image changed or disappeared during the run: {s.path}")

    def manifest(self):
        return {"kind": "image_set", "filename": f"{len(self.sources)} PNG images", "sha256": self.sha256,
                "size": self.size, "original_embedded": True, "files": [s.record() for s in self.sources],
                "ordering": "natural_filename_then_absolute_path_v1"}


class ImageSetDecoder:
    def __init__(self, source: PinnedImages):
        self.source = source
        self.info = None

    def read(self, s):
        try:
            data = s.path.read_bytes()
        except OSError as exc:
            raise UnsupportedInputError("input_changed", f"Cannot read image {s.path}: {exc}") from exc
        if len(data) != s.size or hashlib.sha256(data).hexdigest() != s.sha256:
            raise UnsupportedInputError("input_changed", f"Image changed during the run: {s.path}")
        return png_gray(data, s.path.name)

    def __enter__(self):
        gray, _ = self.read(self.source.sources[0])
        self.info = StreamInfo("png_collection", cv2.__version__, gray.shape[1], gray.shape[0], len(self.source.sources),
                               None, None, None, None, None)
        return self

    def __exit__(self, *args):
        pass

    def frames(self, cancel_check=None, wanted=None):
        for s in self.source.sources:
            if cancel_check:
                cancel_check()
            if wanted is not None and s.ordinal not in wanted:
                continue
            gray, spread = self.read(s)
            if gray.shape != (self.info.height, self.info.width):
                raise UnsupportedInputError("incompatible_dimensions", f"{s.path.name}: all selected PNGs must have the same dimensions; "
                                            f"expected {self.info.width}x{self.info.height}, got {gray.shape[1]}x{gray.shape[0]}")
            yield DecodedFrame(s.ordinal, gray, None, "image_order", spread)
