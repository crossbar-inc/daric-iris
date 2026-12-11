"""Lossless image I/O that is safe for Unicode paths and carries no colour-management chunks (r3 §13.2, §15.4).

``cv2.imread``/``cv2.imwrite`` take narrow-character paths on Windows, so all file access goes through Python and
OpenCV only encodes/decodes bytes. Written PNGs contain only IHDR/IDAT/IEND chunks, so browsers and viewers have no
gamma or ICC information to colour-manage.
"""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_FORBIDDEN_CHUNKS = {b"gAMA", b"iCCP", b"sRGB", b"cHRM", b"sBIT"}


# zlib level of every PNG IRIS writes. Level 1 encodes a 4K frame about 3x faster than level 6, for files about 6 %
# larger (IRIS-039 P2.3, [r3-D7]). The pixels, and so every raster hash, do not depend on it (r3 §13.2).
PNG_COMPRESSION = 1


def encode_png(array: np.ndarray, compression: int = PNG_COMPRESSION) -> bytes:
    if array.dtype not in (np.uint8, np.uint16) or array.ndim != 2:
        raise ValueError(f"encode_png supports single-channel uint8/uint16 rasters, got {array.dtype} {array.shape}")
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(array), [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:
        raise OSError("PNG encoding failed")
    data = buf.tobytes()
    bad = set(png_chunk_types(data)) & _FORBIDDEN_CHUNKS
    if bad:
        raise OSError(f"encoder produced colour-management chunks {sorted(c.decode() for c in bad)}")
    return data


def decode_png(data: bytes) -> np.ndarray:
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("not a PNG file")
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("PNG decoding failed")
    if arr.ndim != 2:
        raise ValueError(f"expected a single-channel PNG, got shape {arr.shape}")
    return arr


def png_chunk_types(data: bytes) -> list[bytes]:
    """List chunk types with CRC validation (used by tests and the verifier)."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("not a PNG file")
    pos, types = 8, []
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        if zlib.crc32(ctype + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"PNG chunk {ctype!r} has a bad CRC")
        types.append(ctype)
        pos += 12 + length
        if ctype == b"IEND":
            break
    return types


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write via a temporary file in the same directory and replace atomically (r3 §13.5)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_png(path: str | Path, array: np.ndarray) -> bytes:
    data = encode_png(array)
    atomic_write_bytes(path, data)
    return data


def read_png(path: str | Path) -> np.ndarray:
    return decode_png(Path(path).read_bytes())
