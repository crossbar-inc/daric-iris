"""Decoder backends and the canonical sample contract (r3 §5.1, §7.1, §7.2).

The shipped backend is OpenCV ``VideoCapture`` (FFmpeg bundled with opencv-python-headless, LGPL 2.1+). The PyAV
backend exists only for tests: it cross-checks canonical rasters and records richer metadata, and it must never be
bundled because the PyPI wheel contains GPL encoders (audit AUD-07).

Canonical sample: decoded frame converted to BGR24 by the decoder, then ``cv2.cvtColor(..., COLOR_BGR2GRAY)``.
Audit EXP-01 showed this is bit-identical between the two backends and the historical archive on the reference movie.
"""

from __future__ import annotations

import dataclasses
import struct
from collections.abc import Callable, Container, Iterator
from pathlib import Path

import cv2
import numpy as np

from .models import CANONICAL_CONVERSION_ID

DEFAULT_ALLOWED_PIXEL_FORMATS = ("I420", "J420", "Y800", "GRAY", "NV12", "Y42B", "444P")
DEFAULT_ALLOWED_CODECS = ("h264", "hevc")  # codecs exercised with the shipped decoder (r3 §2.1)


class UnsupportedInputError(Exception):
    """The input cannot be decoded under the input contract. ``code`` is a stable machine-readable reason."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclasses.dataclass(frozen=True)
class StreamInfo:
    backend: str
    backend_version: str
    width: int
    height: int
    reported_frame_count: int | None
    codec_pixel_format: str | None
    orientation_meta_deg: float | None
    hardware_acceleration: int | None
    container_duration_ms: float | None
    nominal_fps: float | None
    conversion_id: str = CANONICAL_CONVERSION_ID
    codec: str | None = None  # the decoder's codec tag (OpenCV CAP_PROP_FOURCC), e.g. 'h264'


@dataclasses.dataclass(frozen=True)
class DecodedFrame:
    ordinal: int
    gray: np.ndarray  # uint8 (H, W), C-contiguous, read-only
    time_ms: float | None
    timestamp_source: str
    max_channel_spread: int  # max |B-G|,|G-R|,|B-R| on a 1/16 sample grid; 0 suggests neutral chroma (diagnostic)
    pts: int | None = None
    time_base: tuple[int, int] | None = None
    picture_type: str | None = None


def fourcc_to_str(value: float) -> str | None:
    v = int(value)
    if v <= 0:
        return None
    chars = [(v >> (8 * i)) & 0xFF for i in range(4)]
    return "".join(chr(c) if 32 <= c < 127 else f"\\x{c:02x}" for c in chars)


def canonical_gray_from_bgr(bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """The single canonical conversion (r3 §7.1). Returns a read-only gray raster and the BGR channel spread."""
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise UnsupportedInputError("unexpected_decoder_output", f"expected uint8 HxWx3 BGR, got {bgr.dtype} {bgr.shape}")
    gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    # Neutral-chroma diagnostic only (never used for samples). Sampled on a 1/16 grid: a full-raster reduction over the
    # interleaved channel axis cost ~620 ms per 4K frame, ten times the decode itself.
    sub = bgr[::4, ::4].astype(np.int16)
    spread = int(max(np.abs(sub[..., 0] - sub[..., 1]).max(), np.abs(sub[..., 1] - sub[..., 2]).max(),
                     np.abs(sub[..., 0] - sub[..., 2]).max()))
    gray.flags.writeable = False
    return gray, spread


def mp4_duration_ms(path: str | Path) -> float | None:
    """Read movie duration from an ISO-BMFF ``moov/mvhd`` box with bounded parsing; None if unavailable."""
    try:
        size_total = Path(path).stat().st_size
        with open(path, "rb") as f:
            pos = 0
            while pos + 8 <= size_total:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                size, btype = struct.unpack(">I4s", hdr)
                header = 8
                if size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        return None
                    size = struct.unpack(">Q", ext)[0]
                    header = 16
                elif size == 0:
                    size = size_total - pos
                if size < header or pos + size > size_total:
                    return None
                if btype == b"moov":
                    return _mvhd_in(f, pos + header, pos + size)
                pos += size
    except OSError:
        return None
    return None


def _mvhd_in(f, start: int, end: int) -> float | None:
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, btype = struct.unpack(">I4s", f.read(8))
        if size < 8 or pos + size > end:
            return None
        if btype == b"mvhd":
            version = f.read(4)[0]
            if version == 1:
                f.read(16)
                timescale, duration = struct.unpack(">IQ", f.read(12))
            else:
                f.read(8)
                timescale, duration = struct.unpack(">II", f.read(8))
            if timescale == 0:
                return None
            return 1000.0 * duration / timescale
        pos += size
    return None


class OpenCVDecoder:
    """Shipped decoder backend with the mandatory guards of r3 §7.1 (audit EXP-11)."""

    name = "opencv_ffmpeg"
    timestamp_source = "opencv_pos_msec"

    def __init__(self, path: str | Path, allowed_pixel_formats: tuple[str, ...] = DEFAULT_ALLOWED_PIXEL_FORMATS,
                 allowed_codecs: tuple[str, ...] = DEFAULT_ALLOWED_CODECS):
        self.path = str(path)
        self.allowed = tuple(allowed_pixel_formats)
        self.allowed_codecs = tuple(c.lower() for c in allowed_codecs)
        self._cap: cv2.VideoCapture | None = None
        self.info: StreamInfo | None = None

    def open(self) -> StreamInfo:
        if not Path(self.path).is_file():
            raise UnsupportedInputError("not_found", f"input file does not exist: {self.path}")
        cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
        if not cap.isOpened():
            raise UnsupportedInputError("open_failed", "the video could not be opened by the bundled decoder")
        hw = cap.get(cv2.CAP_PROP_HW_ACCELERATION)
        if int(hw) != int(cv2.VIDEO_ACCELERATION_NONE):
            cap.release()
            raise UnsupportedInputError("decoder_guard", f"hardware acceleration read back as {hw}, expected NONE")
        # Rejected as an open-time parameter (EXP-11); must be set after opening and read back.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if int(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)) != 0:
            cap.release()
            raise UnsupportedInputError("decoder_guard", "automatic orientation could not be disabled")
        fmt = fourcc_to_str(cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT))
        if fmt not in self.allowed:
            cap.release()
            raise UnsupportedInputError(
                "unsupported_pixel_format",
                f"codec pixel format {fmt!r} is not an allow-listed 8-bit format {self.allowed}; "
                "high-bit-depth or unknown formats are not silently converted",
            )
        codec = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)).strip()
        if codec.lower() not in self.allowed_codecs:
            cap.release()
            raise UnsupportedInputError(
                "unsupported_codec",
                f"codec {codec!r} has not been exercised with this build's decoder (exercised: {', '.join(self.allowed_codecs)}); "
                "a file extension is not a supported-codec guarantee, so other codecs are refused rather than assumed to decode "
                "correctly",
            )
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._cap = cap
        self.info = StreamInfo(
            backend=self.name,
            backend_version=f"opencv-{cv2.__version__}",
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            reported_frame_count=reported if reported > 0 else None,
            codec_pixel_format=fmt,
            orientation_meta_deg=float(cap.get(cv2.CAP_PROP_ORIENTATION_META)),
            hardware_acceleration=int(hw),
            container_duration_ms=mp4_duration_ms(self.path),
            nominal_fps=float(fps) if fps > 0 else None,
            codec=codec,
        )
        return self.info

    def frames(self, cancel_check: Callable[[], None] | None = None,
               wanted: Container[int] | None = None) -> Iterator[DecodedFrame]:
        """Decoded frames in decode order. With ``wanted``, other frames are decoded (``grab``) but neither converted
        nor yielded: ordinals stay decode-order positions (``read`` is ``grab`` + ``retrieve``), and the 4K colour
        conversion, which costs about as much as decoding, is spent only on frames that are used."""
        if self._cap is None:
            raise RuntimeError("open() must be called first")
        ordinal = 0
        while True:
            if cancel_check is not None:
                cancel_check()
            if wanted is not None and ordinal not in wanted:
                if not self._cap.grab():
                    return
                ordinal += 1
                continue
            ok, bgr = self._cap.read()
            if not ok:
                return
            gray, spread = canonical_gray_from_bgr(bgr)
            if self.info and (gray.shape[1], gray.shape[0]) != (self.info.width, self.info.height):
                raise UnsupportedInputError("dimension_change", f"frame {ordinal} has shape {gray.shape}")
            yield DecodedFrame(ordinal, gray, float(self._cap.get(cv2.CAP_PROP_POS_MSEC)), self.timestamp_source, spread)
            ordinal += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> OpenCVDecoder:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# FFmpeg AVPictureType values (PyAV 19 exposes them as plain ints).
_PICTURE_TYPES = {1: "I", 2: "P", 3: "B", 4: "S", 5: "SI", 6: "SP", 7: "BI"}


class PyAVDecoder:
    """TEST-ONLY backend (never bundled). Same canonical conversion; richer metadata for cross-checks."""

    name = "pyav_test"
    timestamp_source = "pyav_pts"

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._container = None
        self.info: StreamInfo | None = None

    def open(self) -> StreamInfo:
        import av  # noqa: PLC0415 - imported lazily so the product never needs it

        self._container = av.open(self.path)
        s = self._container.streams.video[0]
        cc = s.codec_context
        self.info = StreamInfo(
            backend=self.name,
            backend_version=f"pyav-{av.__version__}",
            width=cc.width,
            height=cc.height,
            reported_frame_count=s.frames or None,
            codec_pixel_format=cc.pix_fmt,
            orientation_meta_deg=None,
            hardware_acceleration=0,
            container_duration_ms=self._container.duration / 1000.0 if self._container.duration else None,
            nominal_fps=float(s.average_rate) if s.average_rate else None,
        )
        return self.info

    def frames(self, cancel_check: Callable[[], None] | None = None,
               wanted: Container[int] | None = None) -> Iterator[DecodedFrame]:
        s = self._container.streams.video[0]
        for ordinal, fr in enumerate(self._container.decode(s)):
            if cancel_check is not None:
                cancel_check()
            if wanted is not None and ordinal not in wanted:
                continue
            gray, spread = canonical_gray_from_bgr(fr.to_ndarray(format="bgr24"))
            tb = (fr.time_base.numerator, fr.time_base.denominator) if fr.time_base else None
            yield DecodedFrame(ordinal, gray, fr.time * 1000.0 if fr.time is not None else None, self.timestamp_source, spread,
                               pts=fr.pts, time_base=tb, picture_type=_PICTURE_TYPES.get(int(fr.pict_type)))

    def discard_packet_count(self) -> int:
        import av  # noqa: PLC0415

        with av.open(self.path) as c:
            return sum(1 for p in c.demux(c.streams.video[0]) if p.size and getattr(p, "is_discard", False))

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
            self._container = None

    def __enter__(self) -> PyAVDecoder:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_decoder(path: str | Path, backend: str = "opencv_ffmpeg",
                 allowed_pixel_formats: tuple[str, ...] = DEFAULT_ALLOWED_PIXEL_FORMATS,
                 allowed_codecs: tuple[str, ...] = DEFAULT_ALLOWED_CODECS):
    if backend == "opencv_ffmpeg":
        return OpenCVDecoder(path, allowed_pixel_formats, allowed_codecs)
    if backend == "pyav_test":
        return PyAVDecoder(path)
    raise ValueError(f"unknown decoder backend {backend!r}")
