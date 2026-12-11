"""Translation estimation (r3 §9.3–§9.5; audit AUD-02/03/04/05; IRIS-011).

Convention: an estimate ``t = (tx, ty)`` maps reference coordinates to source coordinates,
``source(x + t) ~= reference(x)``. This matches ``cv2.phaseCorrelate(ref, src)`` and ECC with template=ref (audit
EXP-04 sign tests).

Ensemble (r3 §9.3):
  E1  band-limited phase correlation (0.01–0.25 cycles/px) of DoG(1,4) at native resolution: the applied estimate.
  E2  the same on 2x2 area-averaged images, which average out fixed 2-px sensor patterns: cross-check.
  E3  ECC translation on DoG(2,8), initialised at E1: diagnostic second opinion, never applied.
  E4  median of reliable fitting-anchor shifts: added by validation (see validation.py).
  E0  unrestricted full-band phase correlation: fixed-pattern-lock detector only, never applied.
Forward/reverse phase correlation is NOT a check: it is exactly antisymmetric (audit AUD-04).
"""

from __future__ import annotations

import dataclasses
import math
import threading

import cv2
import iris_native
import numpy as np

from .analysis import dog, half_area, to_float
from .models import round_half_away_from_zero

LATTICE_OFFSETS = {(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (2, -2), (-2, 2), (-2, -2)}
_mask_cache: dict[tuple[int, int, float, float], np.ndarray] = {}
_win_cache: dict[tuple[int, int], np.ndarray] = {}


@dataclasses.dataclass(frozen=True)
class PCResult:
    shift: tuple[float, float]
    peak: float
    ambiguity_ratio: float           # distinct-maxima rule (r3 §9.4)
    second_offset: tuple[int, int] | None
    lattice_maxima: int              # distinct maxima at even-lattice offsets with ratio >= 0.5
    snr: float = 0.0                 # peak / robust spread of the surface outside the peak lobe
    edge_fraction: float = 0.0       # |integer peak offset| / half window (near 1 = peak at the window edge)


def dog_band(s1: float, s2: float, rel_gain: float = 0.15, cap: tuple[float, float] = (0.004, 0.25)) -> tuple[float, float]:
    """Frequency band (cycles/px) where DoG(s1, s2) keeps >= ``rel_gain`` of its peak gain, clipped to ``cap``.

    Whitened phase correlation gives every admitted bin unit weight. Bins that the DoG prefilter suppressed carry
    only noise phase, and admitting them dilutes the true peak: DoG(4,16) with a 0.01-0.25 mask failed a clean 3 px
    synthetic shift. The upper cap of 0.25 keeps the fixed-pattern protection (audit AUD-02)."""
    f = np.linspace(0.0, 0.5, 5001)
    gain = np.exp(-2 * (np.pi * s1 * f) ** 2) - np.exp(-2 * (np.pi * s2 * f) ** 2)
    keep = f[gain >= rel_gain * gain.max()]
    return float(max(cap[0], keep.min())), float(min(cap[1], keep.max()))


def matched_band(cap: tuple[float, float], s1: float, s2: float) -> tuple[float, float]:
    """Configured outer band ``cap`` intersected with the DoG's matched band (r3 §9.3)."""
    lo, hi = dog_band(s1, s2)
    lo, hi = max(lo, cap[0]), min(hi, cap[1])
    if lo >= hi:
        raise ValueError(f"empty band for DoG({s1},{s2}) within {cap}")
    return lo, hi


def _band_mask(h: int, w: int, lo: float, hi: float) -> np.ndarray:
    key = (h, w, lo, hi)
    m = _mask_cache.get(key)
    if m is None:
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.fftfreq(w)[None, :]
        fr = np.sqrt(fx * fx + fy * fy)
        m = ((fr >= lo) & (fr <= hi)).astype(np.float32)
        _mask_cache[key] = m
    return m


def _hann(h: int, w: int) -> np.ndarray:
    win = _win_cache.get((h, w))
    if win is None:
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        _win_cache[(h, w)] = win
    return win


def _pc(t) -> PCResult:
    tx, ty, peak, ratio, second, lattice, snr, edge = t
    return PCResult((float(tx), float(ty)), float(peak), float(ratio), None if second is None else (int(second[0]), int(second[1])),
                    int(lattice), float(snr), float(edge))


def _peak_analysis(r: np.ndarray) -> PCResult:
    """Peak analysis of an fftshifted correlation surface (r3 §9.4): sub-pixel peak, distinct-maxima ambiguity, lattice
    maxima, peak SNR and edge fraction. Native since IRIS-039 (``iris_native``); the Python it replaced is the tests'
    oracle (tests/unit/python_oracle.py)."""
    return _pc(iris_native.peak_surface(np.ascontiguousarray(r, dtype=np.float32)))


def phase_correlate(a: np.ndarray, b: np.ndarray, band: tuple[float, float] | None = (0.01, 0.25),
                    window: bool = True, full_band: bool = False) -> tuple[PCResult, PCResult | None]:
    """Phase correlation of equally sized float images. Returns (band-limited result, full-band result or None).

    The full-band result (lock detection, E0) reuses the same spectra and is only computed when requested."""
    if a.shape != b.shape:
        raise ValueError("phase correlation needs equally sized images")
    return _correlate_spectra(_spectrum(a, window), _spectrum(b, window), band, full_band)


def _spectrum(a: np.ndarray, window: bool = True) -> np.ndarray:
    """Mean-removed, optionally Hann-windowed DFT (complex output) of one phase-correlation input."""
    h, w = a.shape
    a = a.astype(np.float32, copy=False)
    a = a - np.float32(a.mean())
    if window:
        a = a * _hann(h, w)
    return cv2.dft(a, flags=cv2.DFT_COMPLEX_OUTPUT)


def _correlate_spectra(fa: np.ndarray, fb: np.ndarray, band: tuple[float, float] | None,
                       full_band: bool) -> tuple[PCResult, PCResult | None]:
    """Whitened cross-power of two spectra from ``_spectrum`` (a = reference, b = source) and its peak analysis.

    The whitening (each value over its magnitude plus 1e-12, then times the band) and the peak analyses are native since
    IRIS-039. With a band and ``full_band``, the band-limited and the unmasked spectra are packed into one complex
    inverse DFT: both are Hermitian, so its real and imaginary parts are the two real surfaces (E1 and E0)."""
    h, w = fa.shape[:2]
    cross = cv2.mulSpectrums(fb, fa, 0, conjB=True)  # Fb * conj(Fa): peak at the reference->source offset
    both = band is not None and full_band
    iris_native.whiten(cross, None if band is None else _band_mask(h, w, band[0], band[1]), both)
    surf = cv2.idft(cross, flags=cv2.DFT_SCALE)
    del cross
    res = [_pc(t) for t in iris_native.peak_inverse(surf, 2 if both else 1)]
    return res[0], (res[1] if both else None)


def optimal_size(n: int) -> int:
    m = n
    while m > 16 and cv2.getOptimalDFTSize(m) != m:
        m -= 1
    return m


def overlap_crops(ref: np.ndarray, src: np.ndarray, c: tuple[int, int], margin: int, max_size: int):
    """Equally sized crops (ref_crop, src_crop) such that src_crop is ref_crop shifted by the integer offset c."""
    h, w = ref.shape
    hs, ws = src.shape
    cx, cy = c
    x0, y0 = max(margin, -cx + margin), max(margin, -cy + margin)
    x1, y1 = min(w - margin, ws - cx - margin), min(h - margin, hs - cy - margin)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    cw, ch = optimal_size(min(x1 - x0, max_size)), optimal_size(min(y1 - y0, max_size))
    ox, oy = x0 + (x1 - x0 - cw) // 2, y0 + (y1 - y0 - ch) // 2
    return (ref[oy:oy + ch, ox:ox + cw], src[oy + cy:oy + cy + ch, ox + cx:ox + cx + cw], (ox, oy, cw, ch))


@dataclasses.dataclass
class TranslationEstimate:
    coarse: tuple[int, int]
    e0: tuple[float, float] | None
    e1: tuple[float, float] | None
    e2: tuple[float, float] | None
    e3: tuple[float, float] | None
    e4: tuple[float, float] | None = None
    peak_e1: float = 0.0
    ambiguity_e1: float = 1.0
    snr_e1: float = 0.0
    lattice_e0: int = 0
    lattice_e1: int = 0
    window: tuple[int, int, int, int] | None = None
    reasons: list[str] = dataclasses.field(default_factory=list)

    @property
    def applied(self) -> tuple[int, int] | None:
        if self.e1 is None:
            return None
        return round_half_away_from_zero(self.e1[0]), round_half_away_from_zero(self.e1[1])

    def members(self) -> dict[str, tuple[float, float]]:
        return {k: v for k, v in (("E1", self.e1), ("E2", self.e2), ("E3", self.e3), ("E4", self.e4)) if v is not None}

    @property
    def disagreement(self) -> float:
        m = list(self.members().values())
        if len(m) < 2:
            return math.nan
        return max(math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(m) for b in m[i + 1:])

    @property
    def integer_ambiguous(self) -> bool:
        m = list(self.members().values())
        return len({round_half_away_from_zero(v[0]) for v in m}) > 1 or len({round_half_away_from_zero(v[1]) for v in m}) > 1

    @property
    def fixed_pattern_suspected(self) -> bool:
        if self.e0 is None or self.e1 is None:
            return False
        locked = math.hypot(*self.e0) < 0.1 and math.hypot(self.e0[0] - self.e1[0], self.e0[1] - self.e1[1]) > 0.3
        return bool(locked or self.lattice_e0 >= 3)

    def ensemble_json(self) -> dict[str, list[float] | None]:
        r = lambda v: None if v is None else [round(v[0], 4), round(v[1], 4)]  # noqa: E731
        return {"E0_fullband_lock_check": r(self.e0), "E1_native_bandlimited_pc": r(self.e1), "E2_proxy2x2_pc": r(self.e2),
                "E3_ecc_dog2_8_diagnostic": r(self.e3), "E4_fitting_anchor_median": r(self.e4)}


def coarse_shift(ref_proxy, src_proxy, band=(0.01, 0.25)) -> tuple[tuple[float, float], PCResult]:
    """Proxy-scale estimate mapped to native px with the proxies' actual scale factors."""
    return coarse_shift_from_spectra(ref_proxy, proxy_spectrum(ref_proxy), proxy_spectrum(src_proxy), band)


def proxy_spectrum(proxy) -> np.ndarray:
    """The phase-correlation spectrum of a proxy's DoG(1, 4): computed once per proxy and reused by every coarse shift
    it takes part in (IRIS-037 P1.4); the band only enters the correlation."""
    return _spectrum(dog(proxy.image, 1.0, 4.0))


def coarse_shift_from_spectra(ref_proxy, fa: np.ndarray, fb: np.ndarray,
                              band=(0.01, 0.25)) -> tuple[tuple[float, float], PCResult]:
    """``coarse_shift`` from the two proxies' ``proxy_spectrum``: the same result."""
    if fa.shape != fb.shape:
        raise ValueError("proxies must have equal shapes")
    res, _ = _correlate_spectra(fa, fb, matched_band(band, 1.0, 4.0), False)
    return (res.shift[0] * ref_proxy.scale_x, res.shift[1] * ref_proxy.scale_y), res


class ReferenceCache:
    """Reference-side preprocessing shared by estimates that use one reference raster (reference trials: every
    candidate against the same finalist). Exact: the same operations on the same data, computed once per crop window
    and band-pass. Thread-safe; the first caller computes while the others wait."""

    def __init__(self, ref: np.ndarray):
        self.ref = ref
        self._items: dict[tuple, tuple] = {}
        self._lock = threading.Lock()

    def get(self, key: tuple, compute) -> tuple:
        with self._lock:
            if key not in self._items:
                self._items[key] = compute()
            return self._items[key]


class SpectraCache:
    """Spectrum sets shared by every estimate of one run's reference trials (IRIS-037 P1.1): one set per frame, crop
    window and band-pass, computed once by the first estimate that needs it, on whichever side. Exact: the same
    operations on the same data (every estimate starts from a zero coarse offset, so a frame's window is the same in
    every pair). A request without the half-resolution part is served by a full set. Sets are kept while they fit
    ``max_bytes``; beyond it a set is computed for its estimate alone, as without the cache. Thread-safe: one thread
    computes a set while the others that need it wait."""

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.computed = self.reused = 0
        self._items: dict[tuple, tuple[tuple, bool]] = {}  # key -> (set, has the half-resolution part)
        self._pending: dict[tuple, threading.Event] = {}
        self._lock = threading.Lock()

    def side(self, frame_id, crop: np.ndarray, window: tuple, sigmas: tuple[float, float], half: bool) -> tuple:
        key = (frame_id, tuple(window), tuple(sigmas))
        while True:
            with self._lock:
                held = self._items.get(key)
                if held is not None and (held[1] or not half):
                    self.reused += 1
                    return held[0] if half else (held[0][0], None, None)
                pending = self._pending.get(key)
                if pending is None:
                    mine = self._pending[key] = threading.Event()
                    break
            pending.wait()  # another thread computes this set
        try:
            item = _side(crop, sigmas, half=half)
            with self._lock:
                self.computed += 1
                size = sum(a.nbytes for a in item if a is not None)
                old = self._items.get(key)
                grow = size - (sum(a.nbytes for a in old[0] if a is not None) if old is not None else 0)
                if self.bytes + grow <= self.max_bytes:
                    self._items[key] = (item, half)
                    self.bytes += grow
            return item
        finally:
            with self._lock:
                self._pending.pop(key, None)
            mine.set()


def _side(crop: np.ndarray, sigmas: tuple[float, float], half: bool = True) -> tuple:
    """(native DoG spectrum, half-resolution DoG or None, its spectrum or None) of one crop."""
    f = to_float(np.ascontiguousarray(crop))
    spec = _spectrum(dog(f, *sigmas))
    if not half:
        return spec, None, None
    h = half_area(f)
    if min(h.shape) < 32:
        return spec, None, None
    dh = dog(h, *sigmas)  # half-res DoG(1,4) == native-equivalent DoG(2,8)
    return spec, dh, _spectrum(dh)


def estimate_translation(ref: np.ndarray, src: np.ndarray, coarse: tuple[float, float] = (0.0, 0.0),
                         band: tuple[float, float] = (0.01, 0.25), sigmas: tuple[float, float] = (1.0, 4.0),
                         margin: int = 16, max_window: int = 4096, run_ecc: bool = True,
                         ref_cache: ReferenceCache | None = None, ensemble: bool = True,
                         spectra: SpectraCache | None = None, ref_id=None, src_id=None) -> TranslationEstimate:
    """Ensemble estimate of the reference->source translation between two canonical uint8 rasters.

    ``ref_cache`` (for ``ref``) reuses the reference side across calls; results are identical without it.
    ``spectra`` with the frames' ids ``ref_id``/``src_id`` reuses both sides across calls (IRIS-037 P1.1), also
    identical. ``ensemble=False`` computes E1 alone (graph pair estimates use nothing else); E1 is identical either way."""
    if ref_cache is not None and ref_cache.ref is not ref:
        raise ValueError("ref_cache belongs to a different reference raster")
    c = (round_half_away_from_zero(coarse[0]), round_half_away_from_zero(coarse[1]))
    est = TranslationEstimate(coarse=c, e0=None, e1=None, e2=None, e3=None)
    crops = overlap_crops(ref, src, c, margin, max_window)
    if crops is None:
        est.reasons.append("insufficient overlap after coarse alignment")
        return est
    rc, sc, win = crops
    est.window = win
    band = matched_band(band, *sigmas)
    key = (win, tuple(sigmas), ensemble)
    if spectra is not None and ref_id is not None and src_id is not None:
        fr, dh_r, fhr = spectra.side(ref_id, rc, win, sigmas, ensemble)
        fs, dh_s, fhs = spectra.side(src_id, sc, (win[0] + c[0], win[1] + c[1], win[2], win[3]), sigmas, ensemble)
    else:
        if ref_cache is not None:
            fr, dh_r, fhr = ref_cache.get(key, lambda: _side(rc, sigmas, half=ensemble))
        else:
            fr, dh_r, fhr = _side(rc, sigmas, half=ensemble)
        fs, dh_s, fhs = _side(sc, sigmas, half=ensemble)
    r1, r0 = _correlate_spectra(fr, fs, band, full_band=ensemble)
    est.e1 = (c[0] + r1.shift[0], c[1] + r1.shift[1])
    est.peak_e1, est.ambiguity_e1, est.lattice_e1 = r1.peak, r1.ambiguity_ratio, r1.lattice_maxima
    est.snr_e1 = r1.snr
    if r0 is not None:
        est.e0 = (c[0] + r0.shift[0], c[1] + r0.shift[1])
        est.lattice_e0 = r0.lattice_maxima
    if dh_r is not None:
        r2, _ = _correlate_spectra(fhr, fhs, band, full_band=False)
        est.e2 = (c[0] + 2.0 * r2.shift[0], c[1] + 2.0 * r2.shift[1])
        if run_ecc:  # E3: ECC on native-equivalent DoG(2,8), computed at half resolution (diagnostic only)
            try:
                warp = np.array([[1, 0, r1.shift[0] / 2.0], [0, 1, r1.shift[1] / 2.0]], dtype=np.float32)
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
                _, warp = cv2.findTransformECC(dh_r, dh_s, warp, cv2.MOTION_TRANSLATION, crit, None, 1)
                if np.all(np.isfinite(warp)):
                    est.e3 = (c[0] + 2.0 * float(warp[0, 2]), c[1] + 2.0 * float(warp[1, 2]))
            except cv2.error:
                est.reasons.append("ECC diagnostic did not converge")
    return est
