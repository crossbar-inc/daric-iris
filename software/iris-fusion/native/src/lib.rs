//! IRIS native kernels (IRIS-039, [r3-D7]).
//!
//! `scan_patches`: the per-patch part of the r3 §8.3 patch protocol for one validation edge, in one pass per patch:
//! crop both band maps (float16) at the patch and at its translated position, test the structure floors, compute the
//! mean-removed, Hann-windowed spectra, the whitened band-limited cross-power, its inverse, and the peak analysis of
//! the correlation surface (sub-pixel shift, distinct-maxima ambiguity, lattice maxima, peak SNR, edge fraction).
//! Spatial coherence and the edge's scoring stay in Python (`iris_core.validation`).
//!
//! Same definitions as the Python implementation it replaces (`registration._spectrum`, `_correlate_spectra`,
//! `_peak_analysis`, `validation._spread`); the FFT and the floating-point sums differ, which [r3-D7] allows.
//! Deterministic: one thread per call, patches in a fixed order, no reductions that depend on scheduling.

mod gds_preflight;

use std::sync::Arc;

use half::f16;
use half::slice::HalfFloatSliceExt;
use numpy::ndarray::{ArrayView1, ArrayView2, ArrayView3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// Patch outcome codes, in the order of `iris_core.validation`'s checks.
const OUTSIDE: u8 = 0;
const LOW_STRUCTURE: u8 = 1;
const CORRELATED: u8 = 2;

const LATTICE: [(i64, i64); 8] = [(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (2, -2), (-2, 2), (-2, -2)];

struct Plans {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

impl Plans {
    fn new(p: usize) -> Self {
        let mut rp = RealFftPlanner::<f32>::new();
        let mut cp = FftPlanner::<f32>::new();
        Plans {
            r2c: rp.plan_fft_forward(p),
            c2r: rp.plan_fft_inverse(p),
            fwd: cp.plan_fft_forward(p),
            inv: cp.plan_fft_inverse(p),
        }
    }
}

/// One surface's correlation result (`registration.PCResult`).
#[derive(Clone, Copy, Default)]
struct Corr {
    tx: f64,
    ty: f64,
    peak: f64,
    ratio: f64,
    second: Option<(i64, i64)>,
    lattice: i64,
    snr: f64,
    edge: f64,
}

/// Work buffers of one patch size, reused for every patch of a call.
struct Work {
    p: usize,
    hw: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    row: Vec<f32>,
    rows: Vec<Complex<f32>>, // p rows x hw (row transforms)
    fa: Vec<Complex<f32>>,   // hw rows x p (transposed spectrum)
    fb: Vec<Complex<f32>>,
    surf: Vec<f32>,  // p x p correlation surface, after fftshift
    plain: Vec<f32>, // p x p inverse, before fftshift
    peak: PeakBufs,
    // FFT scratch, allocated once (the plans' own process() would allocate on every call)
    r2c_scratch: Vec<Complex<f32>>,
    c2r_scratch: Vec<Complex<f32>>,
    fwd_scratch: Vec<Complex<f32>>,
    inv_scratch: Vec<Complex<f32>>,
}

impl Work {
    fn new(p: usize, plans: &Plans) -> Self {
        let hw = p / 2 + 1;
        Work {
            p,
            hw,
            a: vec![0.0; p * p],
            b: vec![0.0; p * p],
            row: vec![0.0; p],
            rows: vec![Complex::new(0.0, 0.0); p * hw],
            fa: vec![Complex::new(0.0, 0.0); p * hw],
            fb: vec![Complex::new(0.0, 0.0); p * hw],
            surf: vec![0.0; p * p],
            plain: vec![0.0; p * p],
            peak: PeakBufs::default(),
            r2c_scratch: plans.r2c.make_scratch_vec(),
            c2r_scratch: plans.c2r.make_scratch_vec(),
            fwd_scratch: vec![Complex::new(0.0, 0.0); plans.fwd.get_inplace_scratch_len()],
            inv_scratch: vec![Complex::new(0.0, 0.0); plans.inv.get_inplace_scratch_len()],
        }
    }
}

/// Crop a p x p patch at (x, y) of a float16 map into `out` as float32 (exact conversion).
fn crop(map: &ArrayView2<f16>, x: usize, y: usize, p: usize, out: &mut [f32]) {
    for r in 0..p {
        let src = map.row(y + r);
        let dst = &mut out[r * p..(r + 1) * p];
        match src.as_slice() {
            Some(row) => row[x..x + p].convert_to_f32_slice(dst), // SIMD (F16C) when the CPU has it
            None => {
                for c in 0..p {
                    dst[c] = src[x + c].to_f32();
                }
            }
        }
    }
}

/// Sum of f(x) over `v` in eight independent f64 lanes: vectorizable, and in a fixed order, so repeatable.
fn lane_sum(v: &[f32], f: impl Fn(f32) -> f64) -> f64 {
    let mut acc = [0f64; 8];
    let chunks = v.chunks_exact(8);
    let rest = chunks.remainder();
    for c in chunks {
        for l in 0..8 {
            acc[l] += f(c[l]);
        }
    }
    acc.iter().sum::<f64>() + rest.iter().map(|&x| f(x)).sum::<f64>()
}

fn mean(v: &[f32]) -> f64 {
    lane_sum(v, |x| x as f64) / v.len() as f64
}

/// `validation._spread`: scaled mean absolute deviation, the structure floor's statistic.
fn spread(v: &[f32]) -> f64 {
    let m = mean(v);
    lane_sum(v, |x| (x as f64 - m).abs()) / v.len() as f64 * 1.2533
}

/// dst[c * rows + r] = src[r * cols + c], in cache-sized blocks.
fn transpose(src: &[Complex<f32>], rows: usize, cols: usize, dst: &mut [Complex<f32>]) {
    const B: usize = 16;
    for r0 in (0..rows).step_by(B) {
        for c0 in (0..cols).step_by(B) {
            for r in r0..(r0 + B).min(rows) {
                for c in c0..(c0 + B).min(cols) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

/// `registration._spectrum` (mean removed, Hann-windowed DFT), kept transposed: `out[kx * p + ky]` for kx <= p/2.
fn spectrum(img: &[f32], window: &[f32], w: &mut Work, plans: &Plans, out_is_a: bool) {
    let (p, hw) = (w.p, w.hw);
    let m = mean(img) as f32;
    for y in 0..p {
        for x in 0..p {
            w.row[x] = (img[y * p + x] - m) * window[y * p + x];
        }
        let dst = &mut w.rows[y * hw..(y + 1) * hw];
        plans.r2c.process_with_scratch(&mut w.row, dst, &mut w.r2c_scratch).expect("real FFT of a patch row");
    }
    let out = if out_is_a { &mut w.fa } else { &mut w.fb };
    transpose(&w.rows, p, hw, out);
    plans.fwd.process_with_scratch(out, &mut w.fwd_scratch);
}

/// `registration._correlate_spectra` with a band: whitened cross-power Fb * conj(Fa) times the band mask, inverse
/// DFT scaled by 1 / (p * p), then fftshift into `w.surf`.
fn correlate(mask: &[f32], w: &mut Work, plans: &Plans) {
    let (p, hw) = (w.p, w.hw);
    for kx in 0..hw {
        for ky in 0..p {
            let i = kx * p + ky;
            let c = w.fb[i] * w.fa[i].conj();
            let mag = (c.re * c.re + c.im * c.im).sqrt() + 1e-12f32;
            let g = mask[ky * p + kx] / mag;
            w.fb[i] = Complex::new(c.re * g, c.im * g);
        }
    }
    plans.inv.process_with_scratch(&mut w.fb, &mut w.inv_scratch);
    transpose(&w.fb, hw, p, &mut w.rows);
    for y in 0..p {
        // The spectrum is Hermitian (real inputs, radially symmetric mask); drop the rounding residue that a
        // complex-to-real transform must not see.
        w.rows[y * hw].im = 0.0;
        if p % 2 == 0 {
            w.rows[y * hw + hw - 1].im = 0.0;
        }
        let src = &mut w.rows[y * hw..(y + 1) * hw];
        let dst = &mut w.plain[y * p..(y + 1) * p];
        plans.c2r.process_with_scratch(src, dst, &mut w.c2r_scratch).expect("inverse real FFT of a surface row");
    }
    let scale = 1.0f32 / (p * p) as f32;
    let s = p - p / 2; // np.fft.fftshift: shifted[i] = x[(i + n - n // 2) % n]
    for y in 0..p {
        let sy = if y + s >= p { y + s - p } else { y + s };
        let (head, tail) = w.plain[sy * p..(sy + 1) * p].split_at(s);
        let dst = &mut w.surf[y * p..(y + 1) * p];
        for (d, &v) in dst[..p - s].iter_mut().zip(tail) {
            *d = v * scale;
        }
        for (d, &v) in dst[p - s..].iter_mut().zip(head) {
            *d = v * scale;
        }
    }
}

/// Order-preserving u32 key of a finite f32 (negative values flipped), and back.
fn key(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 == 1 {
        !b
    } else {
        b | 0x8000_0000
    }
}

fn unkey(k: u32) -> f32 {
    f32::from_bits(if k >> 31 == 1 { k & 0x7fff_ffff } else { !k })
}

/// The k-th smallest key (0-based): exact selection on integer keys.
fn select_key(keys: &mut [u32], k: usize) -> u32 {
    *keys.select_nth_unstable(k).1
}

/// np.median of finite values (the mean of the two middle values for an even count), exact.
fn median(v: &[f32], keys: &mut Vec<u32>) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    keys.clear();
    keys.extend(v.iter().map(|&x| key(x)));
    let hi = unkey(select_key(keys, n / 2)) as f64;
    if n % 2 == 1 {
        return hi;
    }
    keys.clear();
    keys.extend(v.iter().map(|&x| key(x)));
    let lo = unkey(select_key(keys, n / 2 - 1)) as f64;
    (lo + hi) / 2.0
}

#[inline(always)]
fn mx(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// Buffers of a peak analysis, reused across calls.
#[derive(Default)]
struct PeakBufs {
    hmax: Vec<f32>,
    sub: Vec<f32>,
    scratch: Vec<f32>,
    keys: Vec<u32>,
}

/// `registration._peak_analysis` of an h x w surface `r` (already fftshifted, row-major).
fn peak_analysis(r: &[f32], h: usize, w: usize, bufs: &mut PeakBufs) -> Corr {
    // np.argmax: the first maximum in row-major order (the maximum in vectorizable lanes, then its first position).
    let mut lanes = [f32::NEG_INFINITY; 8];
    for c in r.chunks_exact(8) {
        for l in 0..8 {
            lanes[l] = lanes[l].max(c[l]);
        }
    }
    let best = r
        .chunks_exact(8)
        .remainder()
        .iter()
        .fold(lanes.iter().copied().fold(f32::NEG_INFINITY, f32::max), |a, &b| a.max(b));
    let bi = r.iter().position(|&v| v == best).unwrap_or(0);
    let (iy, ix) = (bi / w, bi % w);
    let peak = r[bi] as f64;
    let para = |m1: f64, m0: f64, p1: f64| {
        let d = m1 - 2.0 * m0 + p1;
        if d == 0.0 {
            0.0
        } else {
            (0.5 * (m1 - p1) / d).clamp(-0.5, 0.5)
        }
    };
    let sx = para(r[iy * w + (ix + w - 1) % w] as f64, peak, r[iy * w + (ix + 1) % w] as f64);
    let sy = para(r[((iy + h - 1) % h) * w + ix] as f64, peak, r[((iy + 1) % h) * w + ix] as f64);
    let (cx, cy) = ((w / 2) as f64, (h / 2) as f64);
    let mut out = Corr { tx: ix as f64 - cx + sx, ty: iy as f64 - cy + sy, peak, ..Default::default() };
    // Distinct local maxima above 20 % of the peak: r >= cv2.dilate(r) (3 x 3, neighbours outside the surface
    // ignored), the dilation computed separably with a plain comparison as the maximum (finite values; it vectorizes,
    // unlike f32::max). NumPy compares the float32 surface with the scalar in float32, and so does this.
    if peak > 0.0 && h >= 2 && w >= 2 {
        let floor = (0.2 * peak) as f32;
        bufs.hmax.resize(h * w, 0.0);
        let hm = &mut bufs.hmax;
        for y in 0..h {
            let row = &r[y * w..(y + 1) * w];
            let out = &mut hm[y * w..(y + 1) * w];
            out[0] = mx(row[0], row[1]);
            for x in 1..w - 1 {
                out[x] = mx(mx(row[x - 1], row[x]), row[x + 1]);
            }
            out[w - 1] = mx(row[w - 2], row[w - 1]);
        }
        let mut second: Option<(f64, i64, i64)> = None;
        let mut lattice = 0i64;
        for y in 0..h {
            let (lo, hi) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let (above, here, below) = (&hm[lo * w..lo * w + w], &hm[y * w..y * w + w], &hm[hi * w..hi * w + w]);
            let row = &r[y * w..(y + 1) * w];
            for x in 0..w {
                let v = row[x];
                if !(v > floor && v >= mx(mx(above[x], here[x]), below[x])) {
                    continue;
                }
                let (ddx, ddy) = (x as i64 - ix as i64, y as i64 - iy as i64);
                // Competitors are at least 2 px away (same-lobe maxima are not); the first largest in row-major
                // order wins ties, as np.argmax.
                if ddx.abs().max(ddy.abs()) >= 2 && second.is_none_or(|(s, _, _)| (v as f64) > s) {
                    second = Some((v as f64, ddx, ddy));
                }
                if LATTICE.contains(&(ddx, ddy)) && (v as f64) / peak >= 0.5 {
                    lattice += 1;
                }
            }
        }
        if let Some((v, dx, dy)) = second {
            out.ratio = v / peak;
            out.second = Some((dx, dy));
        }
        out.lattice = lattice;
    }
    // Peak SNR against the robust spread of the surface outside the peak lobe, on a subsample r[::step, ::step].
    let step = ((r.len() as f64 / 16384.0).sqrt() as usize).max(1);
    let (py, px) = ((iy / step) as i64, (ix / step) as i64);
    bufs.sub.clear();
    let (n_rows, n_cols) = (h.div_ceil(step) as i64, w.div_ceil(step) as i64);
    let (y0, y1, x0, x1) = ((py - 3).max(0), py + 4, (px - 3).max(0), px + 4); // the peak lobe, excluded
    for sy in 0..n_rows {
        let row = &r[(sy as usize * step) * w..(sy as usize * step + 1) * w];
        let lobe_row = sy >= y0 && sy < y1;
        for sx in 0..n_cols {
            let v = row[sx as usize * step];
            if !(lobe_row && sx >= x0 && sx < x1) && v.is_finite() {
                bufs.sub.push(v);
            }
        }
    }
    let med = median(&bufs.sub, &mut bufs.keys) as f32; // float32, as np.median of the float32 subsample
    bufs.scratch.clear();
    bufs.scratch.extend(bufs.sub.iter().map(|&v| (v - med).abs()));
    let spread = if bufs.scratch.is_empty() { 0.0 } else { median(&bufs.scratch, &mut bufs.keys) / 0.67448975 };
    out.snr = if spread > 0.0 { peak / spread } else { f64::INFINITY };
    // As the Python: offsets from the integer centre, over half the size as a float (they differ for odd sizes).
    out.edge = ((ix as f64 - cx).abs() / (w as f64 / 2.0)).max((iy as f64 - cy).abs() / (h as f64 / 2.0));
    out
}

/// Scan the patches of one edge. Returns (code, shift_x, shift_y, peak, ambiguity_ratio, lattice, snr,
/// edge_fraction) per patch, shifts relative to the patch window (add the edge's integer offset in Python).
#[pyfunction]
#[pyo3(signature = (band_a, band_b, xs, ys, ix0, iy0, window, mask, floor_a, floor_b))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn scan_patches<'py>(
    py: Python<'py>,
    band_a: PyReadonlyArray2<'py, f16>,
    band_b: PyReadonlyArray2<'py, f16>,
    xs: PyReadonlyArray1<'py, i64>,
    ys: PyReadonlyArray1<'py, i64>,
    ix0: i64,
    iy0: i64,
    window: PyReadonlyArray2<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    floor_a: f64,
    floor_b: f64,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let (ba, bb) = (band_a.as_array(), band_b.as_array());
    let (xs, ys) = (xs.as_array(), ys.as_array());
    let (win, msk) = (window.as_array(), mask.as_array());
    let p = win.nrows();
    if p < 4 || win.ncols() != p || msk.nrows() != p || msk.ncols() != p || xs.len() != ys.len() {
        return Err(PyValueError::new_err("window and mask must be square and alike; xs and ys alike"));
    }
    let win: Vec<f32> = win.iter().copied().collect();
    let msk: Vec<f32> = msk.iter().copied().collect();
    let n = xs.len();
    let res = py.detach(|| scan(&ba, &bb, &xs, &ys, ix0, iy0, p, &win, &msk, floor_a, floor_b));
    let res = res.map_err(PyValueError::new_err)?;
    let codes: Vec<u8> = res.iter().map(|r| r.0).collect();
    let pick = |f: fn(&Corr) -> f64| res.iter().map(|r| f(&r.1)).collect::<Vec<f64>>();
    let lattice: Vec<i64> = res.iter().map(|r| r.1.lattice).collect();
    debug_assert_eq!(codes.len(), n);
    let items: Vec<Py<PyAny>> = vec![
        codes.into_pyarray(py).into_any().unbind(),
        pick(|c| c.tx).into_pyarray(py).into_any().unbind(),
        pick(|c| c.ty).into_pyarray(py).into_any().unbind(),
        pick(|c| c.peak).into_pyarray(py).into_any().unbind(),
        pick(|c| c.ratio).into_pyarray(py).into_any().unbind(),
        lattice.into_pyarray(py).into_any().unbind(),
        pick(|c| c.snr).into_pyarray(py).into_any().unbind(),
        pick(|c| c.edge).into_pyarray(py).into_any().unbind(),
    ];
    pyo3::types::PyTuple::new(py, items)
}

#[allow(clippy::too_many_arguments)]
fn scan(
    ba: &ArrayView2<f16>,
    bb: &ArrayView2<f16>,
    xs: &ArrayView1<i64>,
    ys: &ArrayView1<i64>,
    ix0: i64,
    iy0: i64,
    p: usize,
    win: &[f32],
    msk: &[f32],
    floor_a: f64,
    floor_b: f64,
) -> Result<Vec<(u8, Corr)>, String> {
    let plans = Plans::new(p);
    let mut w = Work::new(p, &plans);
    let (ha, wa) = (ba.nrows() as i64, ba.ncols() as i64);
    let (hb, wb) = (bb.nrows() as i64, bb.ncols() as i64);
    let mut out = Vec::with_capacity(xs.len());
    for i in 0..xs.len() {
        let (x, y) = (xs[i], ys[i]);
        if x < 0 || y < 0 || x + p as i64 > wa || y + p as i64 > ha {
            return Err(format!("patch {i} at ({x}, {y}) is outside the first frame"));
        }
        let (bx, by) = (x + ix0, y + iy0);
        if bx < 0 || by < 0 || bx + p as i64 > wb || by + p as i64 > hb {
            out.push((OUTSIDE, Corr::default()));
            continue;
        }
        let mut a = std::mem::take(&mut w.a);
        let mut b = std::mem::take(&mut w.b);
        crop(ba, x as usize, y as usize, p, &mut a);
        crop(bb, bx as usize, by as usize, p, &mut b);
        if spread(&a) < floor_a || spread(&b) < floor_b {
            w.a = a;
            w.b = b;
            out.push((LOW_STRUCTURE, Corr::default()));
            continue;
        }
        spectrum(&a, win, &mut w, &plans, true);
        spectrum(&b, win, &mut w, &plans, false);
        w.a = a;
        w.b = b;
        correlate(msk, &mut w, &plans);
        let c = peak_analysis(&w.surf, p, p, &mut w.peak);
        out.push((CORRELATED, c));
    }
    Ok(out)
}

type PeakTuple = (f64, f64, f64, f64, Option<(i64, i64)>, i64, f64, f64);

fn peak_tuple(c: &Corr) -> PeakTuple {
    (c.tx, c.ty, c.peak, c.ratio, c.second, c.lattice, c.snr, c.edge)
}

/// `registration._correlate_spectra`'s whitening, in place on the cross-power `cross` (h x w x 2, from
/// cv2.mulSpectrums): each value divided by its magnitude plus 1e-12, then times `mask` (the band) if given. With
/// `both`, the band-limited spectrum S1 and the unmasked one S0 are packed as S1 + i S0: both are Hermitian, so the
/// real and imaginary parts of one complex inverse DFT are their two real surfaces (E1 and E0).
#[pyfunction]
#[pyo3(signature = (cross, mask, both))]
fn whiten<'py>(
    py: Python<'py>,
    mut cross: PyReadwriteArray3<'py, f32>,
    mask: Option<PyReadonlyArray2<'py, f32>>,
    both: bool,
) -> PyResult<()> {
    let mut c = cross.as_array_mut();
    let (h, w, ch) = c.dim();
    if ch != 2 {
        return Err(PyValueError::new_err("cross must be h x w x 2 (complex, interleaved)"));
    }
    let m = mask.as_ref().map(|m| m.as_array());
    if let Some(m) = &m {
        if m.dim() != (h, w) {
            return Err(PyValueError::new_err("mask must be h x w"));
        }
    }
    if both && m.is_none() {
        return Err(PyValueError::new_err("both needs a mask"));
    }
    let data = c.as_slice_mut().ok_or_else(|| PyValueError::new_err("cross must be C-contiguous"))?;
    let mvec: Option<Vec<f32>> = m.map(|m| m.iter().copied().collect());
    py.detach(|| {
        for (i, v) in data.chunks_exact_mut(2).enumerate() {
            let (re, im) = (v[0], v[1]);
            let mag = (re * re + im * im).sqrt() + 1e-12f32;
            let (nre, nim) = (re / mag, im / mag);
            match &mvec {
                None => {
                    v[0] = nre;
                    v[1] = nim;
                }
                Some(mk) => {
                    let (bre, bim) = (nre * mk[i], nim * mk[i]);
                    if both {
                        v[0] = bre - nim;
                        v[1] = bim + nre;
                    } else {
                        v[0] = bre;
                        v[1] = bim;
                    }
                }
            }
        }
    });
    Ok(())
}

/// `registration._peak_analysis` of an fftshifted real surface (h x w).
#[pyfunction]
fn peak_surface<'py>(py: Python<'py>, surface: PyReadonlyArray2<'py, f32>) -> PyResult<PeakTuple> {
    let r = surface.as_array();
    let (h, w) = r.dim();
    if h < 2 || w < 2 {
        return Err(PyValueError::new_err("surface must be at least 2 x 2"));
    }
    let v: Vec<f32> = match r.as_slice() {
        Some(s) => s.to_vec(),
        None => r.iter().copied().collect(),
    };
    Ok(py.detach(|| peak_tuple(&peak_analysis(&v, h, w, &mut PeakBufs::default()))))
}

/// Peak analyses of the planes of a complex inverse DFT (h x w x 2, before fftshift): plane 0 is the real part,
/// plane 1 the imaginary part (the second surface packed by `whiten(..., both=True)`). Each plane is fftshifted
/// (np.fft.fftshift) while it is copied out, then analysed.
#[pyfunction]
fn peak_inverse<'py>(py: Python<'py>, surface: PyReadonlyArray3<'py, f32>, planes: usize) -> PyResult<Vec<PeakTuple>> {
    let s = surface.as_array();
    let (h, w, ch) = s.dim();
    if ch != 2 || !(1..=2).contains(&planes) || h < 2 || w < 2 {
        return Err(PyValueError::new_err("surface must be h x w x 2 and planes 1 or 2"));
    }
    Ok(py.detach(|| analyse_planes(&s, planes)))
}

fn analyse_planes(s: &ArrayView3<f32>, planes: usize) -> Vec<PeakTuple> {
    let (h, w, _) = s.dim();
    let (shy, shx) = (h - h / 2, w - w / 2); // np.fft.fftshift: shifted[i] = x[(i + n - n // 2) % n]
    let mut plane = vec![0f32; h * w];
    let mut bufs = PeakBufs::default();
    let mut out = Vec::with_capacity(planes);
    for c in 0..planes {
        for y in 0..h {
            let sy = if y + shy >= h { y + shy - h } else { y + shy };
            let src = s.index_axis(numpy::ndarray::Axis(0), sy);
            let dst = &mut plane[y * w..(y + 1) * w];
            for (x, d) in dst.iter_mut().enumerate() {
                let sx = if x + shx >= w { x + shx - w } else { x + shx };
                *d = src[[sx, c]];
            }
        }
        out.push(peak_tuple(&peak_analysis(&plane, h, w, &mut bufs)));
    }
    out
}

#[pymodule]
fn iris_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("OUTSIDE", OUTSIDE)?;
    m.add("LOW_STRUCTURE", LOW_STRUCTURE)?;
    m.add("CORRELATED", CORRELATED)?;
    m.add_function(wrap_pyfunction!(gds_preflight::inspect_gds_native, m)?)?;
    m.add_function(wrap_pyfunction!(scan_patches, m)?)?;
    m.add_function(wrap_pyfunction!(whiten, m)?)?;
    m.add_function(wrap_pyfunction!(peak_surface, m)?)?;
    m.add_function(wrap_pyfunction!(peak_inverse, m)?)?;
    Ok(())
}
