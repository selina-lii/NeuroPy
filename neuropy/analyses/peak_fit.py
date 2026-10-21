"""Fit a CCG's excess over its baseline as one to a few peaks: latency, width, a confidence band, and which peaks are monosynaptic."""
from dataclasses import dataclass, replace

import numpy as np
from lmfit import Parameters, minimize
from scipy.special import erfc, erfcx

WINDOW = (-1e-3, 8e-3)       # seconds: the least the fit spans, clear of slow co-modulation
MONO_WINDOW = (1e-3, 6e-3)   # seconds: a confident peak centred here is monosynaptic
MARGIN = 2e-3                # seconds beyond the mono window the fit also models, so flanking peaks are not taken for it
MIN_BIN = 1e-4               # seconds: finer bins hold too few counts to fit a shape to
MAX_BIN = 3e-4               # seconds: coarser bins put the whole peak in one or two bins, so it has no shape
MIN_COUNTS = 2.0             # mean baseline count per bin the fit needs: sparse pairs widen toward MAX_BIN
MAX_PEAKS = 3
ADD_BIC = 6.0                # BIC an extra peak must save: strong evidence, so noise is not split into peaks
MIN_SEP_MS = 0.3             # peaks closer than this are one peak fitted twice
CONFIDENT_ERR_MS = 0.25      # a confident peak's centre is this tight under resampling
AREA_Z = 5.0                 # and its counts over its half-max window this many Poisson SDs above the baseline's
MIN_AREA_MS = 1.0            # that window's least width: one tall bin is noise, not a peak
N_BOOT = 12                  # Poisson resamples: the fit's own stderr is far too tight at a few counts per bin
SIGMA_MAX_MS = 1.0           # a peak's rise and decay caps keep slow co-modulation out of it
GAMMA_MIN = 0.5              # 1/ms: decay no slower than 2 ms


@dataclass(frozen=True)
class Peak:
    """One peak, lags in ms; ``curve`` is this peak alone over the baseline, on its PeakSet's ``lags``."""
    center: float
    center_err: float
    fwhm: float
    edges: tuple           # (left, right) half-maximum lags
    amplitude: float
    confident: bool
    curve: np.ndarray
    called: bool = False   # confident was set by hand


@dataclass(frozen=True)
class PeakSet:
    """Peaks fitted together, by latency; ``curve`` and ``band`` are the fitted CCG (baseline plus every peak)."""
    peaks: tuple
    lags: np.ndarray
    curve: np.ndarray
    band: tuple            # (lower, upper) 95% band on the fitted curve
    mono_window: tuple     # ms
    base: np.ndarray       # the baseline on ``lags``, in the caller's bins
    bin_ms: float          # the caller's bin: an area over lags comes out in spike pairs

    def is_mono(self, peak: Peak) -> bool:
        return self.mono_window[0] <= peak.center <= self.mono_window[1]

    @property
    def mono(self) -> tuple:
        return tuple(p for p in self.peaks if self.is_mono(p))

    @property
    def confident(self) -> bool:
        return any(p.confident for p in self.mono)

    def windows(self, confident_only: bool) -> list:
        """Merged half-max windows (seconds) of the mono peaks, the uncertain ones too unless *confident_only*."""
        return _merged(p.edges for p in self.mono if p.confident or not confident_only)

    def extent(self, peak: Peak, flat: float) -> tuple:
        """``(lo, hi)`` ms of the whole peak: out from its centre until it falls below *flat* of its own height."""
        h = peak.curve - self.base
        above = h >= flat * h.max()
        c = int(np.argmin(np.abs(self.lags - peak.center)))
        lo, hi = c, c
        while lo > 0 and above[lo - 1]:
            lo -= 1
        while hi < len(h) - 1 and above[hi + 1]:
            hi += 1
        return float(self.lags[lo]), float(self.lags[hi])

    def whole_windows(self, flat: float, confident_only: bool) -> list:
        """Merged whole-peak windows (seconds) of the mono peaks, the uncertain ones too unless *confident_only*."""
        return _merged(self.extent(p, flat) for p in self.mono if p.confident or not confident_only)

    def area(self, windows: list) -> float:
        """Spike pairs between the fitted curve and the baseline inside *windows* (seconds)."""
        t = self.lags / 1e3
        inside = np.zeros(len(t), dtype=bool)
        for lo, hi in windows:
            inside |= (t >= lo) & (t <= hi)
        return float(np.trapz(np.where(inside, self.curve - self.base, 0.0), self.lags) / self.bin_ms)

    def peak_at(self, t_ms: float) -> Peak | None:
        """The peak whose half-max window holds *t_ms*, nearest centre first."""
        inside = [p for p in self.peaks if p.edges[0] <= t_ms <= p.edges[1]]
        return min(inside, key=lambda p: abs(p.center - t_ms), default=None)

    def with_calls(self, calls) -> 'PeakSet':
        """This set with hand calls ``[(center_ms, certain)]`` overriding the confidence of the peaks they land on."""
        by_peak = {id(p): certain for c, certain in calls if (p := self.peak_at(c)) is not None}
        return replace(self, peaks=tuple(replace(p, confident=by_peak[id(p)], called=True) if id(p) in by_peak else p
                                         for p in self.peaks))

    @property
    def label(self) -> str:
        return '\n'.join(f"{'mono ' if self.is_mono(p) else ''}{p.center:.2f}±{p.center_err:.2f} ms "
                           f"FWHM {p.fwhm:.2f}{'' if p.confident else ' (uncertain)'}{' [hand]' if p.called else ''}"
                           for p in self.peaks)


def _merged(spans) -> list:
    """Overlapping ``(lo, hi)`` ms spans joined, in seconds."""
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo / 1e3, hi / 1e3) for lo, hi in merged]


def _emg(x, amplitude=1.0, center=0.0, sigma=1.0, gamma=1.0):
    """Exponentially modified Gaussian, each side in the form that stays finite there: erfcx where z >= 0, exp * erfc elsewhere."""
    z = (center + gamma * sigma ** 2 - x) / (np.sqrt(2) * sigma)
    with np.errstate(over='ignore', invalid='ignore'):
        rise = np.exp(-((x - center) ** 2) / (2 * sigma ** 2)) * erfcx(z)
        tail = np.exp(gamma * (center - x) + (gamma * sigma) ** 2 / 2) * erfc(z)
    return amplitude * gamma / 2 * np.where(z >= 0, rise, tail)


def _starts(x: np.ndarray, y: np.ndarray, n: int) -> list:
    """Up to *n* starting latencies: the tallest local maxima of the lightly smoothed excess."""
    ys = np.convolve(y, np.ones(3) / 3, mode='same')
    peaks = [i for i in range(1, len(ys) - 1) if ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1]] or [int(np.argmax(ys))]
    return [x[i] for i in sorted(peaks, key=lambda i: -ys[i])[:n]]


def _components(params, x, k) -> list:
    v = params.valuesdict()
    return [_emg(x, *(v[f'p{i}_{n}'] for n in ('amplitude', 'center', 'sigma', 'gamma'))) for i in range(k)]


def _curve(params, x, k) -> np.ndarray:
    return params['c'].value + sum(_components(params, x, k))


def _residual(params, x, y, weights, k, counts):
    """Weighted excess residuals (Gaussian), or Poisson deviance residuals of the raw *counts* = (ccg, baseline) under baseline + fit."""
    if counts is None:
        return (_curve(params, x, k) - y) * weights
    raw, null = counts
    mu = np.maximum(null + _curve(params, x, k), 1e-9)
    dev = 2 * (np.where(raw > 0, raw * np.log(np.where(raw > 0, raw, 1.0) / mu), 0.0) - (raw - mu))
    return np.sign(raw - mu) * np.sqrt(np.maximum(dev, 0.0))


def _bic(result, poisson: bool) -> float:
    """lmfit's BIC assumes Gaussian residuals; under Poisson the deviance stands in for −2 log L."""
    return result.chisqr + result.nvarys * np.log(result.ndata) if poisson else result.bic


def _fit_k(x, y, weights, bin_ms, starts, ranges, sigma_max, init=None, counts=None):
    """lmfit result of len(*starts*) peaks plus a constant, each centre held in its range; peaks *init* already holds start from its values; None when it fails."""
    k = len(starts)
    params = Parameters()
    params.add('c', value=0.0)
    for i, (start, (lo, hi)) in enumerate(zip(starts, ranges)):
        params.add(f'p{i}_amplitude', value=max(float(np.interp(start, x, y)), 1e-9) * bin_ms * 2, min=0.0)
        params.add(f'p{i}_center', value=start, min=lo, max=hi)
        params.add(f'p{i}_sigma', value=min(0.3, sigma_max), min=bin_ms / 2, max=max(sigma_max, bin_ms))
        params.add(f'p{i}_gamma', value=2.0, min=GAMMA_MIN, max=20.0)
    for name in (init or {}):
        params[name].value = init[name].value
    result = minimize(_residual, params, args=(x, y, weights, k, counts), max_nfev=100 * len(params))
    return result if result.success else None


def _shapes(result, fine, ranges, bin_ms) -> list | None:
    """``(center, amplitude, edges, shape, index)`` per peak by latency; None when a peak is empty, pinned to its range's edge, or doubled."""
    out = []
    for i, ((lo, hi), shape) in enumerate(zip(ranges, _components(result.params, fine, len(ranges)))):
        at = fine[np.argmax(shape)]
        if shape.max() <= 0 or at - lo < bin_ms or hi - at < bin_ms:
            return None
        above = fine[shape >= shape.max() / 2]
        out.append((float(at), float(shape.max()), (float(above[0]), float(above[-1])), shape, i))
    out.sort(key=lambda s: s[0])
    if any(b[0] - a[0] < MIN_SEP_MS for a, b in zip(out, out[1:])):
        return None
    return out


def _spread(values) -> float:
    """SD from the median absolute deviation: a few resamples that jump to another bump must not swamp it."""
    v = np.asarray(values, float)
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _rebinned(ccg, null, bin_s) -> tuple:
    """``(ccg, null, bin_s)`` summed in odd groups: the finest at or above MIN_BIN whose baseline holds MIN_COUNTS, capped at MAX_BIN; odd keeps zero lag centred."""
    ccg, null = np.asarray(ccg, float), np.asarray(null, float)
    f = max(int(np.ceil(MIN_BIN / bin_s - 1e-6)), 1) | 1
    while f * bin_s * 1.5 <= MAX_BIN * 1.001 and f * null.mean() < MIN_COUNTS:   # next odd group still within MAX_BIN
        f += 2
    if f == 1:
        return ccg, null, bin_s
    trim = (len(ccg) // 2) % f
    ccg, null = (a[trim:len(a) - trim] for a in (ccg, null))
    ccg, null = (a[:len(a) // f * f].reshape(-1, f).sum(1) for a in (ccg, null))
    return ccg, null, bin_s * f


def _prepared(ccg, null, bin_s, lo_ms, hi_ms) -> tuple:
    """``(lags, excess, weights, null, bin_ms, ccg)`` of the rebinned CCG between *lo_ms* and *hi_ms*."""
    ccg, null, bin_s = _rebinned(ccg, null, bin_s)
    bin_ms = bin_s * 1e3
    lags = (np.arange(len(ccg)) - len(ccg) // 2) * bin_ms
    keep = (lags >= lo_ms) & (lags <= hi_ms)
    return lags[keep], (ccg - null)[keep], 1.0 / np.sqrt(np.maximum(null[keep], 1.0)), null[keep], bin_ms, ccg[keep]


def fit_peak_at(ccg: np.ndarray, null: np.ndarray, bin_s: float, center_ms: float, edge_ms: float) -> PeakSet | None:
    """The one-peak template fitted to a hand-set centre and edge: centre held within half the width, width capped by it."""
    half = max(abs(edge_ms - center_ms), bin_s * 1e3)
    x, y, w, null, bin_ms, _ = _prepared(ccg, null, bin_s, center_ms - 3 * half, center_ms + 3 * half)
    if len(x) < 5:
        return None
    ranges = [(center_ms - half / 2, center_ms + half / 2)]
    result = _fit_k(x, y, w, bin_ms, [center_ms], ranges, half)
    fine = np.linspace(x[0], x[-1], 400)
    shapes = result and _shapes(result, fine, ranges, bin_ms)
    if not shapes:
        return None
    (center, amp, edges, shape, _), base = shapes[0], np.interp(fine, x, null)
    err = result.params['p0_center'].stderr
    err = float(err) if err is not None else np.nan
    k = bin_s * 1e3 / bin_ms   # counts per caller's bin, not per summed bin: the curve sits on the CCG it is drawn over
    curve = (_curve(result.params, fine, 1) + base) * k
    peak = Peak(center, err, edges[1] - edges[0], edges, amp * k, err < CONFIDENT_ERR_MS, (shape + base) * k)
    return PeakSet((peak,), fine, curve, (curve, curve), (-np.inf, np.inf), base * k, bin_s * 1e3)


def fit_peaks(ccg: np.ndarray, null: np.ndarray, bin_s: float, mono_window: tuple = MONO_WINDOW,
              max_peaks: int = MAX_PEAKS, tolerance: float = 1.0, min_peaks: int = 1, loss: str = 'gaussian') -> PeakSet | None:
    """One to *max_peaks* peaks plus a constant on ``ccg - null``, the fewest BIC supports from *min_peaks* up; *tolerance* above 1 loosens confidence and admits extra peaks more easily; *loss* 'poisson' fits the raw counts by likelihood."""
    if bin_s > MAX_BIN:
        return None
    lo_ms, hi_ms = min(WINDOW[0], mono_window[0] - MARGIN) * 1e3, max(WINDOW[1], mono_window[1] + MARGIN) * 1e3
    x, y, w, null, bin_ms, raw = _prepared(ccg, null, bin_s, lo_ms, hi_ms)
    poisson = loss == 'poisson'
    counts = (raw, null) if poisson else None
    fine = np.linspace(x[0], x[-1], 400)
    ranges = [(x[0], x[-1])]
    fits = [(r, s) for r in (_fit_k(x, y, w, bin_ms, [start], ranges, SIGMA_MAX_MS, counts=counts) for start in _starts(x, y, 2))
            if r is not None and (s := _shapes(r, fine, ranges, bin_ms))]
    if not fits:
        return None
    best = min(fits, key=lambda f: _bic(f[0], poisson))   # (result, shapes)
    while (n := len(best[1])) < max_peaks:   # each extra peak starts where the fit so far misses most
        ranges = [(x[0], x[-1])] * (n + 1)
        prev = best[0].params
        start = _starts(x, y - _curve(prev, x, n), 1)[0]
        r = _fit_k(x, y, w, bin_ms, [prev[f'p{i}_center'].value for i in range(n)] + [start], ranges, SIGMA_MAX_MS, prev, counts)
        s = r and _shapes(r, fine, ranges, bin_ms)
        if not s or (n >= min_peaks and _bic(r, poisson) >= _bic(best[0], poisson) - ADD_BIC / tolerance):
            break
        best = (r, s)
    result, shapes = best
    ranges = [(x[0], x[-1])] * len(shapes)
    boots = [(r, s) for r in (_fit_k(x, y_boot - null, w, bin_ms, [s[0] for s in shapes], ranges, SIGMA_MAX_MS, result.params,
                                     (y_boot, null) if poisson else None)
                         for y_boot in np.random.default_rng(0).poisson(np.maximum(raw, 0), (N_BOOT, len(x))))
             if r is not None and (s := _shapes(r, fine, ranges, bin_ms))]
    stable = len(boots) >= N_BOOT // 2   # most resamples cannot be fitted with this many peaks: the shape is not there
    base = np.interp(fine, x, null)
    k = bin_s * 1e3 / bin_ms   # counts per caller's bin, not per summed bin: the curve sits on the CCG it is drawn over
    peaks = []
    for j, (center, amp, edges, shape, _) in enumerate(shapes):
        err = _spread([b[j][0] for _, b in boots]) if stable else np.nan
        half = max(edges[1] - edges[0], MIN_AREA_MS) / 2
        inside = np.abs(x - (edges[0] + edges[1]) / 2) <= half + bin_ms / 2
        area_z = (raw[inside].sum() - null[inside].sum()) / np.sqrt(max(null[inside].sum(), 1.0))
        confident = err < CONFIDENT_ERR_MS * tolerance and area_z >= AREA_Z / np.sqrt(tolerance)
        peaks.append(Peak(center, err, edges[1] - edges[0], edges, amp * k, bool(confident), (shape + base) * k))
    curve = (_curve(result.params, fine, len(shapes)) + base) * k
    curves = np.array([(_curve(r.params, fine, len(shapes)) + base) * k for r, _ in boots]) if boots else curve[None]
    band = tuple(np.percentile(curves, [2.5, 97.5], axis=0))
    return PeakSet(tuple(peaks), fine, curve, band, tuple(m * 1e3 for m in mono_window), base * k, bin_s * 1e3)
