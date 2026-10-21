"""Connection strength measured on a pair's own fitted peak instead of the fixed test window."""
import numpy as np

from neuropy.analyses.ccg_transforms import CCGNorm, ConnectionStrength, lag_window_bins

# off: the test window; fwhm: over the half-max width; fitted area: the fit's area over the whole peak;
# signed: the data's excess over the whole peak, below-baseline bins negative, every pair counted
PEAK_MODES = ('off', 'fwhm', 'fitted area', 'signed')
FIT_SOURCES = ('whole recording', 'per segment')


def norm_scale(raw, normed) -> float:
    """The factor the norms scaled this pair's CCG by (measured without the baseline norm): a raw-count area times it
    is on the CCG's scale."""
    total = float(np.sum(raw))
    return float(np.sum(normed)) / total if total else 1.0


def peak_windows(fit, mode: str, flat: float, uncertain_zero: bool) -> list:
    """The mono peaks' windows (seconds) *mode* measures over; [] when no mono peak qualifies."""
    if fit is None or mode == 'off':
        return []
    confident_only = uncertain_zero and mode != 'signed'
    return fit.windows(confident_only) if mode == 'fwhm' else fit.whole_windows(flat, confident_only)


def peak_cs(ccg, baseline, bin_s: float, fit, mode: str, flat: float, *, test_window: tuple,
            excitability: str, uncertain_zero: bool, area_fit=None, area_scale: float = 1.0) -> tuple:
    """``(CS, fell back to the test window)``: *fit* sets the windows, *area_fit* (this segment's own fit) gives the
    fitted area; *ccg* and *baseline* as measured, *area_scale* takes the raw-count area onto the same norms."""
    windows = peak_windows(fit, mode, flat, uncertain_zero)
    if mode == 'fitted area' and windows and area_fit is not None:
        return area_fit.area(windows) * area_scale, False
    if mode == 'fitted area':
        windows = []
    if not windows and uncertain_zero and mode in ('fwhm', 'fitted area'):
        return 0.0, True
    spans = windows or [test_window]
    d = np.asarray(ccg, float) - np.asarray(baseline, float)
    total = 0.0
    for w in spans:
        lo, hi = lag_window_bins(*w, bin_s, center_bin=len(d) // 2)
        total += (float(d[lo:hi].sum()) if mode == 'signed'
                  else ConnectionStrength.conn_strength_STG(ccg, baseline, lo, hi, excitability))
    return total, not windows


def pair_peak_cs(cd, sd, ptr_key, data_key, ref: int, tgt: int, d, norms, neurons, hours, baseline=None) -> tuple:
    """``(CS, fell back)`` for one pair in *data_key*'s CCG under the peak settings of *d* (a DisplayConfig, or the nav
    mirroring one); *baseline* overrides the fitted one, as a tail extend does."""
    data = cd.ccg_for(data_key)
    seg = cd.segment_index(data_key, data_key.segment)
    raw, null = data.ccg[seg][ref, tgt], data.ccg_null[seg][ref, tgt]
    bin_s = data.conf.duration / (len(raw) - 1)
    params = (tuple(d.peak_mono_window), d.peak_max, d.peak_tolerance, 1, d.peak_loss)

    def fit_of(segment):
        return cd.peak_fit_for(ptr_key, ref, tgt, segment, d.baseline_method, params)

    fit = fit_of('all' if d.cs_fit_source == 'whole recording' else data_key.segment)
    fit = fit and fit.with_calls(sd.peak_calls(ptr_key, (ref, tgt)))
    ccg, null = CCGNorm.apply(raw, null, ref, tgt, norms, neurons, custom_time_hours=hours)
    base = ConnectionStrength.baseline(ccg, null, data.conf, d.baseline_method, bin_size_eff=bin_s) if baseline is None else baseline
    return peak_cs(ccg, base, bin_s, fit, d.cs_peak_mode, d.cs_flat, test_window=(data.conf.min_lag, data.conf.max_lag),
                   excitability=ptr_key.excitability, uncertain_zero=d.cs_uncertain_zero,
                   area_fit=fit_of(data_key.segment) if d.cs_peak_mode == 'fitted area' else None,
                   area_scale=norm_scale(raw, CCGNorm.apply(raw, None, ref, tgt, norms, neurons, custom_time_hours=hours)[0]))
