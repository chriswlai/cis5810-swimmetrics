"""Frozen activity filtering and motion-periodicity estimation."""
import numpy as np
from scipy import ndimage, signal
GATES = {'unfiltered': dict(wall_margin=0.0, reversal_padding_s=0.0, minimum_speed_fraction_per_s=0.0,
        motion_floor_fraction=0.0), 'light': dict(wall_margin=0.04, reversal_padding_s=0.5,
        minimum_speed_fraction_per_s=0.008, motion_floor_fraction=0.5), 'standard': dict(wall_margin=0.07,
        reversal_padding_s=0.8, minimum_speed_fraction_per_s=0.012, motion_floor_fraction=0.8)}
COMMON = dict(trajectory_median_frames=15, trajectory_smoothing_s=0.25, motion_smoothing_s=0.25,
    motion_reference_percentile=40, maximum_fit_gap_s=0.2, minimum_fit_span_s=3.0, window_s=6.0,
    stride_s=0.5, minimum_finite_fraction=0.8, raw_frequency_min_hz=0.3, raw_frequency_max_hz=2.4,
    cycle_frequency_min_hz=0.3, cycle_frequency_max_hz=1.2, minimum_autocorrelation=0.15,
    minimum_spectral_peak_fraction=0.12, spectral_peak_half_width_hz=0.15,
    consensus_relative_disagreement=0.25, half_frequency_power_ratio=0.25, half_frequency_acf_ratio=0.9,
    minimum_observed_raw_periods=1.5)
ESTIMATORS = ['acf', 'fft', 'consensus']
HARMONICS = ['1x', '2x', 'automatic']

def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

def duration(mask, t):
    return float(np.sum(mask) * np.median(np.diff(t)))

def active_mask(t, flow, boxes, valid, H, gate):
    """Mask computation has no label/count argument. Missing boxes stay excluded."""
    dt = float(np.median(np.diff(t)))
    n = len(t)
    ids = np.flatnonzero(valid)
    xy = (boxes[:, :2] + boxes[:, 2:]) / 4
    p = np.c_[xy, np.ones(n)] @ H.T
    u = p[:, 0] / p[:, 2] / 22.86
    if not len(ids):
        return (np.zeros(n, bool), dict(), dict(pool_fraction=u, speed=np.full(n, np.nan),
                smooth_flow=np.full(n, np.nan)))
    filled = np.interp(np.arange(n), ids, u[ids])
    smoothed = ndimage.gaussian_filter1d(ndimage.median_filter(filled,
            size=COMMON['trajectory_median_frames']), COMMON['trajectory_smoothing_s'] / dt)
    velocity = np.gradient(smoothed, dt)
    speed = np.abs(velocity)
    direction = np.sign(velocity)
    reversals = []
    half = max(1, int(0.4 / dt))
    for i in np.flatnonzero(np.diff(direction) != 0) + 1:
        before = np.median(velocity[max(0, i - half):i])
        after = np.median(velocity[i:min(n, i + half)])
        if before * after < 0 and abs(before) > 0.004 and (abs(after) > 0.004):
            reversals.append(int(i))
    finite = np.isfinite(flow) & valid
    ids_flow = np.flatnonzero(finite)
    smooth_flow = np.full(n, np.nan)
    if len(ids_flow):
        interp = np.interp(np.arange(n), ids_flow, flow[ids_flow])
        smooth_flow = ndimage.gaussian_filter1d(interp, COMMON['motion_smoothing_s'] / dt)
    wall = (smoothed < gate['wall_margin']) | (smoothed > 1 - gate['wall_margin'])
    reversal = np.zeros(n, bool)
    if gate['reversal_padding_s']:
        for i in reversals:
            reversal |= np.abs(t - t[i]) <= gate['reversal_padding_s']
    low_speed = speed < gate['minimum_speed_fraction_per_s']
    ref = float(np.nanpercentile(flow, COMMON['motion_reference_percentile'])) if len(ids_flow) else 0.0
    low_motion = smooth_flow < gate['motion_floor_fraction'] * ref
    mask = finite & ~wall & ~reversal & ~low_speed & ~low_motion
    reasons = dict(broken_localization=~finite, wall=wall, reversal=reversal, low_speed=low_speed,
        low_motion=low_motion)
    info = dict(active_seconds=duration(mask, t), active_fraction=float(mask.mean()),
        reversal_times_s=[float(t[i]) for i in reversals], motion_reference=ref,
        excluded_seconds_by_reason={k: duration(v, t) for k, v in reasons.items()},
        exclusion_reasons_overlap=True)
    arrays = dict(pool_fraction=smoothed, speed=speed, smooth_flow=smooth_flow, **reasons)
    return (mask, info, arrays)

def support_spans(mask, t):
    """Bridge short holes for frequency fitting only, never for counted duration."""
    support = mask.copy()
    dt = float(np.median(np.diff(t)))
    for a, b in runs(~mask):
        if a > 0 and b < len(mask) and ((b - a) * dt <= COMMON['maximum_fit_gap_s']):
            support[a:b] = True
    return [(a, b) for a, b in runs(support) if (b - a) * dt >= COMMON['minimum_fit_span_s']]

def local_estimates(x, fs):
    """Estimate periodicity in crop motion, not exact hand-entry timing."""
    x = signal.detrend(ndimage.gaussian_filter1d(x, 0.08 * fs))
    if np.std(x) < 1e-08:
        return None
    x = x / np.std(x)
    sample_count = len(x)
    freq, power = signal.periodogram(x, fs=fs, window='hann', nfft=max(2048,
            2 ** int(np.ceil(np.log2(sample_count)))))
    low = max(COMMON['raw_frequency_min_hz'], COMMON['minimum_observed_raw_periods'] / (sample_count / fs))
    band = (freq >= low) & (freq <= COMMON['raw_frequency_max_hz'])
    if not band.any():
        return None
    peak_index = np.flatnonzero(band)[np.argmax(power[band])]
    fft_hz = float(freq[peak_index])
    total = float(power[band].sum())
    concentration = float(power[np.abs(freq - fft_hz) <= COMMON['spectral_peak_half_width_hz']].sum() / max(total,
            1e-12))
    autocorrelation = signal.correlate(x, x, mode='full', method='fft')[sample_count - 1:]
    autocorrelation = autocorrelation / np.arange(sample_count, 0, -1)
    autocorrelation = autocorrelation / max(autocorrelation[0], 1e-12)
    minlag = max(1, int(fs / COMMON['raw_frequency_max_hz']))
    maxlag = min(sample_count - 2, int(fs / low),
        int(sample_count / COMMON['minimum_observed_raw_periods']))
    peaks, _ = signal.find_peaks(autocorrelation[minlag:maxlag + 1], prominence=0.05)
    peaks = peaks + minlag
    acf_hz = None
    acf_quality = 0.0
    if len(peaks):
        peak_lag = int(peaks[np.argmax(autocorrelation[peaks])])
        acf_quality = float(autocorrelation[peak_lag])
        if acf_quality >= COMMON['minimum_autocorrelation']:
            acf_hz = float(fs / peak_lag)
    if concentration < COMMON['minimum_spectral_peak_fraction']:
        fft_hz = None
    return dict(fft_hz=fft_hz, acf_hz=acf_hz, acf_quality=acf_quality, spectral_concentration=concentration,
        freq=freq, power=power, ac=autocorrelation, fs=fs)

def hypothesis(raw, harmonic, est):
    """Resolve 1x/2x frequency hypotheses with the frozen harmonic rule."""
    if raw is None:
        return (None, None)
    factor = 1.0
    if harmonic == '2x':
        factor = 2.0
    if harmonic == 'automatic':
        p = np.interp([raw / 2, raw], est['freq'], est['power'])
        ac = np.interp([est['fs'] / raw, 2 * est['fs'] / raw], np.arange(len(est['ac'])), est['ac'])
        if raw > COMMON['cycle_frequency_max_hz'] or (raw / 2 >= COMMON['cycle_frequency_min_hz'] and p[0] >= COMMON['half_frequency_power_ratio'] * p[1] and (ac[1] >= COMMON['half_frequency_acf_ratio'] * max(ac[0],
                    0))):
            factor = 2.0
    hz = raw / factor
    if not COMMON['cycle_frequency_min_hz'] <= hz <= COMMON['cycle_frequency_max_hz']:
        return (None, factor)
    return (float(hz), factor)

def periodicity(t, flow, mask):
    """Estimate windowed cycle frequencies on supported crop motion.

Short gaps may support a frequency fit but remain excluded from counted time."""
    fs = 1 / np.median(np.diff(t))
    sample_count = len(t)
    names = [f'{estimator_name}_{harmonic_mode}' for estimator_name in ESTIMATORS for harmonic_mode in HARMONICS]
    frequency_estimates = {name: np.full(sample_count, np.nan) for name in names}
    harmonic_factors = {name: [] for name in names}
    evidence = []
    for span_start, span_end in support_spans(mask, t):
        span_ids = np.arange(span_start, span_end)
        good = mask[span_start:span_end] & np.isfinite(flow[span_start:span_end])
        known = span_ids[good]
        if len(known) < 2:
            continue
        x = np.interp(span_ids, known, flow[known])
        centers = list(range(span_start, span_end, max(1, int(COMMON['stride_s'] * fs))))
        estimates = []
        for center in centers:
            start = max(span_start, center - int(COMMON['window_s'] * fs / 2))
            end = min(span_end, center + int(COMMON['window_s'] * fs / 2))
            if (end - start) / fs < COMMON['minimum_fit_span_s'] or mask[start:end].mean() < COMMON['minimum_finite_fraction']:
                estimates.append(None)
                continue
            estimates.append(local_estimates(x[start - span_start:end - span_start], fs))
        for window_index, (center, estimate) in enumerate(zip(centers, estimates)):
            left = span_start if window_index == 0 else (centers[window_index - 1] + center) // 2
            right = span_end if window_index == len(centers) - 1 else (center + centers[window_index + 1]) // 2
            if estimate is None:
                continue
            evidence.append(dict(center_s=float(t[center]), span_start_s=float(t[span_start]),
                    span_end_exclusive_s=float(t[span_end - 1] + 1 / fs), fft_hz=estimate['fft_hz'],
                    acf_hz=estimate['acf_hz'], acf_quality=estimate['acf_quality'],
                    spectral_concentration=estimate['spectral_concentration']))
            for harmonic_mode in HARMONICS:
                acf_frequency, acf_factor = hypothesis(estimate['acf_hz'], harmonic_mode, estimate)
                fft_frequency, fft_factor = hypothesis(estimate['fft_hz'], harmonic_mode, estimate)
                consensus = None
                if acf_frequency is not None and fft_frequency is not None and (abs(acf_frequency - fft_frequency) / max(acf_frequency,
                        fft_frequency) <= COMMON['consensus_relative_disagreement']):
                    consensus = (acf_frequency + fft_frequency) / 2
                for estimator_name, cycle_frequency, factor in [('acf', acf_frequency, acf_factor), ('fft',
                        fft_frequency, fft_factor), ('consensus', consensus, None)]:
                    if cycle_frequency is not None:
                        name = f'{estimator_name}_{harmonic_mode}'
                        frequency_estimates[name][left:right] = cycle_frequency
                        harmonic_factors[name].append(dict(center_s=float(t[center]), factor=factor))
    for rate in frequency_estimates.values():
        rate[~mask] = np.nan
    return (frequency_estimates, dict(windows=evidence, harmonic_decisions=harmonic_factors))
