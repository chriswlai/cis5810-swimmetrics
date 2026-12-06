"""Trajectory filtering, observed splits and reversal proxies."""
from pathlib import Path
import json
import numpy as np
from scipy import ndimage, signal
SETTINGS = dict(max_interpolated_gap_s=0.2, smoothing_median_frames=5, smoothing_sigma_frames=3,
    wall_zone_fraction=0.12, turn_peak_prominence_fraction=0.03, turn_separation_s=3.0,
    reversal_support_window_s=1.0, minimum_inbound_outbound_change_fraction=0.02,
    departure_from_closest_fraction=0.03, segment_boundaries=[0.25, 0.5, 0.75])

def save(p, d):
    Path(p).write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')

def runs(mask):
    diff = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1))

def trajectory(t, raw, valid):
    """Short bounded-gap interpolation is labeled; long gaps remain missing."""
    y = np.where(valid, raw, np.nan).astype(float)
    interpolated = np.zeros(len(y), bool)
    for a, b in runs(~np.isfinite(y)):
        if a > 0 and b < len(y) and (t[b] - t[a - 1] <= SETTINGS['max_interpolated_gap_s']):
            y[a:b] = np.interp(t[a:b], [t[a - 1], t[b]], [y[a - 1], y[b]])
            interpolated[a:b] = True
    smooth = np.full(len(y), np.nan)
    rate = np.full(len(y), np.nan)
    for a, b in runs(np.isfinite(y)):
        z = ndimage.median_filter(y[a:b], size=SETTINGS['smoothing_median_frames'], mode='nearest')
        z = ndimage.gaussian_filter1d(z, SETTINGS['smoothing_sigma_frames'], mode='nearest')
        smooth[a:b] = z
        if b - a >= 3:
            rate[a:b] = np.gradient(z, t[a:b])
    return (smooth, rate, interpolated)

def turn_proxies(t, y):
    result = []
    dt = float(np.median(np.diff(t)))
    for a, b in runs(np.isfinite(y)):
        if t[b - 1] - t[a] < 3:
            continue
        for wall, oriented in [(0.0, -y[a:b]), (1.0, y[a:b])]:
            peaks, _ = signal.find_peaks(oriented, prominence=SETTINGS['turn_peak_prominence_fraction'],
                distance=max(1, int(SETTINGS['turn_separation_s'] / dt)))
            for p in peaks:
                i = a + int(p)
                d = np.abs(y - wall)
                if d[i] > SETTINGS['wall_zone_fraction']:
                    continue
                before = np.flatnonzero((t >= t[i] - 1) & (t < t[i]) & (np.arange(len(t)) >= a))
                after = np.flatnonzero((t > t[i]) & (t <= t[i] + 1) & (np.arange(len(t)) < b))
                if len(before) < 2 or len(after) < 2:
                    continue
                if d[before[0]] - d[i] < SETTINGS['minimum_inbound_outbound_change_fraction'] or d[after[-1]] - d[i] < SETTINGS['minimum_inbound_outbound_change_fraction']:
                    continue
                inbound = np.arange(max(a, i - int(4 / dt)), i + 1)
                outside = inbound[d[inbound] > SETTINGS['wall_zone_fraction']]
                approach = int(outside[-1] + 1) if len(outside) else None
                outbound = np.arange(i + 1, min(b, i + int(4 / dt) + 1))
                departure = next((int(j) for j in outbound if d[j] - d[i] >= SETTINGS['departure_from_closest_fraction']),
                    None)
                result.append(dict(wall_axis_fraction=wall,
                        approach_s=float(t[approach]) if approach is not None else None,
                        closest_reversal_proxy_s=float(t[i]),
                        departure_proxy_s=float(t[departure]) if departure is not None else None,
                        near_wall_transit_proxy_s=float(t[departure] - t[approach]) if approach is not None and departure is not None else None,
                        closest_axis_fraction=float(y[i]), support_start_s=float(t[a]),
                        support_end_s=float(t[b - 1]), wall_contact_s=None, push_off_s=None,
                        breakout_s=None, timing_error_s=None,
                        status='UNVALIDATED body-center proxies; not wall contact/push-off or true turn duration'))
    return sorted(result, key=lambda r: r['closest_reversal_proxy_s'])

def segment_times(t, y):
    crossings = []
    for i in range(1, len(t)):
        if not np.isfinite(y[i - 1:i + 1]).all() or t[i] - t[i - 1] > SETTINGS['max_interpolated_gap_s']:
            continue
        for u in SETTINGS['segment_boundaries']:
            if y[i - 1] < u <= y[i] or y[i] <= u < y[i - 1]:
                time = float(t[i - 1] + (u - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))
                direction = 1 if y[i] > y[i - 1] else -1
                if any((c['axis_fraction'] == u and c['direction'] == direction and (abs(c['local_timestamp_s'] - time) < 0.5) for c in crossings)):
                    continue
                crossings.append(dict(axis_fraction=u, local_timestamp_s=time, direction=direction))
    crossings.sort(key=lambda r: r['local_timestamp_s'])
    segments = []
    for a, b in zip(crossings, crossings[1:]):
        ids = (t >= a['local_timestamp_s']) & (t <= b['local_timestamp_s'])
        if a['direction'] != b['direction'] or a['axis_fraction'] == b['axis_fraction'] or (not ids.any()) or (not np.isfinite(y[ids]).all()):
            continue
        if abs(b['axis_fraction'] - a['axis_fraction']) > 0.251:
            continue
        segments.append(dict(from_axis_fraction=a['axis_fraction'], to_axis_fraction=b['axis_fraction'],
                start_local_s=a['local_timestamp_s'], end_local_s=b['local_timestamp_s'],
                split_s=b['local_timestamp_s'] - a['local_timestamp_s'], direction=a['direction'],
                distance_m=None, speed_mps=None,
                status='UNVALIDATED normalized-location split; not official timing'))
    return dict(crossings=crossings, segments=segments, lap_time_s=None,
        lap_status='No verified wall-to-wall arrival/departure event; no lap time claimed')
