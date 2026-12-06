"""Known-course, gap-aware longitudinal analytics. No stroke/pose inference."""
from pathlib import Path
import csv
import numpy as np
import cv2
import trajectory_processing as trajectory_helpers
import persistent_localization as localization
COURSE_YD = 25.0

def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def finite(value):
    return float(value) if np.isfinite(value) else None

def cumulative_distance(t, position):
    """Accumulate supported travel without adding displacement across gaps."""
    cumulative = np.full(len(t), np.nan)
    subtotal = 0.0
    gap_omitted = np.zeros(len(t), bool)
    has_gap = False
    has_previous_run = False
    for run_start, run_end in trajectory_helpers.runs(np.isfinite(position)):
        if has_previous_run:
            has_gap = True
        cumulative[run_start] = subtotal
        if run_end - run_start > 1:
            cumulative[run_start + 1:run_end] = subtotal + np.cumsum(np.abs(np.diff(position[run_start:run_end])))
        subtotal = float(cumulative[run_end - 1])
        gap_omitted[run_start:run_end] = has_gap
        has_previous_run = True
    return (cumulative, gap_omitted)

def analyze(t, boxes, valid, H, lane_id):
    """Map tracked image centers to supported 1D pool-axis metrics.

Only the longitudinal coordinate has a known physical scale; lane indices
are not surveyed transverse distances."""
    image_centers = (boxes[:, :2] + boxes[:, 2:]) / 4
    projected_centers = np.c_[image_centers, np.ones(len(t))] @ H.T
    raw_pool_fraction = projected_centers[:, 0] / projected_centers[:, 2] / 22.86
    fraction, axis_rate, interpolated = trajectory_helpers.trajectory(t, raw_pool_fraction, valid)
    position = fraction * COURSE_YD
    velocity = axis_rate * COURSE_YD
    turns = trajectory_helpers.turn_proxies(t, fraction)
    for e in turns:
        e['closest_position_yd'] = e['closest_axis_fraction'] * COURSE_YD
    directions = np.zeros(len(t), int)
    for run_start, run_end in trajectory_helpers.runs(np.isfinite(position)):
        signs = np.where(axis_rate[run_start:run_end] > 0.01, 1,
            np.where(axis_rate[run_start:run_end] < -0.01, -1, 0))
        known = np.flatnonzero(signs)
        if len(known):
            signs[:known[0]] = signs[known[0]]
            for i in range(known[0] + 1, len(signs)):
                if not signs[i]:
                    signs[i] = signs[i - 1]
        directions[run_start:run_end] = signs
    directed = np.where(directions == 1, position, np.where(directions == -1, COURSE_YD - position, np.nan))
    cumulative, gap_omitted = cumulative_distance(t, position)
    for i in np.flatnonzero(directions[1:] * directions[:-1] < 0) + 1:
        if not any((abs(t[i] - e['closest_reversal_proxy_s']) <= 0.5 for e in turns)):
            velocity[max(0, i - 1):min(len(t), i + 2)] = np.nan
    phase = np.full(len(t), -1, int)
    known = np.flatnonzero((directions != 0) & (fraction > 0.12) & (fraction < 0.88) & (np.abs(axis_rate) > 0.01))
    initial = int(directions[known[0]]) if len(known) else 0
    for i in range(len(t)):
        if not np.isfinite(position[i]) or not directions[i]:
            continue
        completed = sum((e['closest_reversal_proxy_s'] <= t[i] for e in turns))
        expected = initial * (-1) ** completed
        if directions[i] == expected:
            phase[i] = completed
    comparable = (phase >= 0) & np.isfinite(position) & (fraction > 0.12) & (fraction < 0.88)
    split = trajectory_helpers.segment_times(t, fraction)
    segments = []
    for s in split['segments']:
        distance = abs(s['to_axis_fraction'] - s['from_axis_fraction']) * COURSE_YD
        segments.append(dict(lane_id=lane_id, from_axis_yd=s['from_axis_fraction'] * 25,
                to_axis_yd=s['to_axis_fraction'] * 25, direction=s['direction'], start_s=s['start_local_s'],
                end_s=s['end_local_s'], split_s=s['split_s'], distance_yd=distance,
                average_longitudinal_speed_yd_s=distance / s['split_s']))
    checkpoints = []
    for s in split['crossings']:
        i = min(len(t) - 1, int(np.searchsorted(t, s['local_timestamp_s'])))
        phase_id = int(phase[i])
        q = s['axis_fraction'] * 25 if s['direction'] == 1 else (1 - s['axis_fraction']) * 25
        checkpoints.append(dict(lane_id=lane_id, axis_position_yd=s['axis_fraction'] * 25,
                directional_position_yd=q, direction=s['direction'], pass_id=phase_id,
                local_timestamp_s=s['local_timestamp_s']))
    consistency = []
    for direction in [-1, 1]:
        compatible = [s for s in segments if s['direction'] == direction and abs(s['distance_yd'] - 6.25) < 1e-08]
        if compatible:
            values = np.array([s['split_s'] for s in compatible])
            mean = float(values.mean())
            consistency.append(dict(lane_id=lane_id, direction=direction, segment_distance_yd=6.25,
                    n=len(values), mean_segment_time_s=mean, fastest_s=float(values.min()),
                    slowest_s=float(values.max()),
                    coefficient_of_variation_percent=float(100 * values.std(ddof=0) / mean),
                    segments=[dict(**s, deviation_from_mean_s=s['split_s'] - mean) for s in compatible]))
    traversals = []
    for run_start, run_end in trajectory_helpers.runs(np.isfinite(position)):
        for wall, other, direction in [(0.0, 25.0, 1), (25.0, 0.0, -1)]:
            starts = np.flatnonzero(np.isclose(position[run_start:run_end], wall, atol=1e-06)) + run_start
            for start in starts:
                ends = np.flatnonzero(np.isclose(position[start + 1:run_end], other,
                        atol=1e-06)) + start + 1
                if len(ends) and np.all(direction * np.diff(position[start:ends[0] + 1]) >= -0.1):
                    traversals.append(dict(start_s=float(t[start]), end_s=float(t[ends[0]]),
                            traversal_time_s=float(t[ends[0]] - t[start])))
                    break
    monotonicity = []
    for run_start, run_end in trajectory_helpers.runs(comparable):
        same = directions[run_start + 1:run_end] == directions[run_start:run_end - 1]
        backward = directions[run_start + 1:run_end] * np.diff(position[run_start:run_end])
        monotonicity.append(dict(start_s=float(t[run_start]), end_s=float(t[run_end - 1]),
                backward_steps_over_quarter_yard=int(np.sum(same & (backward < -0.25)))))
    return dict(t=t, boxes=boxes, measured=valid, interpolated=interpolated, fraction=fraction,
        position=position, velocity=velocity, speed=np.abs(velocity), direction=directions,
        directed=directed, cumulative=cumulative, gap_omitted=gap_omitted, phase=phase,
        comparable=comparable, turns=turns, segments=segments, checkpoints=checkpoints,
        consistency=consistency, traversals=traversals, monotonicity=monotonicity)

def export_analysis(folder, data, source_offset):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t = data['t']
    np.savez_compressed(folder / 'trajectory_yards.npz', **{k: v for k, v in data.items() if isinstance(v,
                np.ndarray)})
    rows = []
    for i, time in enumerate(t):
        rows.append(dict(frame=i, local_timestamp_s=float(time),
                source_timestamp_s=float(time + source_offset),
                normalized_axis_progress_percent=finite(100 * data['fraction'][i]),
                pool_axis_position_yd=finite(data['position'][i]), direction=int(data['direction'][i]),
                directional_progress_yd=finite(data['directed'][i]),
                cumulative_supported_longitudinal_distance_yd=finite(data['cumulative'][i]),
                gap_distance_omitted=bool(data['gap_omitted'][i]),
                longitudinal_velocity_yd_s=finite(data['velocity'][i]),
                longitudinal_speed_yd_s=finite(data['speed'][i]), measured=bool(data['measured'][i]),
                interpolated=bool(data['interpolated'][i]), observed_pass_id=int(data['phase'][i])))
    write_csv(folder / 'trajectory_yards.csv', rows)
    write_csv(folder / 'segments.csv', data['segments'])
    write_csv(folder / 'checkpoints.csv', data['checkpoints'])
    for name in ['turns', 'segments', 'checkpoints', 'consistency', 'traversals', 'monotonicity']:
        trajectory_helpers.save(folder / (name + '.json'), data[name])
    dt = float(np.median(np.diff(t)))
    support = np.isfinite(data['position'])
    summary = dict(frames=len(t), box_availability=float(data['measured'].mean()),
        trajectory_availability=float(support.mean()),
        speed_availability=float(np.isfinite(data['speed']).mean()),
        interpolated_frames=int(data['interpolated'].sum()), supported_seconds=float(support.sum() * dt),
        longest_continuous_trajectory_s=max((float(t[b - 1] - t[a]) for a,
                b in trajectory_helpers.runs(support)), default=0.0),
        checkpoint_count=len(data['checkpoints']), segment_count=len(data['segments']),
        turn_proxy_count=len(data['turns']), full_25yd_traversals=data['traversals'],
        cumulative_supported_distance_yd=float(data['cumulative'][support][-1]) if support.any() else None,
        unsupported_gap_distance_omitted=bool(data['gap_omitted'].any()), speed_unit='yd/video-second',
        course_length_yd=25.0,
        identity_accuracy='Not quantified; availability is not localization accuracy')
    trajectory_helpers.save(folder / 'summary.json', summary)
    return summary

def lane_polygon(g, lane):
    if lane == 4:
        return np.array(g['lane4_polygon_reference'], float)
    ropes = {int(r['lane_boundary_index']): r for r in g['ropes_bottom_to_top']}

    def intersect(rope, wall):
        p, q = np.asarray(wall, float)
        v = q - p
        z = (rope['a'] * p[0] + rope['b'] - p[1]) / (v[1] - rope['a'] * v[0])
        return p + z * v
    lower = ropes[lane - 1]
    upper = ropes[lane]
    return np.array([intersect(lower, g['walls']['left']), intersect(lower, g['walls']['right']),
            intersect(upper, g['walls']['right']), intersect(upper, g['walls']['left'])])

def localize_lane(video, poly, t, folder):
    """Apply the same motion localizer independently to another lane."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'boxes.npz'
    if target.exists():
        return (np.load(target)['boxes'], np.load(target)['valid'])
    low = np.floor(poly.min(0)).astype(int) - [0, 12]
    high = np.ceil(poly.max(0)).astype(int) + [0, 12]
    x0, y0 = low
    x1, y1 = high
    w = x1 - x0
    h = y1 - y0
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [(poly - low).astype(int)], 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    cap = cv2.VideoCapture(str(video))
    background = []
    for index in np.linspace(0, len(t) - 1, 31).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        assert ok
        small = cv2.resize(frame, (960, 540))
        background.append(cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    bg = np.median(background, axis=0).astype(np.uint8)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    previous = None
    heat = []
    maps = []
    for time in t:
        ok, frame = cap.read()
        assert ok
        small = cv2.resize(frame, (960, 540))
        gray = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, bg).astype(float)
        delta = cv2.absdiff(gray, previous).astype(float) if previous is not None else np.zeros_like(diff)
        if previous is None:
            flow = np.zeros((h, w, 2), np.float32)
        else:
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
            flow -= np.median(flow[mask > 0], axis=0)
        previous = gray
        mag = np.linalg.norm(flow, axis=2)
        motion = diff * np.clip(delta / 8, 0.25, 1)
        flowmotion = mag * np.clip(diff / 15, 0.2, 2)
        motion *= mask > 0
        flowmotion *= mask > 0
        support = np.maximum((mask > 0).sum(0), 1)
        a = cv2.GaussianBlur((motion.sum(0) / support)[None, :], (31, 1), 0)[0]
        b = cv2.GaussianBlur((flowmotion.sum(0) / support)[None, :], (31, 1), 0)[0]
        heat.append(0.6 * localization.standardize(a) + 0.4 * localization.standardize(b))
        maps.append((motion / 18 + flowmotion / 0.6).astype(np.float16))
    cap.release()
    heat = np.array(heat, np.float32)
    path = localization.ridge(heat)
    boxes = np.full((len(t), 4), np.nan)
    size = None
    for i, px in enumerate(path):
        energy = np.array(maps[i], float)
        left = max(0, px - 55)
        right = min(w, px + 56)
        region = energy[:, left:right]
        yy, xx = np.indices(region.shape)
        weights = np.maximum(region - 0.8, 0) * (mask[:, left:right] > 0)
        weight = float(weights.sum())
        if heat[i, px] < 2 or (weights > 0).sum() < 18 or weight < 20:
            continue
        cx = float(np.sum((xx + left) * weights) / weight)
        cy = float(np.sum(yy * weights) / weight)
        cdf = np.cumsum(weights.sum(0)) / weight
        a = left + np.searchsorted(cdf, 0.1)
        b = left + np.searchsorted(cdf, 0.9)
        cdfy = np.cumsum(weights.sum(1)) / weight
        ya = np.searchsorted(cdfy, 0.1)
        yb = np.searchsorted(cdfy, 0.9)
        wh = np.array([float(np.clip(b - a + 12, 36, 110)), float(np.clip(yb - ya + 8, 12, 36))])
        size = wh if size is None else 0.9 * size + 0.1 * wh
        boxes[i] = [cx - size[0] / 2 + x0, cy - size[1] / 2 + y0, cx + size[0] / 2 + x0,
            cy + size[1] / 2 + y0]
    boxes *= 2
    valid = np.isfinite(boxes).all(axis=1)
    np.savez_compressed(target, boxes=boxes, valid=valid, local_timestamp_s=t)
    return (boxes, valid)
