"""Lane-constrained motion evidence and persistent-fusion localization."""
from pathlib import Path
import json, time
import cv2, numpy as np
from video_utils import ordered_pts, longest
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/real_competition/swimmer_localization'
METHODS = ['background_components', 'flow_components', 'persistent_fusion']

def dump(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)

def standardize(a):
    """Normalize motion against robust lane statistics to reduce water-background bias."""
    med = np.median(a)
    mad = np.median(np.abs(a - med))
    return np.clip((a - med) / max(mad, 0.15), 0, 8)

def components(signal, mask, threshold):
    """Group motion responses inside the lane ROI into plausible swimmer regions."""
    binary = ((signal > threshold) & (mask > 0)).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
    binary = cv2.dilate(binary, np.ones((3, 5), np.uint8))
    binary &= mask
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    result = []
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if not (12 <= w <= 150 and 4 <= h <= 42 and (area >= 18) and (w / max(h, 1) >= 1.15)):
            continue
        mean = float(signal[labels == k].mean())
        shape = np.exp(-abs(np.log(max(w, 1) / 60)) * 0.3)
        result.append((mean * np.sqrt(area) * shape, np.array([x, y, x + w, y + h], float), centers[k]))
    return result

def ridge(heat):
    """Offline constant-velocity Viterbi path; evidence-gated afterward, never GT."""
    T, W = heat.shape
    grid = np.arange(0, W, 2)
    obs = heat[:, grid]
    N = len(grid)
    vel = np.arange(-3, 4)
    V = len(vel)
    score = np.tile(obs[0, :, None], (1, V))
    back = np.zeros((T, N, V), np.int8)
    x = np.arange(N)
    edge = (x < 25) | (x > N - 26)
    for t in range(1, T):
        new = np.full_like(score, -1000000000.0)
        for j, v in enumerate(vel):
            previous = x - v
            ok = (previous >= 0) & (previous < N)
            safe = np.clip(previous, 0, N - 1)
            transition = score[safe] - 0.3 * (vel - v)[None, :] ** 2
            reverse = (vel * v < 0)[None, :] & ~edge[:, None]
            transition -= reverse * 1.5
            k = transition.argmax(1)
            new[:, j] = transition[np.arange(N), k] + obs[t] - (0.08 if v == 0 else 0)
            new[~ok, j] = -1000000000.0
            back[t, :, j] = k
        score = new - score.max()
    state = np.unravel_index(score.argmax(), score.shape)
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        x, j = state
        path[t] = grid[x]
        if t:
            state = (int(np.clip(x - vel[j], 0, N - 1)), int(back[t, x, j]))
    return path

def work(record):
    """Localize a swimmer using lane-confined motion and temporal persistence.

The path uses future observations, so this is an offline method. A path
alone is not a measured box; current motion evidence must also pass the gate."""
    started = time.monotonic()
    folder = OUT / 'clips' / f"{record['segment_number']:03}_{record['segment_id']}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'results.json').exists():
        return json.loads((folder / 'results.json').read_text())
    geometry = json.loads((ROOT / 'configs/pool_geometry.json').read_text())
    lane_polygon = np.array(geometry['lane4_polygon_reference'], np.float32)
    low = np.floor(lane_polygon.min(0)).astype(int) - [0, 12]
    high = np.ceil(lane_polygon.max(0)).astype(int) + [0, 12]
    x0, y0 = low
    x1, y1 = high
    w = x1 - x0
    h = y1 - y0
    localpoly = lane_polygon - low
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [localpoly.astype(int)], 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    video_path = ROOT / record['clip']
    pts = np.array(ordered_pts(video_path))
    cap = cv2.VideoCapture(str(video_path))
    background = []
    for index in np.linspace(0, len(pts) - 1, 31).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        assert ok
        small = cv2.resize(frame, (960, 540))
        background.append(cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    background_gray = np.median(background, axis=0).astype(np.uint8)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    previous_gray = None
    motion_heat = []
    maps = []
    cc_boxes = {m: [] for m in METHODS[:2]}
    cc_scores = {m: [] for m in METHODS[:2]}
    for t in pts:
        ok, frame = cap.read()
        assert ok
        small = cv2.resize(frame, (960, 540))
        gray = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, background_gray).astype(float)
        delta = cv2.absdiff(gray,
            previous_gray).astype(float) if previous_gray is not None else np.zeros_like(diff)
        if previous_gray is None:
            flow = np.zeros((h, w, 2), np.float32)
        else:
            flow = cv2.calcOpticalFlowFarneback(previous_gray, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
            flow -= np.median(flow[mask > 0], axis=0)
        previous_gray = gray
        flow_magnitude = np.linalg.norm(flow, axis=2)
        difference_motion = diff * np.clip(delta / 8, 0.25, 1)
        flow_motion = flow_magnitude * np.clip(diff / 15, 0.2, 2)
        difference_motion *= mask > 0
        flow_motion *= mask > 0
        for method, signal, threshold in [('background_components', difference_motion, 18),
            ('flow_components', flow_motion, 0.6)]:
            candidates = components(signal, mask, threshold)
            if candidates:
                score, box, center = max(candidates, key=lambda c: c[0])
                cc_boxes[method].append(box)
                cc_scores[method].append(score)
            else:
                cc_boxes[method].append(np.full(4, np.nan))
                cc_scores[method].append(0.0)
        support = np.maximum((mask > 0).sum(0), 1)
        a = difference_motion.sum(0) / support
        b = flow_motion.sum(0) / support
        a = cv2.GaussianBlur(a[None, :], (31, 1), 0)[0]
        b = cv2.GaussianBlur(b[None, :], (31, 1), 0)[0]
        motion_heat.append(0.6 * standardize(a) + 0.4 * standardize(b))
        maps.append((difference_motion / 18 + flow_motion / 0.6).astype(np.float16))
    cap.release()
    motion_heat = np.array(motion_heat, np.float32)
    path_x = ridge(motion_heat)
    boxes = np.full((len(pts), 4), np.nan)
    evidence = np.zeros(len(pts))
    smoothed_size = None
    for i, px in enumerate(path_x):
        evidence[i] = float(motion_heat[i, px])
        energy = np.array(maps[i], float)
        left = max(0, px - 55)
        right = min(w, px + 56)
        region = energy[:, left:right]
        yy, xx = np.indices(region.shape)
        weights = np.maximum(region - 0.8, 0) * (mask[:, left:right] > 0)
        weight = float(weights.sum())
        if evidence[i] < 2 or (weights > 0).sum() < 18 or weight < 20:
            continue
        col = weights.sum(0)
        row = weights.sum(1)
        cx = float(np.sum((xx + left) * weights) / weight)
        cy = float(np.sum(yy * weights) / weight)
        cdf = np.cumsum(col) / max(col.sum(), 1e-09)
        a = left + np.searchsorted(cdf, 0.1)
        b = left + np.searchsorted(cdf, 0.9)
        cdfy = np.cumsum(row) / max(row.sum(), 1e-09)
        ya = np.searchsorted(cdfy, 0.1)
        yb = np.searchsorted(cdfy, 0.9)
        bw = float(np.clip(b - a + 12, 36, 110))
        bh = float(np.clip(yb - ya + 8, 12, 36))
        smoothed_size = np.array([bw,
                bh]) if smoothed_size is None else 0.9 * smoothed_size + 0.1 * np.array([bw, bh])
        boxes[i] = [cx - smoothed_size[0] / 2, cy - smoothed_size[1] / 2, cx + smoothed_size[0] / 2,
            cy + smoothed_size[1] / 2]
    all_boxes = {**{m: np.array(cc_boxes[m]) for m in METHODS[:2]}, 'persistent_fusion': boxes}
    results = []
    for method, candidate_boxes in all_boxes.items():
        candidate_boxes = candidate_boxes + np.array([x0, y0, x0, y0])
        valid = np.isfinite(candidate_boxes).all(1)
        centers = (candidate_boxes[:, :2] + candidate_boxes[:, 2:]) / 2
        steps = np.diff(centers, axis=0)
        pair = valid[1:] & valid[:-1]
        triple = valid[2:] & valid[1:-1] & valid[:-2]
        acc = np.diff(centers, n=2, axis=0)
        jumps = pair & (np.linalg.norm(steps, axis=1) > 40)
        reversals = pair[1:] & pair[:-1] & (steps[1:, 0] * steps[:-1, 0] < 0) & (np.minimum(np.abs(steps[1:,
                        0]), np.abs(steps[:-1, 0])) > 1)
        result = dict(segment_number=record['segment_number'], segment_id=record['segment_id'],
            method=method, frames=len(pts), measured_box_coverage=float(valid.mean()),
            box_availability=float(valid.mean()), prediction_only_frames=0,
            longest_continuous_localization_s=longest(pts, valid),
            median_frame_step_native_px=float(np.median(np.linalg.norm(steps[pair],
                        axis=1)) * 2) if pair.any() else None,
            median_acceleration_native_px=float(np.median(np.linalg.norm(acc[triple],
                        axis=1)) * 2) if triple.any() else None, large_jump_events=int(jumps.sum()),
            direction_reversals_proxy=int(reversals.sum()), obvious_identity_switches=None,
            identity_status='unreviewed; motion boxes do not establish swimmer identity',
            quantitative_gate=bool(valid.mean() >= 0.7 and longest(pts, valid) >= 5),
            runtime_s=time.monotonic() - started)
        np.savez_compressed(folder / (method + '.npz'), box_xyxy_native=candidate_boxes * 2, valid=valid,
            source_timestamp_s=pts + record['source_start_pts_s'], local_timestamp_s=pts,
            motion_evidence=evidence if method == 'persistent_fusion' else np.array(cc_scores[method]),
            analysis_scale=0.5)
        results.append(result)
    np.savez_compressed(folder / 'motion_heatmap.npz', heat=motion_heat, x_offset_analysis=x0,
        path_x=path_x + x0, local_timestamp_s=pts)
    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(folder / 'comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
        float(1 / np.median(np.diff(pts))), (1440, 360))
    sample = set(np.linspace(0, len(pts) - 1, 12).astype(int))
    contacts = []
    for i, t in enumerate(pts):
        ok, frame = cap.read()
        assert ok
        small = cv2.resize(frame, (960, 540))
        panels = []
        for method in METHODS:
            image = small.copy()
            cv2.polylines(image, [lane_polygon.astype(int)], True, (0, 255, 255), 2)
            box = all_boxes[method][i] + [x0, y0, x0, y0]
            if np.isfinite(box).all():
                cv2.rectangle(image, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (0, 255, 0), 2)
            image = cv2.resize(image, (480, 270))
            panel = np.zeros((360, 480, 3), np.uint8)
            panel[:270] = image
            cv2.putText(panel, method, (8, 292), 0, 0.48, (255, 255, 255), 1)
            cv2.putText(panel,
                f"clip {record['segment_number']:03} | {t:.2f}s | " + ('measured' if np.isfinite(box).all() else 'missing'),
                (8, 316), 0, 0.45, (0, 255, 255), 1)
            panels.append(panel)
        image = np.hstack(panels)
        writer.write(image)
        if i in sample:
            contacts.append(image)
    cap.release()
    writer.release()
    cv2.imwrite(str(folder / 'contact_sheet.jpg'), np.vstack([cv2.resize(im, (960,
                        240)) for im in contacts]))
    dump(folder / 'results.json', results)
    return results
