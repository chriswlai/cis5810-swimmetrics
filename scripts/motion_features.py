"""Canonical swimmer crops and residual-motion features; no pose dependency."""
from pathlib import Path
import hashlib
import cv2, numpy as np
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/real_competition/arm_recovery/fixed_motion_v1'
SETTINGS = dict(frequency_min_hz=0.25, frequency_max_hz=1.2, gaussian_smoothing_s=0.1, butterworth_order=3,
    minimum_continuous_block_s=4.0, minimum_prominence_z=0.5, minimum_peak_distance_period_fraction=0.65,
    alternation_negative_lobe_z=-0.25, matching_tolerance_s=0.4, crop_width_box_factor=1.7,
    crop_height_box_factor=2.2, crop_center_vertical_offset_box_heights=-0.2, resized_width=192,
    resized_height=96, upper_region_fraction=0.55, maximum_frame_gap_s=0.05)

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def track_path(r):
    return ROOT / 'outputs/real_competition/swimmer_localization/clips' / f"{r['segment_number']:03}_{r['segment_id']}" / 'persistent_fusion.npz'

def canonical_directions(boxes, valid):
    """Stabilize travel direction before normalizing swimmer crops."""
    ids = np.flatnonzero(valid)
    if not len(ids):
        return np.ones(len(valid), dtype=np.int8)
    x = np.interp(np.arange(len(valid)), ids, (boxes[ids, 0] + boxes[ids, 2]) / 2)
    x = ndimage.median_filter(x, size=31, mode='nearest')
    velocity = ndimage.uniform_filter1d(np.gradient(x), size=31, mode='nearest')
    direction = np.zeros(len(valid), dtype=np.int8)
    direction[velocity > 0.15] = 1
    direction[velocity < -0.15] = -1
    known = np.flatnonzero(direction)
    if len(known):
        direction[:known[0]] = direction[known[0]]
        for i in range(known[0] + 1, len(direction)):
            if not direction[i]:
                direction[i] = direction[i - 1]
    else:
        direction[:] = 1
    return direction

def extract_one(r):
    """Extract aligned, direction-normalized crop-motion features.

Subtract median crop flow to suppress translation before measuring motion."""
    cv2.setNumThreads(1)
    cid = f"C{r['segment_number']:03}"
    target = OUT / f'{cid}_signals.npz'
    if target.exists():
        return cid + ' cached'
    assert digest(ROOT / r['clip']) == r['clip_sha256']
    track = np.load(track_path(r))
    boxes = track['box_xyxy_native']
    valid = track['valid'].astype(bool)
    times = track['local_timestamp_s']
    frame_count = len(times)
    valid &= np.isfinite(boxes).all(axis=1)
    directions = canonical_directions(boxes, valid)
    median_box_size = np.median(boxes[valid, 2:] - boxes[valid, :2], axis=0)
    width = max(16.0, median_box_size[0] * SETTINGS['crop_width_box_factor'])
    height = max(16.0, median_box_size[1] * SETTINGS['crop_height_box_factor'])
    motion_signals = np.full((frame_count, 4), np.nan)
    clipping = np.full(frame_count, np.nan)
    shifts = np.full((frame_count, 2), np.nan)
    cap = cv2.VideoCapture(str(ROOT / r['clip']))
    previous = None
    previous_direction = None
    examples = []
    for frame_index in range(frame_count):
        ok, frame = cap.read()
        assert ok, (cid, frame_index)
        if not valid[frame_index]:
            previous = None
            continue
        cx, cy = (boxes[frame_index, :2] + boxes[frame_index, 2:]) / 2
        cy += SETTINGS['crop_center_vertical_offset_box_heights'] * median_box_size[1]
        xs = np.linspace(cx - width / 2, cx + width / 2, 192, dtype=np.float32)
        ys = np.linspace(cy - height / 2, cy + height / 2, 96, dtype=np.float32)
        mx, my = np.meshgrid(xs, ys)
        crop = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        clipping[frame_index] = float(np.mean((mx < 0) | (mx >= frame.shape[1]) | (my < 0) | (my >= frame.shape[0])))
        if directions[frame_index] < 0:
            crop = cv2.flip(crop, 1)
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if previous is not None and previous_direction == directions[frame_index] and (times[frame_index] - times[frame_index - 1] <= SETTINGS['maximum_frame_gap_s']):
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            shift = np.median(flow[8:-8, 8:-8], axis=(0, 1))
            shifts[frame_index] = shift
            aligned = cv2.warpAffine(previous, np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32),
                (192, 96), borderMode=cv2.BORDER_REFLECT)
            delta = cv2.absdiff(gray, aligned).astype(float) / 255.0
            residual = np.linalg.norm(flow - shift, axis=2)
            top = int(96 * SETTINGS['upper_region_fraction'])
            left = delta[8:top, 8:96].mean()
            right = delta[8:top, 96:-8].mean()
            motion_signals[frame_index] = [delta[8:-8, 8:-8].mean(), residual[8:-8, 8:-8].mean(),
                delta[8:top, 8:-8].mean(), left - right]
        previous = gray
        previous_direction = directions[frame_index]
        if frame_index in np.linspace(0, frame_count - 1, 12).astype(int):
            tile = cv2.resize(crop, (384, 192))
            cv2.line(tile, (0, int(192 * 0.55)), (384, int(192 * 0.55)), (0, 255, 255), 1)
            cv2.line(tile, (192, 0), (192, int(192 * 0.55)), (255, 255, 0), 1)
            cv2.putText(tile, f'{times[frame_index]:.2f}s dir {directions[frame_index]:+}', (5, 185), 0,
                0.5, (255, 255, 255), 1)
            examples.append(tile)
    assert not cap.read()[0], 'Unexpected extra frames'
    cap.release()
    if examples:
        canvas = np.zeros((192 * 3, 384 * 4, 3), np.uint8)
        for k, tile in enumerate(examples[:12]):
            canvas[k // 4 * 192:(k // 4 + 1) * 192, k % 4 * 384:(k % 4 + 1) * 384] = tile
        cv2.imwrite(str(OUT / f'{cid}_canonical_crops.jpg'), canvas)
    np.savez_compressed(target, raw=motion_signals, local_timestamp_s=times,
        source_timestamp_s=track['source_timestamp_s'], frozen_box_valid=valid, direction=directions,
        crop_clipping_fraction=clipping, median_flow_translation=shifts, median_box_wh=median_box_size,
        crop_wh=np.array([width, height]))
    return f'{cid}: {np.isfinite(motion_signals[:, 0]).sum()}/{frame_count} motion frames'
