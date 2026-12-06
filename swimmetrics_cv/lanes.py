"""Color/Hough lane proposals with independent rope acceptance and spatial ordering."""
import cv2
import numpy as np

def rope_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 105, 55), (12, 255, 255)) | cv2.inRange(hsv, (165, 105, 55), (179, 255, 255))
    yellow = cv2.inRange(hsv, (16, 105, 70), (40, 255, 255))
    blue = cv2.inRange(hsv, (108, 110, 55), (135, 255, 255))
    green = cv2.inRange(hsv, (42, 100, 45), (85, 255, 255))
    return red | yellow | blue | green

def detect_lanes(frame, roi=None, y_limits=None, min_coverage=0.32):
    h, w = frame.shape[:2]
    y0, y1 = y_limits or (int(0.2 * h), int(0.95 * h))
    ym = (y0 + y1) / 2
    mask = rope_mask(frame)
    roi_mask = np.zeros((h, w), np.uint8)
    if roi is None:
        roi_mask[:] = 255
    else:
        cv2.fillPoly(roi_mask, [np.asarray(roi, np.int32)], 255)
    roi_mask[:y0] = 0
    roi_mask[y1:] = 0
    mask &= roi_mask
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=35, minLineLength=max(45,
            int((y1 - y0) * 0.12)), maxLineGap=25)
    proposals = []
    for l in [] if lines is None else lines[:, 0]:
        x0, ya, x1, yb = map(float, l)
        if abs(yb - ya) < 40:
            continue
        a = (x1 - x0) / (yb - ya)
        b = x0 - a * ya
        if abs(a) > 1.2:
            continue
        proposals.append(dict(a=a, b=b, x_at_mid=a * ym + b, segment=l.tolist()))
    groups = []
    for p in sorted(proposals, key=lambda p: p['x_at_mid']):
        nearby = [g for g in groups if abs(np.median([q['x_at_mid'] for q in g]) - p['x_at_mid']) < 12 and abs(np.median([q['a'] for q in g]) - p['a']) < 0.06]
        if nearby:
            nearby[0].append(p)
        else:
            groups.append([p])
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    candidates = []
    ys = np.arange(y0, y1)
    pixels_y, pixels_x = np.where(mask > 0)
    for g in groups:
        a = float(np.median([p['a'] for p in g]))
        b = float(np.median([p['b'] for p in g]))
        near = np.abs(pixels_x - (a * pixels_y + b)) < 3
        if near.sum() > 40:
            fitted = cv2.fitLine(np.column_stack([pixels_x[near], pixels_y[near]]).astype(np.float32),
                cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            vx, vy, x, y = fitted
            a = float(vx / vy)
            b = float(x - a * y)
        xs = np.rint(a * ys + b).astype(int)
        inside = (xs >= 0) & (xs < w)
        coverage = float(np.mean(distance[ys[inside], xs[inside]] <= 3)) if inside.any() else 0.0
        accepted = coverage >= min_coverage and inside.mean() > 0.75
        candidates.append(dict(a=a, b=b, x_at_mid=a * ym + b, coverage=coverage, accepted=bool(accepted),
                reason='supported colored rope' if accepted else 'insufficient longitudinal color support',
                proposal_segments=len(g), endpoints=[[a * y0 + b, y0], [a * y1 + b, y1]],
                independently_detected=True))
    candidates.sort(key=lambda c: c['x_at_mid'])
    spacing = np.diff([c['x_at_mid'] for c in candidates if c['accepted']])
    ordinary = spacing[spacing > 25]
    min_spacing = max(18.0, 0.45 * float(np.median(ordinary))) if len(ordinary) else 18.0
    previous = None
    for c in candidates:
        if c['accepted'] and previous is not None and (c['x_at_mid'] - previous['x_at_mid'] < min_spacing):
            loser = c if c['coverage'] <= previous['coverage'] else previous
            loser.update(accepted=False, reason='duplicate rope proposal')
            if loser is previous:
                previous = c
        elif c['accepted']:
            previous = c
    accepted = [c for c in candidates if c['accepted']]
    for i, c in enumerate(accepted):
        c['rope_id'] = i
    vanishing = None
    if len(accepted) >= 3:
        M = np.array([[1, -c['a']] for c in accepted])
        rhs = np.array([c['b'] for c in accepted])
        point, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        residual = np.abs(M @ point - rhs)
        vanishing = dict(point=point.tolist(), median_line_residual_px=float(np.median(residual)),
            note='Least-squares line-family intersection; distant/parallel vanishing points may be unstable')
    return dict(image_size=[w, h], roi=roi, y_limits=[y0, y1], candidates=candidates,
        accepted_rope_count=len(accepted), vanishing_geometry=vanishing,
        lane_boundaries=[dict(left_rope=a['rope_id'], right_rope=b['rope_id'], polygon=[a['endpoints'][0],
                    b['endpoints'][0], b['endpoints'][1], a['endpoints'][1]]) for a, b in zip(accepted,
                accepted[1:])],
        method='HSV color segmentation, Hough proposals, robust line refit, spatial ordering; ROI may be manually selected')

def line_intersection(line, wall):
    (x0, y0), (x1, y1) = wall
    d = np.array([x1 - x0, y1 - y0], float)
    M = np.array([[1, -line['a']], [d[1], -d[0]]])
    return np.linalg.solve(M, [line['b'], d[1] * x0 - d[0] * y0]).tolist()

def overlay(frame, geometry):
    pic = frame.copy()
    for c in sorted(geometry['candidates'], key=lambda c: c['accepted']):
        color = (80, 240, 80) if c['accepted'] else (40, 40, 240)
        a, b = np.round(c['endpoints']).astype(int)
        cv2.line(pic, tuple(a), tuple(b), color, 2 if c['accepted'] else 1)
        if c['accepted']:
            cv2.putText(pic, f"R{c['rope_id']} {c['coverage']:.2f}",
                tuple(np.round(0.3 * a + 0.7 * b).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                cv2.LINE_AA)
    cv2.putText(pic, 'Green: accepted rope | Red: rejected proposal', (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return pic
