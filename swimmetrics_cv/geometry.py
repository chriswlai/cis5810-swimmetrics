import numpy as np
import cv2

def project(points, H):
    """Project image or pool points while rejecting singular coordinates."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(H).T
    out = np.full((len(p), 2), np.nan)
    valid = np.isfinite(q).all(axis=1) & (np.abs(q[:, 2]) > 1e-10)
    out[valid] = q[valid, :2] / q[valid, 2, None]
    return out

def fit_metric(image, world, ransac_px=4.0):
    """Estimate image-to-pool homography using image-space RANSAC residuals."""
    image = np.asarray(image, float)
    world = np.asarray(world, float)
    if len(image) < 4 or len(image) != len(world) or (not np.isfinite([image, world]).all()):
        raise ValueError('Four or more finite correspondences required')
    if np.linalg.matrix_rank(np.column_stack([world, np.ones(len(world))])) < 3:
        raise ValueError('World correspondences are collinear')
    if np.linalg.matrix_rank(np.column_stack([image, np.ones(len(image))])) < 3:
        raise ValueError('Image correspondences are collinear')
    inverse, inliers = cv2.findHomography(world, image, cv2.RANSAC, ransac_px, maxIters=5000,
        confidence=0.999)
    if inverse is None or np.linalg.cond(inverse) > 10000000000.0:
        raise ValueError('Homography is singular or ill conditioned')
    H = np.linalg.inv(inverse)
    return (H / H[2, 2], inliers.reshape(-1).astype(bool))
