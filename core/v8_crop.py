"""Same eye-aligned, grayscale CNN input for offline and live faces."""
import cv2
import numpy as np


SIZE = 48


def aligned_gray(frame_bgr, landmarks_68):
    pts = np.asarray(landmarks_68, np.float32).reshape(68, 2)
    left, right = pts[36:42].mean(0), pts[42:48].mean(0)
    dx, dy = right - left
    distance = float(np.hypot(dx, dy))
    if not np.isfinite(distance) or distance < 1:
        raise ValueError("Unusable eye landmarks")
    angle = float(np.degrees(np.arctan2(dy, dx)))
    mid = (left + right) / 2
    # Keep eyebrows and both lip corners in view after roll compensation.
    matrix = cv2.getRotationMatrix2D(tuple(map(float, mid)), angle, .365 * SIZE / distance)
    matrix[:, 2] += np.array([.5, .34]) * (SIZE - 1) - mid
    crop = cv2.warpAffine(frame_bgr, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
