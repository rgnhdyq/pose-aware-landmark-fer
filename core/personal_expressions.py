"""Optional, per-track examples of posed expressions. No images or disk storage."""
from __future__ import annotations

from collections import deque

import numpy as np


TARGETS = ("sad", "anger", "disgust", "fear")


def _shape(geo):
    """Scale changes in aligned brow, eye and lip measurements to comparable units."""
    try:
        values = np.array([
            (geo["brow_slope_l"] + geo["brow_slope_r"]) / 2 / .055,
            (geo["brow_inner_h_l"] + geo["brow_inner_h_r"]) / 2 / .075,
            geo["inner_brow_dist"] / .055,
            geo["ear"] / .075,
            geo["smile_curvature"] / .050,
            # Use one opening measurement. Outer height repeats the same jaw motion.
            geo["mar_inner"] / .130,
            geo["mouth_width_ratio"] / .100,
            geo["upper_lip_nose"] / .040,
        ], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() else None


class PersonalExpressions:
    """Nearest example with a neutral reference, distance cutoff and ambiguity check."""

    def __init__(self, neutral_geo=None):
        self.neutral = _shape(neutral_geo) if neutral_geo else None
        self.examples = {}
        self.recent = deque(maxlen=240)

    def register(self, label, now):
        """Use the preceding stable portion of a deliberate pose, never the predicted label."""
        if label not in TARGETS:
            raise ValueError("请选择难过、愤怒、厌恶或害怕")
        if self.neutral is None:
            raise ValueError("请先正对镜头放松 3 秒，点击校准自然脸型")
        samples = [(t, v) for t, v in self.recent if 0 <= now - t <= 1.6]
        if (len(samples) < 6 or samples[-1][0] - samples[0][0] < .9
                or now - samples[-1][0] > .35):
            raise ValueError("请正对镜头，保持目标表情约 2 秒后再试")
        shapes = np.stack([v for _, v in samples])
        center = np.median(shapes, axis=0)
        delta = center - self.neutral
        separation = np.linalg.norm(delta)
        if separation < 1.5 or np.count_nonzero(np.abs(delta) > .5) < 2:
            raise ValueError("与自然脸过于接近，请同时做出眉眼和嘴部动作")
        scatter = np.linalg.norm(shapes - center, axis=1)
        if np.quantile(scatter, .75) > min(1.2, .4 * separation):
            raise ValueError("动作变化较大，请保持同一表情约 2 秒再点")
        if any(np.linalg.norm(center - ref) < 1.4 for name, ref in self.examples.items() if name != label):
            raise ValueError("与已校准的另一表情太相似，请调整动作后再试")
        self.examples[label] = center
        self.recent.clear()

    def observe(self, now, geo, pose, visible_ratio, probs):
        """Collect a short rolling window and blend only an unambiguous close match."""
        if self.neutral is None:
            return probs, None
        if (not pose or not all(abs(pose.get(k, 90)) <= 15 for k in ("yaw", "pitch", "roll"))
                or (visible_ratio is not None and visible_ratio < .10) or not geo):
            self.recent.clear()
            return probs, None
        # Skip a short blink without discarding the entire pose.
        if geo.get("ear", 0) < .09:
            return probs, None
        current = _shape(geo)
        if current is None:
            self.recent.clear()
            return probs, None
        if self.recent and now - self.recent[-1][0] > .35:
            self.recent.clear()
        while self.recent and now - self.recent[0][0] > 1.6:
            self.recent.popleft()
        self.recent.append((now, current))
        if not self.examples:
            return probs, None

        ranked = sorted((np.linalg.norm(current - ref), name) for name, ref in self.examples.items())
        distance, label = ranked[0]
        # The same action may be stronger on a second attempt. Allow that variation
        # only if the brow/eye/lip changes point in a similar direction from rest.
        reference = self.examples[label] - self.neutral
        movement = current - self.neutral
        signal = np.linalg.norm(reference)
        amplitude = np.linalg.norm(movement)
        if not .55 * signal <= amplitude <= 1.65 * signal:
            return probs, None
        if np.dot(reference, movement) < .85 * signal * amplitude:
            return probs, None
        other = amplitude
        if len(ranked) > 1:
            other = min(other, ranked[1][0])
        radius = min(2.0, .7 * other)
        if distance >= radius:
            return probs, None
        # Keep the classifier's relative ranking among the remaining classes.
        weight = .62 * (1 - (distance / radius) ** 2)
        mixed = {k: (1 - weight) * v for k, v in probs.items()}
        mixed[label] += weight
        return mixed, label
