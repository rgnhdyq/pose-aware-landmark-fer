"""Session-local anonymous spatial tracks and independent temporal expression state."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.temporal_analyzer import TemporalExpressionAnalyzer


@dataclass
class FaceTrack:
    track_id: int
    bbox: np.ndarray
    last_seen: float
    analyzer: TemporalExpressionAnalyzer
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    neutral_samples: deque = field(default_factory=lambda: deque(maxlen=240))
    feat: dict = field(default_factory=dict)
    temporal: dict = field(default_factory=dict)
    visible: bool = True


def _center(box):
    return (box[:2] + box[2:]) * .5


def _size(box):
    return np.maximum(box[2:] - box[:2], 1.0)


def _iou(a, b):
    inter = np.prod(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0))
    return float(inter / max(np.prod(_size(a)) + np.prod(_size(b)) - inter, 1.0))


class MultiFaceTracker:
    """One-to-one assignment using predicted position, overlap and scale; no biometric identity or re-ID."""
    def __init__(self, analyzer_factory: Callable[[], TemporalExpressionAnalyzer], max_gap_sec=.65):
        self.analyzer_factory = analyzer_factory
        self.max_gap_sec = max_gap_sec
        self.tracks: dict[int, FaceTrack] = {}
        self.next_id = 1

    def reset(self):
        # A new input/backend must not reuse earlier IDs within the same session.
        self.tracks.clear()

    def update(self, observations, timestamp):
        for track_id, track in list(self.tracks.items()):
            if timestamp - track.last_seen > self.max_gap_sec:
                del self.tracks[track_id]
            else:
                track.visible = False

        candidates = []
        for feature, probs in observations:
            box = np.asarray(feature.get("head_bbox", ()), dtype=float)
            if box.shape == (4,) and np.isfinite(box).all() and np.all(box[2:] > box[:2]):
                candidates.append((feature, probs, box))

        tracks = list(self.tracks.values())
        costs = np.full((len(tracks), len(candidates)), 1e6, dtype=float)
        for i, track in enumerate(tracks):
            dt = max(0., timestamp - track.last_seen)
            shift = track.velocity * min(dt, .25)
            predicted = track.bbox + np.tile(shift, 2)
            for j, (_, _, box) in enumerate(candidates):
                overlap = _iou(predicted, box)
                scale_ratio = max(np.prod(_size(box)) / np.prod(_size(predicted)),
                                  np.prod(_size(predicted)) / np.prod(_size(box)))
                distance = np.linalg.norm(_center(box) - _center(predicted)) / np.linalg.norm(_size(predicted))
                if scale_ratio <= 3 and (overlap >= .10 or distance <= .27):
                    costs[i, j] = (1-overlap)*.65 + distance*.35
        matched = {}
        if costs.size:
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if costs[i, j] < 1e5:
                    matched[j] = tracks[i]

        visible = []
        for j, (feat, probs, box) in enumerate(candidates):
            track = matched.get(j)
            if track is None:
                track = FaceTrack(self.next_id, box, timestamp, self.analyzer_factory())
                self.tracks[track.track_id] = track
                self.next_id += 1
            else:
                dt = max(timestamp - track.last_seen, 1e-3)
                measured = (_center(box)-_center(track.bbox))/dt
                max_velocity = float(np.linalg.norm(_size(box))) * 4
                speed = float(np.linalg.norm(measured))
                if speed > max_velocity:
                    measured *= max_velocity / speed
                track.velocity = track.velocity*.45 + measured*.55
                track.bbox = box
                track.last_seen = timestamp
            track.visible = True
            track.feat = feat
            track.temporal = track.analyzer.update(
                probs, timestamp=timestamp, detected=True,
                geo_metrics=feat.get("geo_metrics"), head_pose=feat.get("head_pose"),
                blendshapes=feat.get("blendshapes"), visible_ratio=feat.get("visible_ratio"),
            )
            visible.append(track)
        for track in self.tracks.values():
            if not track.visible:
                track.neutral_samples.clear()
                track.analyzer.update(None, detected=False, timestamp=timestamp)
        return sorted(visible, key=lambda t: t.track_id)
