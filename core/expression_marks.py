"""Local, explicit labels for debugging. Called under the inference service lock."""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from core.action_labels import FIVE_NAMES_ZH
from core.classifier import SEVEN_EXPRESSION_CLASSES


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _face_snapshot(track):
    # Whitelist numeric features. Never retain source images, mesh images or another
    # person's data in the saved row. Tracker objects themselves mutate every frame.
    f, t = track.feat, track.temporal
    return {
        "track_id": track.track_id,
        "feature_schema": f.get("feature_schema"),
        "norm_vector": np.asarray(f.get("norm_vector", [])).reshape(-1).copy(),
        "geo_metrics": dict(f.get("geo_metrics") or {}),
        "blendshapes": dict(f.get("blendshapes") or {}),
        **({"baseline_probs": dict(f["baseline_probs"])} if f.get("baseline_probs") else {}),
        **({"motion_probs": dict(f["motion_probs"])} if f.get("motion_probs") else {}),
        **({"branch_probs": {m: dict(f["branch_probs"][m]) for m in ("cnn", "landmarks")}}
           if f.get("branch_probs") else {}),
        "head_pose": dict(f.get("head_pose") or {}),
        "visible_ratio": f.get("visible_ratio"), "head_score": f.get("head_score"),
        "neutral_calibrated": track.analyzer.neutral_baseline is not None,
        "calibrated_expressions": list(track.analyzer.personal.examples),
        **{k: dict(t[k]) for k in ("raw_probs", "calibrated_probs", "smoothed_probs")},
        **{k: t.get(k) for k in ("raw_label", "smooth_label", "smooth_conf", "switch_note",
                                "hold_duration_sec", "calibration_note", "matched_expression",
                                "stability_label", "stability_bonus")},
    }


class ExpressionMarks:
    def __init__(self, directory=None):
        if directory is None:
            directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SSPU-Expression" / "annotations"
        self.path = Path(directory) / f"marks_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.jsonl"
        self.count = 0
        self.frames = deque(maxlen=90)

    def remember(self, frame_id, tracks, **meta):
        now = time.monotonic()
        while self.frames and now - self.frames[0][0] > 2.:
            self.frames.popleft()
        self.frames.append((now, frame_id, meta, {t.track_id: _face_snapshot(t) for t in tracks}, set()))

    def save(self, frame_id, track_id, label, *, selected, paused):
        if type(track_id) is not int or track_id != selected or type(frame_id) is not int:
            return {"ok": False, "message": "人脸或帧号已变化，请重新选择"}
        now = time.monotonic()
        for ts, serial, meta, faces, saved in reversed(self.frames):
            if track_id not in faces or (paused and serial != frame_id) or (not paused and now - ts > 2.):
                break
            if serial != frame_id:
                continue
            if track_id in saved:
                return {"ok": False, "message": "该帧的这张脸已标记，请在下一帧记录"}
            face = faces[track_id]
            # The four-class UI also records the three expressions it cannot predict.
            # Only the five-action UI has a separate annotation vocabulary.
            five = face["raw_probs"].keys() == FIVE_NAMES_ZH.keys()
            choices = FIVE_NAMES_ZH if five else SEVEN_EXPRESSION_CLASSES
            if not isinstance(label, str) or label not in choices:
                return {"ok": False, "message": "请选择该帧可用的标记类别"}
            row = {
                "schema_version": 1, "frame_id": serial, "label": label, **meta, **face,
                "marked_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "paused": paused, "age_ms": round((now - ts) * 1000),
                "raw_correct": label == face["raw_label"], "smooth_correct": label == face["smooth_label"],
            }
            # Calibration belongs to a track. On a shared frame the selected
            # face may have a baseline while another still uses the v7 guard.
            if row.get("blink_guard") and face["neutral_calibrated"]:
                row["blink_guard"] = False
            try:
                line = json.dumps(_json_safe(row), ensure_ascii=False, allow_nan=False)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as out:
                    out.write(line + "\n")
            except (OSError, TypeError, ValueError) as exc:
                return {"ok": False, "message": f"标记保存失败，{exc}"}
            saved.add(track_id)
            self.count += 1
            return {"ok": True, "count": self.count, "message": "已记录当前表情",
                    "raw_label": face["raw_label"], "smooth_label": face["smooth_label"]}
        return {"ok": False, "message": "预览已过期或人脸离开，请等画面更新后再标记"}
