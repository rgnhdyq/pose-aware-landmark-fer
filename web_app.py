"""
web_app.py
现代中文桌面 Web 前端服务（零额外 Web 依赖，纯 Python 标准库 ThreadingHTTPServer + MJPEG 视频流）。
启动后自动以独立桌面窗口模式打开 Edge/Chrome（无浏览器地址栏和标签页干扰），
支持五类表情识别、增强融合与原版对照、长时序波形与表观状态趋势、
本地图片与视频选择、中文路径安全截图及稳定性日志导出。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import subprocess
import threading
import time
import webbrowser
from urllib.parse import unquote
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from core.action_labels import FIVE_CLASSES
from core.classifier import EXPRESSION_CLASSES, EXPRESSION_NAMES_ZH, SEVEN_EXPRESSION_CLASSES, ExpressionClassifier
from core.feature_extractor import (
    CURRENT_DIR,
    IBUG68_CHAINS,
    create_feature_extractor,
    imwrite_unicode,
)
from core.realtime_demo import VIS_COLORS, resolve_default_model_for_backend
from core.temporal_analyzer import TemporalExpressionAnalyzer
from core.multi_face_tracker import MultiFaceTracker
from core.expression_marks import ExpressionMarks
from core.image_input import ImageInput, MAX_IMAGE_BYTES, decode_image

if TYPE_CHECKING:
    from core.fusion_v8 import FusionClassifier
    from core.pout_trial import PoutClassifier

UI_HTML_PATH = CURRENT_DIR / "web_ui" / "index.html"
DEBUG_LOG_PATH = CURRENT_DIR / "outputs" / "debug_live.log"
SEVEN_MODEL_PATHS = {
    "hrffa": CURRENT_DIR/"models"/"deploy_v4_hrffa_seven_svm.pkl",
    "mediapipe": CURRENT_DIR/"models"/"deploy_v4_mp_seven_hgb.pkl",
}
V5_MODEL_PATHS = {b: CURRENT_DIR / "models" / f"deploy_v5_{b}_seven.pkl" for b in SEVEN_MODEL_PATHS}
V6_MODEL_PATH = CURRENT_DIR / "models" / "deploy_v6_mediapipe_seven.pkl"
V7_MODEL_PATH = CURRENT_DIR / "models" / "deploy_v7_mediapipe_seven.pkl"
V8_MODEL_PATH = CURRENT_DIR / "models" / "deploy_v8_fusion_pout.pt"
FUSION_MODES = {"fusion": "双路融合", "landmarks": "仅关键点", "cnn": "仅图像 CNN"}
POUT_MODES = {"fusion": "增强融合", "baseline": "原版融合", "motion": "动作＋坐标",
              "cnn": FUSION_MODES["cnn"], "landmarks": FUSION_MODES["landmarks"]}

FILTER_PRESET_MAP = {
    "ema_hyst": (9, 0.18, 0.12, 3, "EMA(0.18) + 滞回 + 3帧确认"),
    "ma7_hyst": (7, None, 0.12, 3, "滑动均值 MA(7) + 滞回 + 3帧确认"),
    "ma11_hyst": (11, None, 0.14, 4, "滑动均值 MA(11) + 强防抖"),
    "raw": (1, None, 0.0, 1, "关闭平滑 Raw(1)"),
}

SURPRISE_PRESET_MAP = {
    "low": (0.45, "低灵敏度 (0.45，最不易误触惊讶)"),
    "standard": (0.65, "标准 (0.65，推荐)"),
    "high": (1.00, "原始模型 (1.00)"),
}


def _draw_landmarks(
    frame_bgr: np.ndarray,
    feat_res: Dict,
    backend_name: str,
    show_mesh: bool,
    show_bbox: bool,
) -> np.ndarray:
    out = frame_bgr.copy()
    if not feat_res.get("detected"):
        return out
    if show_bbox and "head_bbox" in feat_res:
        x1, y1, x2, y2 = [int(round(v)) for v in feat_res["head_bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (248, 198, 56), 2, cv2.LINE_AA)
    if show_mesh:
        pts = feat_res["landmarks_68"].astype(np.int32)
        vis = feat_res.get("visibility_68", np.full(68, 2, dtype=np.int64))
        for chain, closed in IBUG68_CHAINS:
            idx = chain + ([chain[0]] if closed else [])
            poly = pts[idx].reshape(-1, 1, 2)
            cv2.polylines(out, [poly], False, (160, 225, 195), 1, cv2.LINE_AA)
        for (px, py), v in zip(pts, vis):
            cv2.circle(out, (int(px), int(py)), 2, VIS_COLORS.get(int(v), (0, 255, 255)), -1, cv2.LINE_AA)
    return out


def _draw_track_label(frame, track, show_bbox):
    if not show_bbox:
        return
    x1, y1, _, _ = [int(round(v)) for v in track.bbox]
    x1 = max(0, x1)
    y = max(22, y1)
    info = track.temporal
    text = f"#{track.track_id} {info['smooth_label']} {info['smooth_conf']*100:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .60, 2)
    cv2.rectangle(frame, (x1, y-th-8), (x1+tw+8, y+2), (14, 24, 34), -1)
    cv2.putText(frame, text, (x1+4, y-3), cv2.FONT_HERSHEY_SIMPLEX, .60, (248, 210, 90), 2, cv2.LINE_AA)


@dataclass
class VideoPlayback:
    """Local file only. The displayed frame and the requested frame are distinct."""
    source_id: int
    frame_count: int
    fps: float
    frame_index: int = -1
    target: Optional[int] = None
    ended: bool = False

    @classmethod
    def from_capture(cls, source_id, cap):
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        return cls(source_id, int(round(count)) if np.isfinite(count) and count > 0 else 0,
                   float(fps) if np.isfinite(fps) and fps > 0 else 0.)

    def state(self):
        return dict(source_id=self.source_id, frame_count=self.frame_count, fps=self.fps,
                    frame_index=max(self.frame_index, 0), ended=self.ended,
                    seeking=self.target is not None or self.frame_index < 0)


class InferenceEngineService:
    """后台实时视频采集、双后端推理与时序状态服务。"""

    def __init__(
        self,
        initial_source: str | int | None = 0,
        initial_backend: Optional[str] = None,
        demo_image: Optional[np.ndarray] = None,
        console_debug: bool = False,
        legacy_models: bool = False,
        four_class: bool = False,
        use_v4: bool = False,
        annotation_dir: Optional[Path] = None,
        use_v6: bool = False,
        use_v7: bool = False,
        use_v8: bool = False,
        use_v8_pout: bool = False,
    ):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._playback_wake = threading.Event()

        if use_v8_pout and use_v8:
            raise ValueError("五类增强版和原版不能同时启用")
        self.use_v8_pout = use_v8_pout
        self.use_v8 = use_v8 or use_v8_pout
        self.backend: str = initial_backend or ("mediapipe" if use_v6 or use_v7 or self.use_v8 else "hrffa")
        self.engine: str = "ml"
        self.filter_preset: str = "ema_hyst"
        self.surprise_preset: str = "standard"
        self.show_mesh: bool = True
        self.show_bbox: bool = True
        self.paused: bool = False
        self.console_debug: bool = bool(console_debug)
        self.legacy_models = legacy_models
        self.use_v6 = use_v6
        self.use_v7 = use_v7
        self.fusion_mode = "fusion" if self.use_v8 else None
        if self.use_v8:
            if any((legacy_models, four_class, use_v4, use_v6, use_v7)):
                raise ValueError("v8 五类融合模式不能与其他版本同时启用")
            if self.backend != "mediapipe":
                raise ValueError("v8 五类融合模式仅支持 MediaPipe")
            if use_v8_pout:
                # This checkpoint includes the frozen v8 network for same-frame comparison.
                from core.pout_trial import TRIAL_PATH
                if not TRIAL_PATH.is_file():
                    raise FileNotFoundError(f"缺少五类增强版模型文件 {TRIAL_PATH}")
            elif not V8_MODEL_PATH.is_file():
                raise FileNotFoundError(f"v8 缺少五类融合模型文件 {V8_MODEL_PATH}")
            self.seven_paths = {}
            self.seven_classes = False
        elif use_v6 or use_v7:
            version = "v7" if use_v7 else "v6"
            if use_v4 or legacy_models or four_class or (use_v6 and use_v7):
                raise ValueError(f"{version} 试用模式不能与其他版本同时启用")
            # The trial replaces only MediaPipe. Require both paths before opening a camera.
            self.seven_paths = {"mediapipe": V7_MODEL_PATH if use_v7 else V6_MODEL_PATH,
                                "hrffa": V5_MODEL_PATHS["hrffa"]}
            for backend, path in self.seven_paths.items():
                if not path.is_file():
                    raise FileNotFoundError(f"{version} 试用缺少 {backend} 模型文件 {path}")
            self.seven_classes = True
        else:
            self.seven_paths = (V5_MODEL_PATHS if not use_v4 and all(p.is_file() for p in V5_MODEL_PATHS.values())
                                else SEVEN_MODEL_PATHS)
            if use_v4 and not all(p.is_file() for p in SEVEN_MODEL_PATHS.values()):
                raise FileNotFoundError("缺少 v4 七类对照模型")
            self.seven_classes = not legacy_models and not four_class and all(p.is_file() for p in self.seven_paths.values())
        self._active_classes = list(FIVE_CLASSES if self.use_v8 else
                                    SEVEN_EXPRESSION_CLASSES if self.seven_classes else EXPRESSION_CLASSES)

        self._source: str | int | None = initial_source
        self._demo_image: Optional[np.ndarray] = demo_image
        self._pending_backend: Optional[str] = None
        self._pending_source: Optional[Tuple[str | int | None]] = None
        self._generation = 0
        self._source_id = 1
        self._video: Optional[VideoPlayback] = None
        self._image: Optional[ImageInput] = None
        self._image_ready = False
        self._image_revision = 0
        self._image_face_index = 0
        # Keep only the last unannotated v8 camera/demo input in memory so a
        # paused comparison uses the same frame and the same landmark positions.
        self._v8_still = None
        self._reclassify_still = False
        self._neutral_samples: Deque[Tuple[float, Dict, Dict]] = deque(maxlen=240)

        self._extractors: Dict[str, object] = {}
        self._classifiers: Dict[str, ExpressionClassifier | FusionClassifier | PoutClassifier] = {}
        self.analyzer = TemporalExpressionAnalyzer(
            classes=self._active_classes,
            window_size=9,
            ema_alpha=0.18,
            hysteresis_margin=0.12,
            confirm_frames=3,
            surprise_scale=0.65,
            trend_window_sec=15.0,
            dynamic_weight=not self.use_v8,
        )

        self._blank_analyzer = self.analyzer
        self._blank_samples = self._neutral_samples
        self._tracker = MultiFaceTracker(self._new_analyzer)
        self._visible_tracks = []
        self._selected_track_id = None
        self.max_faces = 4
        self._frame_serial = 0
        self._marks = ExpressionMarks(annotation_dir)
        self.neutral_guard = not (use_v6 or use_v7 or self.use_v8)

        self._debug_lines: Deque[str] = deque(maxlen=40)
        self._last_debug_ts: float = 0.0
        DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DEBUG_LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(f"\n# SSPU Exp5 Live Debug Log - Started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        self._preview_input: Optional[np.ndarray] = None
        self._overlay_revision = 0
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_feat: Dict = {"detected": False}
        self._latest_temporal: Dict = self.analyzer.update(None, detected=False)
        self._fps: float = 0.0
        self._status: str = "初始化中..."
        self._model_tag: str = "加载中..."

        self._logging: bool = False
        self._log_records: List[Dict] = []

        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _supports_guard(self):
        return (not (self.use_v6 or self.use_v7) and self.seven_classes and self.seven_paths == V5_MODEL_PATHS
                and self.backend == "mediapipe" and self.engine == "ml")

    def _v7_active(self) -> bool:
        return self.use_v7 and self.seven_classes and self.backend == "mediapipe" and self.engine == "ml"

    def _blink_guard_enabled(self, analyzer: TemporalExpressionAnalyzer) -> bool:
        return self._v7_active() and self.filter_preset != "raw" and analyzer.neutral_baseline is None

    def _new_analyzer(self) -> TemporalExpressionAnalyzer:
        a = self._blank_analyzer
        if self._image is not None:
            return TemporalExpressionAnalyzer(
                classes=self._active_classes, window_size=1, ema_alpha=None,
                hysteresis_margin=0., confirm_frames=1, dynamic_weight=False, single_frame=True)
        return TemporalExpressionAnalyzer(
            classes=self._active_classes, window_size=a.window_size, ema_alpha=a.ema_alpha,
            hysteresis_margin=a.hysteresis_margin, confirm_frames=a.confirm_frames,
            surprise_scale=a.surprise_scale, trend_window_sec=a.trend_window_sec,
            dynamic_weight=a.dynamic_weight,
            neutral_guard=self.neutral_guard and self._supports_guard(),
            blink_guard=self._v7_active(),
        )

    def _all_analyzers(self):
        return [self._blank_analyzer, *(t.analyzer for t in self._tracker.tracks.values())]

    def _select_track_locked(self, track_id=None, infer_ms=0.0):
        visible = {t.track_id: t for t in self._visible_tracks}
        if track_id not in visible:
            track_id = min(visible) if visible else None
        self._selected_track_id = track_id
        track = visible.get(track_id)
        if track is None:
            self.analyzer = self._blank_analyzer
            self._neutral_samples = self._blank_samples
            self._latest_feat = {"detected": False, "infer_ms": infer_ms}
            self._latest_temporal = self.analyzer.update(None, detected=False)
        else:
            self.analyzer = track.analyzer
            self._neutral_samples = track.neutral_samples
            self._latest_feat = track.feat
            self._latest_temporal = track.temporal

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        if self._logging:
            self.toggle_logging()
        self._stop_event.set()
        self._playback_wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _get_backend_pair(self, b_name: str):
        if self.use_v8 and b_name != "mediapipe":
            raise ValueError("v8 五类融合模式仅支持 MediaPipe")
        if b_name not in self._extractors:
            kwargs = {"detect_every": 3} if b_name == "hrffa" else {"max_faces": self.max_faces}
            self._extractors[b_name] = create_feature_extractor(b_name, static_mode=False, **kwargs)
        if self.use_v8 and b_name not in self._classifiers:
            if self.use_v8_pout:
                from core.pout_trial import PoutClassifier, TRIAL_PATH
                classifier = PoutClassifier(TRIAL_PATH)
            else:
                from core.fusion_v8 import FusionClassifier
                classifier = FusionClassifier(V8_MODEL_PATH)
            if list(classifier.classes) != FIVE_CLASSES:
                raise ValueError(f"v8 权重类别顺序不符，期望 {FIVE_CLASSES}")
            self._classifiers[b_name] = classifier
        if b_name not in self._classifiers:
            if self.legacy_models:
                legacy = "deploy_hrffa_svm.pkl" if b_name == "hrffa" else "deploy_mp_fused_hgb.pkl"
                resolved = CURRENT_DIR / "models" / legacy
                if not resolved.exists():
                    raise FileNotFoundError(resolved)
            elif self.seven_classes:
                resolved = self.seven_paths[b_name]
            else:
                resolved = resolve_default_model_for_backend(b_name)
            self._classifiers[b_name] = ExpressionClassifier(model_path=resolved)
        return self._extractors[b_name], self._classifiers[b_name]

    def _open_capture(self, src: str | int) -> Optional[cv2.VideoCapture]:
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(src)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
            cap.release()
            return None
        cap = cv2.VideoCapture(str(src))
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _make_placeholder_jpeg(self, text: str) -> bytes:
        # BGR equivalent of --bg-preview. Only the empty preview is drawn here.
        canvas = np.full((480, 640, 3), (249, 242, 237), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), _ = cv2.getTextSize(text, font, .72, 2)
        cv2.putText(canvas, text, ((640 - width) // 2, (480 + height) // 2),
                    font, .72, (119, 91, 69), 2, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes()

    def _clear_frame_locked(self, status: str, *, reset_tracker_state: bool = True) -> None:
        """Clear stale UI and temporal data; caller holds _lock."""
        self._image_ready = False
        self._preview_input = None
        self._latest_frame_bgr = None
        self._v8_still = None
        self._reclassify_still = False
        self._latest_jpeg = self._make_placeholder_jpeg("Waiting for valid frame")
        self._latest_feat = {"detected": False}
        self._fps = 0.0
        self._status = status
        self._tracker.reset()
        self._marks.frames.clear()
        self._visible_tracks = []
        self._selected_track_id = None
        self.analyzer = self._blank_analyzer
        self._neutral_samples = self._blank_samples
        self._neutral_samples.clear()
        if reset_tracker_state:
            self.analyzer.clear_neutral_baseline()
        self.analyzer.reset_all()
        self._latest_temporal = self.analyzer.update(None, detected=False)

    def _register_capture_locked(self, cap):
        if self._pending_source is not None or self._image is not None:
            return
        self._video = (VideoPlayback.from_capture(self._source_id, cap)
                       if cap is not None and isinstance(self._source, str) else None)
        self._status = ("运行中" if cap is not None else "无法打开视频文件"
                        if isinstance(self._source, str) else "未检测到摄像头，可打开图片或本地视频")

    def _render_locked(self, frame, backend, tracks):
        # _draw_landmarks returns a copy. Retain the undrawn input for paused previews.
        rendered = frame
        if self.show_mesh or self.show_bbox:
            for track in tracks:
                rendered = _draw_landmarks(rendered, track.feat, backend,
                                           show_mesh=self.show_mesh, show_bbox=self.show_bbox)
                _draw_track_label(rendered, track, self.show_bbox)
        ok, jpg = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok:
            self._preview_input = frame
            self._latest_frame_bgr = rendered
            self._latest_jpeg = jpg.tobytes()
        return ok

    def _refresh_paused_video_locked(self):
        # Changing the analysis backend on a paused file must not consume the next frame.
        if self._video and self.paused and self._video.target is None:
            self._video.target = max(0, self._video.frame_index)
        self._playback_wake.set()

    def _record_neutral_sample_locked(self, res: Dict, probs: Dict, samples=None) -> None:
        if samples is None:
            samples = self._neutral_samples
        now = time.monotonic()
        while samples and now - samples[0][0] > 3.0:
            samples.popleft()
        geo = res.get("geo_metrics") or {}
        pose = res.get("head_pose") or {}
        bs = res.get("blendshapes") or {}
        if (abs(float(pose.get("yaw", 99))) > 15 or abs(float(pose.get("pitch", 99))) > 15
                or abs(float(pose.get("roll", 99))) > 15 or res.get("visible_ratio", 0) < (0.70 if res.get("backend") == "mediapipe" else 0.10)
                or geo.get("ear", 0) < 0.16 or geo.get("mar_inner", 1) > 0.09
                or max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0)) > 0.5):
            return
        if not probs or not all(np.isfinite(float(v)) for v in probs.values()):
            return
        samples.append((now, dict(probs), dict(geo)))

    # Batches contain at most four faces. Avoid launching an OpenMP team per tree.
    @threadpool_limits.wrap(limits=1, user_api="openmp")
    def _loop(self) -> None:
        active_backend = self.backend
        cap: Optional[cv2.VideoCapture] = None
        try:
            with self._lock:
                self._status = f"加载 {active_backend.upper()} 模型..."
            extractor, classifier = self._get_backend_pair(active_backend)
            m_name = Path(classifier.model_path).name if classifier.model_path else "无权重"
            with self._lock:
                self._model_tag = f"{active_backend.upper()} · {m_name}"

            if classifier.model is None:
                raise RuntimeError("ML model unavailable")
            if self._demo_image is None and self._image is None and self._source is not None:
                cap = self._open_capture(self._source)
                with self._lock:
                    self._register_capture_locked(cap)
            else:
                with self._lock:
                    if self._image is None:
                        self._status = ("运行中（演示帧）" if self._demo_image is not None
                                        else "点击打开图片，或按 Ctrl+V 粘贴图片")
                        if self._demo_image is None:
                            self._latest_jpeg = self._make_placeholder_jpeg("Open image / Ctrl+V")

            fps = 0.0
            f_cnt = 0
            t0 = time.perf_counter()
            decoder_next = 0

            while not self._stop_event.is_set():
                with self._lock:
                    generation = self._generation
                    req_b = self._pending_backend
                    self._pending_backend = None
                    req_s = self._pending_source
                    self._pending_source = None
                    use_ml = self.engine == "ml"
                    fusion_mode = self.fusion_mode

                if req_b is not None and req_b != active_backend:
                    try:
                        with self._lock:
                            self._status = f"切换 {req_b.upper()} 中..."
                        next_extractor, next_classifier = self._get_backend_pair(req_b)
                        if next_classifier.model is None:
                            raise RuntimeError("ML model unavailable")
                        extractor, classifier = next_extractor, next_classifier
                        active_backend = req_b
                        if hasattr(extractor, "reset_tracker"):
                            extractor.reset_tracker()
                        m_name = Path(classifier.model_path).name if classifier.model_path else "无权重"
                        with self._lock:
                            self.backend = active_backend
                            if active_backend == "hrffa":
                                self.engine = "ml"
                                use_ml = True
                                self._active_classes = list(SEVEN_EXPRESSION_CLASSES if self.seven_classes else EXPRESSION_CLASSES)
                                self._blank_analyzer.classes = list(self._active_classes)
                            self._model_tag = f"{active_backend.upper()} · {m_name}"
                            self._status = "运行中"
                    except Exception as exc:
                        with self._lock:
                            self._status = f"切换失败: {exc}"
                            # Keep active backend and its actual model on failure.

                if req_s is not None:
                    new_src = req_s[0]
                    if cap is not None:
                        cap.release()
                    self._source = new_src
                    self._demo_image = None
                    if hasattr(extractor, "reset_tracker"):
                        extractor.reset_tracker()
                    # A queued None releases the previous stream for an in-memory image.
                    cap = self._open_capture(new_src) if new_src is not None else None
                    decoder_next = 0
                    f_cnt, fps, t0 = 0, 0.0, time.perf_counter()
                    with self._lock:
                        self._register_capture_locked(cap)

                with self._lock:
                    if self._generation != generation:
                        continue
                    self._playback_wake.clear()
                    video = self._video
                    photo = self._image
                    target = video.target if video else None
                    paused = self.paused
                    still = self._v8_still if paused and self._reclassify_still else None
                    preview = (still is not None or (photo is not None and not self._image_ready)
                               or (video is not None and (target is not None or video.frame_index < 0)))
                    index = (target if target is not None else video.frame_index + 1) if video else None

                if paused and not preview:
                    self._playback_wake.wait(.1)
                    continue

                frame_begin = time.perf_counter()
                if still is not None:
                    frame, faces, infer_ms, captured_at = still
                elif photo is not None:
                    frame = photo.frame
                elif self._demo_image is not None:
                    frame = self._demo_image.copy()
                    time.sleep(0.035)
                else:
                    if cap is None:
                        if self._source is not None:
                            with self._lock:
                                if generation == self._generation:
                                    self._latest_jpeg = self._make_placeholder_jpeg("Open image / video")
                        self._playback_wake.wait(.15)
                        continue
                    # Only this worker touches VideoCapture. Reposition after a seek or
                    # a pause that arrived while the following frame was in inference.
                    if video and index != decoder_next:
                        try:
                            positioned = cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                        except cv2.error:
                            positioned = False
                        decoder_next = -1
                    else:
                        positioned = True
                    ret, frame = cap.read() if positioned else (False, None)
                    if video:
                        decoder_next = index + 1 if ret else -1
                        if not ret:
                            with self._lock:
                                if self._generation != generation:
                                    continue
                                video.target = None
                                self.paused = True
                                if video.frame_index < 0:
                                    self._video = None
                                    self.paused = False
                                    self._clear_frame_locked("无法解码视频")
                                    cap.release()
                                    cap = None
                                elif target is not None or not positioned:
                                    self._status = "无法定位到该帧，请尝试其他位置"
                                else:
                                    video.ended = True
                                    video.frame_count = video.frame_index + 1
                                    self._status = "视频播放结束"
                            continue
                        if target is not None:
                            if hasattr(extractor, "reset_tracker"):
                                extractor.reset_tracker()
                            f_cnt, fps, t0 = 0, 0.0, time.perf_counter()
                    if not ret:
                        with self._lock:
                            if self._generation == generation:
                                self._clear_frame_locked("无法读取摄像头画面")
                        if hasattr(extractor, "reset_tracker"):
                            extractor.reset_tracker()
                        cap.release()
                        cap = None
                        time.sleep(0.05)
                        continue
                    if isinstance(self._source, int):
                        frame = cv2.flip(frame, 1)

                if still is None:
                    captured_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                    if active_backend == "hrffa":
                        faces, infer_ms = extractor.process_faces(frame, max_faces=self.max_faces)
                    else:
                        faces, infer_ms = extractor.process_faces(frame)
                if self.use_v8:
                    extraction_ms = infer_ms
                    started = time.perf_counter()
                    predictions = classifier.predict_many(faces, frame_bgr=frame, mode=fusion_mode)
                    infer_ms += (time.perf_counter() - started) * 1000
                else:
                    predictions = classifier.predict_many(faces, use_ml_model=use_ml)
                observations = [(face, pred[2]) for face, pred in zip(faces, predictions)]
                with self._lock:
                    if self._generation != generation or (self.paused and not preview):
                        continue
                    if target is not None:
                        self._clear_frame_locked("运行中")
                    # Publish scores, JPEG, selected face and serial together. Never mark a newer
                    # inference result under the serial of a previously displayed image.
                    # A paused file has no missing frames, even after a long pause.
                    # Use the clip clock for tracking, hold durations and trends.
                    frame_ts = index / video.fps if video and video.fps else time.time()
                    visible = self._tracker.update(observations, timestamp=frame_ts)
                    for track in visible:
                        if self.use_v8:
                            track.feat["infer_ms"] = infer_ms
                        elif photo is None:
                            self._record_neutral_sample_locked(track.feat, track.temporal["raw_probs"], track.neutral_samples)
                    self._visible_tracks = visible
                    if photo is not None and visible:
                        self._selected_track_id = visible[min(self._image_face_index, len(visible)-1)].track_id
                    self._select_track_locked(self._selected_track_id, infer_ms)
                    res, t_res = self._latest_feat, self._latest_temporal
                    debug_track_id = self._selected_track_id

                    ok = self._render_locked(frame, active_backend, visible)
                    f_cnt += 1
                    if f_cnt >= 8:
                        now = time.perf_counter()
                        fps = f_cnt / max(now - t0, 1e-6)
                        f_cnt = 0
                        t0 = now

                    if self._status in ("无法读取摄像头画面", "视频播放结束", "正在切换分类引擎", "画面编码失败，正在重试"):
                        self._status = "运行中"
                    if not ok:
                        self._clear_frame_locked("画面编码失败，正在重试")
                        continue
                    if self.use_v8 and video is None:
                        self._v8_still = (frame, faces, extraction_ms, captured_at)
                        self._reclassify_still = False
                        self._status = "已暂停" if self.paused else "运行中（演示帧）" if self._demo_image is not None else "运行中"
                    if photo is not None:
                        self._image_ready = True
                        self._status = "图片识别完成" if visible else "图片中未检测到人脸，请换一张清晰的正脸照片"
                    self._fps = 0. if photo is not None else fps
                    self._frame_serial += 1
                    frame_meta = {"fusion_mode": fusion_mode} if self.use_v8 else {}
                    if self.use_v8_pout:
                        frame_meta["v8_pout_active"] = True
                    if video:
                        video.frame_index = index
                        video.target = None
                        video.ended = video.frame_count > 0 and index >= video.frame_count - 1
                        if video.ended:
                            self.paused = True
                        self._status = "视频播放结束" if video.ended else "已暂停" if self.paused else "运行中"
                        frame_meta.update(video_frame_index=index, video_fps=video.fps,
                                          video_time_sec=round(frame_ts, 4) if video.fps else None)
                    blink_guard = self._blink_guard_enabled(self.analyzer)
                    self._marks.remember(
                        self._frame_serial, visible, **frame_meta,
                        captured_at=captured_at,
                        backend=active_backend, model_tag=self._model_tag, engine=self.engine,
                        source="image" if photo is not None else "demo" if self._demo_image is not None else "camera" if isinstance(self._source, int) else "video",
                        filter_preset="raw" if photo is not None else self.filter_preset, surprise_preset=self.surprise_preset,
                        neutral_guard=photo is None and self.neutral_guard and self._supports_guard() and self.filter_preset != "raw",
                        blink_guard=photo is None and self._v7_active() and self.filter_preset != "raw",
                        dynamic_weight=self.analyzer.dynamic_weight and self.filter_preset != "raw"
                                       and self.engine == "ml" and self.seven_classes,
                        fps=round(fps, 2), infer_ms=round(infer_ms, 2),
                    )
                    if self._logging and photo is None:
                        for track in visible or [None]:
                            fr = track.feat if track else {"detected": False, "infer_ms": infer_ms}
                            tr = track.temporal if track else self._blank_analyzer.update(None, detected=False)
                            pose = fr.get("head_pose") or {}
                            self._log_records.append({
                                **frame_meta,
                                "frame_index": self._frame_serial, "track_id": track.track_id if track else None,
                                "ts": round(time.time(), 3), "backend": active_backend, "detected": bool(track),
                                "model_tag": self._model_tag, "engine": self.engine,
                                "blink_guard": self._blink_guard_enabled(track.analyzer) if track else False,
                                "calibration_note": tr.get("calibration_note", "none"),
                                "raw_pred": tr["raw_label"], "pred": tr["smooth_label"], "conf": round(float(tr["smooth_conf"]), 4),
                                "stability_bonus": tr.get("stability_bonus", 0.),
                                "matched_expression": tr.get("matched_expression"), "switch_note": tr["switch_note"],
                                "hold_sec": tr["hold_duration_sec"], "trend_code": tr["trend"]["trend_code"],
                                **({"raw_probs": tr["raw_probs"], "smoothed_probs": tr["smoothed_probs"]}
                                   if self.use_v8 else {"valence": tr["trend"]["apparent_valence"]}),
                                "yaw": round(float(pose.get("yaw",0)),2),
                                "pitch": round(float(pose.get("pitch",0)),2), "roll": round(float(pose.get("roll",0)),2),
                                "visible_ratio": round(float(fr.get("visible_ratio",0)),4), "infer_ms": round(infer_ms,2),
                            })

                # 实时调试日志：每次标签切换或每隔 0.5 秒记录一次原始概率、校准概率与几何指标
                now_wall = time.time()
                if t_res.get("switched") or (now_wall - self._last_debug_ts >= 0.5):
                    self._last_debug_ts = now_wall
                    ts_str = time.strftime("%H:%M:%S", time.localtime(now_wall))
                    if self.use_v8 and res["detected"]:
                        raw = " ".join(f"{c}:{t_res['raw_probs'][c]:.3f}" for c in FIVE_CLASSES)
                        smooth = " ".join(f"{c}:{t_res['smoothed_probs'][c]:.3f}" for c in FIVE_CLASSES)
                        line = (f"{ts_str} | MEDIAPIPE | #ID={debug_track_id} | {t_res['switch_note']} | "
                                f"raw[{raw}] -> sm[{smooth}] | label={t_res['smooth_label']} | infer={infer_ms:.1f}ms")
                    elif res["detected"]:
                        rp = t_res.get("raw_probs", {})
                        sp = t_res.get("smoothed_probs", {})
                        geo = res.get("geo_metrics", {})
                        pose = res.get("head_pose", {})
                        bs = res.get("blendshapes") or {}
                        bs_tag = ""
                        if bs:
                            mf = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
                            mp = bs.get("mouthPucker", 0.0)
                            ld = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))
                            bs_tag = f" fr={mf:.2f} pout={mp:.2f} lkD={ld:.2f}"
                        else:
                            bs_tag = f" mw={geo.get('mouth_width_ratio',0):.2f}"
                        line = (
                            f"{ts_str} | {active_backend.upper():9s} | {t_res['switch_note']:30s} | #ID={debug_track_id} | "
                            f"sm={t_res['smooth_label']:8s}({t_res['smooth_conf']*100:4.1f}%) | "
                            f"raw[N:{rp.get('neutral',0):.2f} Sm:{rp.get('smile',0):.2f} Su:{rp.get('surprise',0):.2f} Sa:{rp.get('sad',0):.2f}] -> "
                            f"sm[N:{sp.get('neutral',0):.2f} Sm:{sp.get('smile',0):.2f} Su:{sp.get('surprise',0):.2f} Sa:{sp.get('sad',0):.2f}] | "
                            + (f"extra raw[A:{rp.get('anger',0):.2f} D:{rp.get('disgust',0):.2f} F:{rp.get('fear',0):.2f}] sm[A:{sp.get('anger',0):.2f} D:{sp.get('disgust',0):.2f} F:{sp.get('fear',0):.2f}] | " if "anger" in rp else "")
                            +
                            f"marIn={geo.get('mar_inner',0):.3f} ear={geo.get('ear',0):.3f} brow={geo.get('brow_eye_dist',0):.3f} curv={geo.get('smile_curvature',0):+.3f}{bs_tag} | "
                            f"bonus={t_res.get('stability_bonus', 0):.3f} yaw={pose.get('yaw',0):+5.1f} pitch={pose.get('pitch',0):+5.1f} | {t_res.get('calibration_note','')}"
                        )
                    else:
                        line = f"{ts_str} | {active_backend.upper():9s} | no_face | infer={res.get('infer_ms',0):.1f}ms"
                    if self.use_v7:
                        line += f" | blink_guard={'on' if blink_guard else 'off'}"
                    if self.use_v8:
                        line += f" | fusion_mode={fusion_mode}"
                    line += f" | model={m_name if use_ml else 'rules'}"
                    with self._lock:
                        self._debug_lines.append(line)
                        print_console = self.console_debug
                    try:
                        with DEBUG_LOG_PATH.open("a", encoding="utf-8") as lf:
                            lf.write(line + "\n")
                    except OSError:
                        pass
                    if print_console:
                        print(f"[DEBUG] {line}", flush=True)

                if video and video.fps:
                    self._playback_wake.wait(max(0., 1. / video.fps - (time.perf_counter() - frame_begin)))
        except Exception as exc:
            with self._lock:
                self._video = None
                self._clear_frame_locked(f"运行失败: {exc}")
        finally:
            if cap is not None:
                cap.release()
            for ex in self._extractors.values():
                try:
                    ex.close()
                except Exception:
                    pass

    # ---------------- API 方法 ----------------
    def get_jpeg(self) -> bytes:
        with self._lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
        return self._make_placeholder_jpeg("Initializing Model...")

    def mark_expression(self, track_id, label, frame_id) -> Dict:
        with self._lock:
            return self._marks.save(frame_id, track_id, label, selected=self._selected_track_id,
                                    paused=self.paused)

    def get_state(self, *, include_frame=False) -> Dict:
        with self._lock:
            feat = self._latest_feat
            t_res = self._latest_temporal
            classes, mat = self.analyzer.get_timeline_series(max_points=90)
            pose = feat.get("head_pose", {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}) if feat.get("detected") else {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
            return {
                "frame_id": self._frame_serial,
                "video": self._video.state() if self._video else None,
                "image": ({"source_id": self._source_id, "name": self._image.name,
                           "width": self._image.width, "height": self._image.height,
                           "ready": self._image_ready, "revision": self._image_revision}
                          if self._image is not None else None),
                "show_mesh": self.show_mesh, "show_bbox": self.show_bbox,
                "overlay_revision": self._overlay_revision,
                **({"frame_jpeg": base64.b64encode(self._latest_jpeg).decode("ascii")
                    if self._latest_jpeg else None} if include_frame else {}),
                "annotation_count": self._marks.count, "annotation_path": str(self._marks.path),
                "dynamic_weight": self.analyzer.dynamic_weight,
                "neutral_guard": self.neutral_guard,
                "guard_available": self._supports_guard() and self.filter_preset != "raw",
                "v6_active": self.use_v6 and self.backend == "mediapipe" and self.engine == "ml",
                "v7_active": self._v7_active(),
                "v8_active": self.use_v8,
                "v8_pout_active": self.use_v8_pout,
                "fusion_mode": self.fusion_mode,
                "blink_guard": self._blink_guard_enabled(self.analyzer),
                "calibration_note": t_res.get("calibration_note", "none"),
                "stability_bonus": t_res.get("stability_bonus", 0.),
                "stability_label": t_res.get("stability_label"),
                "class_names": self._active_classes,
                "model_class_count": len(FIVE_CLASSES) if self.use_v8 else 7 if self.seven_classes else 4,
                "face_count": len(self._visible_tracks),
                "selected_track_id": self._selected_track_id,
                "max_faces": self.max_faces,
                "faces": [{
                    "track_id": t.track_id, "bbox": [round(float(v),1) for v in t.bbox],
                    "label": t.temporal["smooth_label"], "confidence": float(t.temporal["smooth_conf"]),
                    "hold_duration_sec": float(t.temporal["hold_duration_sec"]),
                    "trend": t.temporal["trend"], "neutral_calibrated": t.analyzer.neutral_baseline is not None,
                } for t in self._visible_tracks],
                "status": self._status,
                "fps": round(self._fps, 1),
                "infer_ms": round(float(feat.get("infer_ms", 0.0)), 1),
                "backend": self.backend,
                "engine": self.engine,
                "model_tag": self._model_tag,
                "detected": bool(feat.get("detected")),
                "visible_ratio": float(feat.get("visible_ratio", 0.0)),
                "pose": pose,
                "smooth_label": t_res["smooth_label"],
                "smooth_conf": float(t_res["smooth_conf"]),
                "smoothed_probs": t_res["smoothed_probs"],
                "hold_duration_sec": float(t_res["hold_duration_sec"]),
                "trend": t_res["trend"],
                "wave_classes": classes,
                "wave_series": np.round(mat, 3).tolist(),
                "logging": self._logging,
                "log_frames": len(self._log_records),
                "paused": self.paused,
                "surprise_preset": self.surprise_preset,
                "neutral_calibrated": self.analyzer.neutral_baseline is not None,
                "calibrated_expressions": list(self.analyzer.personal.examples),
                "matched_expression": t_res.get("matched_expression"),
                "switch_note": t_res.get("switch_note", ""),
                "filter_preset": self.filter_preset,
                "debug_lines": list(self._debug_lines)[-20:],
                "debug_log_path": str(DEBUG_LOG_PATH),
                "raw_probs": t_res.get("raw_probs", {}),
                "geo_debug": {
                    "mar_inner": round(float(feat.get("geo_metrics", {}).get("mar_inner", 0.0)), 3),
                    "ear": round(float(feat.get("geo_metrics", {}).get("ear", 0.0)), 3),
                    "brow_eye_dist": round(float(feat.get("geo_metrics", {}).get("brow_eye_dist", 0.0)), 3),
                } if feat.get("detected") else {},
            }

    def update_config(self, cfg: Dict) -> Dict:
        msgs = []
        with self._lock:
            if self.use_v8:
                if cfg.get("backend", "mediapipe") != "mediapipe" or cfg.get("engine", "ml") != "ml":
                    return {"ok": False, "message": "v8 仅支持 MediaPipe 五类机器学习模型"}
                if any(k in cfg for k in ("neutral_guard", "dynamic_weight", "surprise_preset", "blink_guard")):
                    return {"ok": False, "message": "v8 不使用该调整选项"}
            if "fusion_mode" in cfg:
                mode = cfg["fusion_mode"]
                if not self.use_v8:
                    return {"ok": False, "message": "仅 v8 支持五类融合对比"}
                modes = POUT_MODES if self.use_v8_pout else FUSION_MODES
                if not isinstance(mode, str) or mode not in modes:
                    return {"ok": False, "message": "请选择" + "、".join(modes.values())}
                if mode != self.fusion_mode:
                    if "selected_track_id" in cfg:
                        return {"ok": False, "message": "切换分类模式后请重新选择人脸"}
                    self.fusion_mode = mode
                    self._generation += 1
                    still = self._v8_still if self.paused else None
                    self._clear_frame_locked("正在切换分类模式")
                    self._v8_still = still
                    self._reclassify_still = still is not None
                    self._refresh_paused_video_locked()
                    self._last_debug_ts = 0.
                    msgs.append(f"已切换至{modes[mode]}")
            if (self.use_v6 or self.use_v7) and cfg.get("neutral_guard") is True:
                version = "v7" if self.use_v7 else "v6"
                return {"ok": False, "message": f"{version} 试用模式不启用 v5 的平视自然保护"}
            if "backend" in cfg and cfg["backend"] in ("hrffa", "mediapipe"):
                target_b = cfg["backend"]
                self._pending_backend = target_b
                if target_b != self.backend:
                    self._generation += 1
                    self._clear_frame_locked(f"正在切换至 {target_b.upper()} 后端")
                    self._refresh_paused_video_locked()
                    msgs.append(f"正在切换至 {target_b.upper()} 后端")

            if "engine" in cfg and cfg["engine"] in ("ml", "rules"):
                if self.backend == "hrffa" and cfg["engine"] == "rules":
                    self.engine = "ml"
                    msgs.append("HRFFA 后端仅支持机器学习模型")
                else:
                    requested = cfg["engine"]
                    if requested != self.engine:
                        self.engine = requested
                        self._active_classes = list(SEVEN_EXPRESSION_CLASSES if self.seven_classes and requested == "ml" else EXPRESSION_CLASSES)
                        self._blank_analyzer.classes = list(self._active_classes)
                        self._generation += 1
                        self._clear_frame_locked("正在切换分类引擎")
                        self._refresh_paused_video_locked()
                    msgs.append("已切换为机器学习模型" if self.engine == "ml" else "已切换为 FACS 规则基线")

            if "filter_preset" in cfg and cfg["filter_preset"] in FILTER_PRESET_MAP:
                win, ema, hyst, confirm, label = FILTER_PRESET_MAP[cfg["filter_preset"]]
                self.filter_preset = cfg["filter_preset"]
                for a in self._all_analyzers():
                    a.ema_alpha = ema
                    a.hysteresis_margin = hyst
                    a.confirm_frames = confirm
                    a.set_window_size(win)
                    a.reset_short_term()
                msgs.append(f"滤波模式：{label}")

            if "surprise_preset" in cfg and cfg["surprise_preset"] in SURPRISE_PRESET_MAP:
                scale, label = SURPRISE_PRESET_MAP[cfg["surprise_preset"]]
                self.surprise_preset = cfg["surprise_preset"]
                for a in self._all_analyzers():
                    a.surprise_scale = scale
                    a.reset_short_term()
                msgs.append(f"惊讶灵敏度：{label}")

            if "dynamic_weight" in cfg and isinstance(cfg["dynamic_weight"], bool):
                for a in self._all_analyzers():
                    a.set_dynamic_weight(cfg["dynamic_weight"])
                msgs.append("已开启动态防抖" if cfg["dynamic_weight"] else "已关闭动态防抖")

            if "neutral_guard" in cfg and isinstance(cfg["neutral_guard"], bool):
                self.neutral_guard = cfg["neutral_guard"]
                for a in self._all_analyzers():
                    a.neutral_guard = self.neutral_guard and self._supports_guard()
                    a.reset_short_term()
                msgs.append("已开启平视自然保护" if self.neutral_guard else "已关闭平视自然保护")

            if "console_debug" in cfg:
                self.console_debug = bool(cfg["console_debug"])
                msgs.append("已开启终端调试日志" if self.console_debug else "已关闭终端调试日志")

            if "trend_sec" in cfg:
                sec = float(cfg["trend_sec"])
                if 3.0 <= sec <= 120.0:
                    for a in self._all_analyzers():
                        a.trend_window_sec = sec
                    msgs.append(f"长时趋势窗口：{int(sec)} 秒")

            if "selected_track_id" in cfg:
                wanted = cfg["selected_track_id"]
                if wanted not in [t.track_id for t in self._visible_tracks]:
                    return {"ok": False, "message": "该人脸已离开画面"}
                if self._image is not None:
                    self._image_face_index = [t.track_id for t in self._visible_tracks].index(wanted)
                self._select_track_locked(wanted)
                msgs.append(f"已选择 ID {wanted}")

            old_overlays = (self.show_mesh, self.show_bbox)
            if "show_mesh" in cfg:
                self.show_mesh = bool(cfg["show_mesh"])
            if "show_bbox" in cfg:
                self.show_bbox = bool(cfg["show_bbox"])
            if old_overlays != (self.show_mesh, self.show_bbox):
                # Redraw the published frame without seeking, tracking or inferring again.
                if self._preview_input is not None and not self._render_locked(
                        self._preview_input, self.backend, self._visible_tracks):
                    self.show_mesh, self.show_bbox = old_overlays
                    return {"ok": False, "message": "无法刷新画面，标注设置未更改"}
                self._overlay_revision += 1
                if self._image_ready:
                    self._image_revision += 1

            return {
                "ok": True,
                "backend": self.backend,
                "engine": self.engine,
                "fusion_mode": self.fusion_mode,
                "message": "；".join(msgs),
            }

    def set_image(self, data: bytes, name: str) -> Dict:
        # Reject invalid images before interrupting playback or releasing the camera.
        try:
            image = decode_image(data, name)
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}
        with self._lock:
            self._image = image
            self._image_face_index = self._image_revision = 0
            self._pending_source = (None,)
            self._generation += 1
            self._source_id += 1
            self._video = None
            self.paused = True
            self._last_debug_ts = 0.
            self._clear_frame_locked("正在识别图片")
            self._playback_wake.set()
            return {"ok": True, "pending": True, "source_id": self._source_id,
                    "message": "已打开图片，正在识别"}

    def set_source(self, src: str | int) -> Dict:
        with self._lock:
            self._image = None
            self._pending_source = (src,)
            self._generation += 1
            self._source_id += 1
            self._video = None
            self._playback_wake.set()
            self.paused = False
            self._clear_frame_locked("正在打开视频源")
        label = "默认摄像头" if isinstance(src, int) else Path(str(src)).name
        return {"ok": True, "pending": True, "message": f"正在打开输入源：{label}"}

    def _queue_seek_locked(self, frame_index: int) -> None:
        # Only the inference thread may touch VideoCapture. Invalidate in-flight
        # frames now, but keep the last image visible until the new one is ready.
        self._generation += 1
        self._video.target = frame_index
        self._video.ended = False
        self._marks.frames.clear()
        self._status = "正在定位视频…"
        self._playback_wake.set()

    def seek_video(self, source_id, frame_index, *, resume_if_ended=False) -> Dict:
        with self._lock:
            video = self._video
            if not video or type(source_id) is not int or source_id != video.source_id:
                return {"ok": False, "message": "视频源已变化，请重新定位"}
            if not video.frame_count:
                return {"ok": False, "message": "无法获取视频长度，该视频仅支持顺序播放"}
            if type(frame_index) is not int or not 0 <= frame_index < video.frame_count:
                return {"ok": False, "message": "位置超出视频范围"}
            # Playback can reach EOF between pointer-down and pointer-up.
            if video.ended and resume_if_ended is True and frame_index < video.frame_count - 1:
                self.paused = False
            self._queue_seek_locked(frame_index)
            return {"ok": True, "pending": True, "paused": self.paused, "frame_index": frame_index}

    def toggle_pause(self, source_id=None) -> Dict:
        with self._lock:
            if self._image is not None:
                return {"ok": False, "message": "当前为静态图片，可打开其他图片、视频或切换摄像头"}
            video = self._video
            if source_id is not None and (not video or type(source_id) is not int or source_id != video.source_id):
                return {"ok": False, "message": "视频源已变化，请重试"}
            if video and video.ended and video.target is None:
                self.paused = False
                self._queue_seek_locked(0)
                return {"ok": True, "paused": False, "message": "从头播放"}
            self.paused = not self.paused
            if video and video.target is None:
                self._status = "已暂停" if self.paused else "运行中"
            self._playback_wake.set()
            self._blank_samples.clear()
            for track in self._tracker.tracks.values():
                track.neutral_samples.clear()
                track.analyzer.personal.recent.clear()
            if not self.paused:
                self._marks.frames.clear()
                if not (video and video.fps):
                    for a in self._all_analyzers():
                        a.reset_short_term()
            p = self.paused
        return {"ok": True, "paused": p, "message": "画面已暂停" if p else "已恢复实时识别"}

    def reset_timeline(self, track_id=None) -> Dict:
        with self._lock:
            if track_id is not None and track_id != self._selected_track_id:
                return {"ok": False, "message": "所选人脸已变化，请重新选择"}
            self.analyzer.clear_neutral_baseline()
            self.analyzer.reset_all()
            self._neutral_samples.clear()
        message = "已重置所选人脸的曲线" if self.use_v8 else "已重置所选人脸的曲线和个人校准"
        return {"ok": True, "calibrated": False, "message": message}

    def calibrate_neutral(self, track_id=None) -> Dict:
        with self._lock:
            if self.use_v8:
                return {"ok": False, "message": "v8 五类模式不使用个人校准"}
            if track_id is not None and track_id != self._selected_track_id:
                return {"ok": False, "message": "所选人脸已变化，请重新选择"}
            now = time.monotonic()
            samples = [item for item in self._neutral_samples if now - item[0] <= 3.0]
            if (self.paused or not self._latest_feat.get("detected") or len(samples) < 8
                    or samples[-1][0] - samples[0][0] < 1.8 or now - samples[-1][0] > 0.5):
                return {"ok": False, "message": "请正对摄像头、自然闭嘴并保持约 3 秒后再校准"}
            prob_keys = set.intersection(*(set(p) for _, p, _ in samples))
            geo_keys = set.intersection(*(set(g) for _, _, g in samples))
            median_probs = {k: float(np.median([p[k] for _, p, _ in samples])) for k in prob_keys}
            total = sum(median_probs.values())
            if total <= 0:
                return {"ok": False, "message": "校准样本无效，请重试"}
            median_probs = {k: v / total for k, v in median_probs.items()}
            median_geo = {k: float(np.median([g[k] for _, _, g in samples])) for k in geo_keys}
            self.analyzer.set_neutral_baseline(raw_probs=median_probs, geo_metrics=median_geo)
            self._neutral_samples.clear()
        return {
            "ok": True,
            "calibrated": True,
            "message": "已更新自然脸型，原有个人表情样本已清空",
        }

    def calibrate_expression(self, track_id, label) -> Dict:
        with self._lock:
            if self.use_v8:
                return {"ok": False, "message": "v8 五类模式不使用个人校准"}
            if not self.seven_classes or self.engine != "ml":
                return {"ok": False, "message": "个人表情校准需要七类机器学习模型"}
            if self.filter_preset == "raw":
                return {"ok": False, "message": "原始帧模式已绕过校准，请先切换到 EMA 或滑动均值"}
            if (self.paused or track_id is None or track_id != self._selected_track_id
                    or not self._latest_feat.get("detected")):
                return {"ok": False, "message": "请恢复实时识别并选中要校准的人脸"}
            try:
                video = self._video
                now = video.frame_index / video.fps if video and video.fps else time.time()
                self.analyzer.personal.register(label, now)
            except ValueError as exc:
                return {"ok": False, "message": str(exc)}
            self.analyzer.reset_short_term()
            name = EXPRESSION_NAMES_ZH[label].split()[0]
            return {"ok": True, "message": f"ID {track_id} 已记住「{name}」，请放松后再做一次验证"}

    def save_snapshot(self) -> Dict:
        with self._lock:
            if self._video and self._video.target is not None:
                return {"ok": False, "message": "正在定位，请稍后再截图"}
            frame = None if self._latest_frame_bgr is None else self._latest_frame_bgr.copy()
            b = f"{self.backend}_v8_{self.fusion_mode}" if self.use_v8 else self.backend
            if self.use_v8_pout:
                b = f"{self.backend}_v8_pout_{self.fusion_mode}"
        if frame is None:
            return {"ok": False, "message": "当前暂无画面可保存"}
        path = CURRENT_DIR / "outputs" / "snapshots" / f"snap_{b}_{int(time.time())}.jpg"
        if path.exists():  # Two quick captures of the same frame, with and without overlays.
            path = path.with_name(f"{path.stem}_{time.time_ns() % 1_000_000_000:09d}.jpg")
        if imwrite_unicode(path, frame):
            return {"ok": True, "path": str(path), "message": f"截图已保存：{path.name}"}
        return {"ok": False, "message": "截图保存失败"}

    def toggle_logging(self) -> Dict:
        with self._lock:
            if not self._logging:
                self._log_records.clear()
                self._logging = True
                return {"ok": True, "logging": True, "message": "开始录制稳定性与时序趋势日志..."}
            self._logging = False
            records = list(self._log_records)
            final_trend = dict(self._latest_temporal.get("trend", {}))

        if not records:
            return {"ok": True, "logging": False, "message": "已停止录制（无有效帧）"}
        out_dir = CURRENT_DIR / "outputs" / "stability_logs"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"stability_{int(time.time())}.json"
        det = [r for r in records if r["detected"]]
        by_track = {}
        for row in det:
            by_track.setdefault(row["track_id"], []).append(row)
        per_track = {}
        raw_flips = sm_flips = pairs = 0
        for tid, rows in by_track.items():
            consecutive = [(a,b) for a,b in zip(rows, rows[1:]) if b["frame_index"] == a["frame_index"]+1]
            raw = sum(a["raw_pred"] != b["raw_pred"] for a,b in consecutive)
            smooth = sum(a["pred"] != b["pred"] for a,b in consecutive)
            n = len(consecutive)
            raw_flips += raw; sm_flips += smooth; pairs += n
            per_track[str(tid)] = {"observations":len(rows), "raw_flip_rate":raw/max(1,n), "smoothed_flip_rate":smooth/max(1,n)}
        total_frames = len({r["frame_index"] for r in records})
        detected_frames = len({r["frame_index"] for r in det})
        payload = {
            **({"class_names": list(FIVE_CLASSES)} if self.use_v8 else {}),
            "total_frames": total_frames, "detected_frames": detected_frames,
            "face_observations": len(det), "tracks": per_track,
            "detection_rate": round(detected_frames/max(1,total_frames),4),
            "raw_flip_rate": round(raw_flips/max(1,pairs),4),
            "smoothed_flip_rate": round(sm_flips/max(1,pairs),4),
            "mean_infer_ms": round(float(np.mean(list({r["frame_index"]:r["infer_ms"] for r in records}.values()))),2),
            "selected_track_trend_summary": final_trend,
            "frames": records,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "logging": False, "path": str(path), "message": f"已导出日志 ({total_frames}帧 / {len(records)}条)：{path.name}"}

    def pick_local_video(self) -> Dict:
        """弹出原生 Windows 文件选择框读取本地视频路径。"""
        try:
            import tkinter as tk
            from tkinter import filedialog

            r = tk.Tk()
            r.withdraw()
            r.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                title="选择测试视频文件",
                filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv"), ("所有文件", "*.*")],
            )
            r.destroy()
            if not path:
                return {"ok": False, "message": "已取消选择"}
            return self.set_source(path)
        except Exception as exc:
            return {"ok": False, "message": f"文件选择器异常: {exc}"}


def _pick_free_port(preferred: int = 8765) -> int:
    for port in [preferred, *range(8766, 8790)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def _launch_desktop_window(url: str) -> None:
    """以无地址栏的独立桌面应用窗口打开现代中文前端（优先 Edge，其次 Chrome，最后默认浏览器）。"""
    browser_bins = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for b in browser_bins:
        if os.path.exists(b):
            subprocess.Popen(
                [b, f"--app={url}", "--window-size=1380,860"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
    webbrowser.open(url)


def create_server(service: InferenceEngineService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    html_bytes = UI_HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # 保持控制台清爽

        def _send_json(self, obj: Dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path in ("/api/state", "/api/state?frame=1"):
                try:
                    self._send_json(service.get_state(include_frame=self.path.endswith("?frame=1")))
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    # A seek or pause cancels any outstanding preview request.
                    self.close_connection = True
                return

            if self.path.startswith("/video_feed"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                try:
                    while not service._stop_event.is_set():
                        jpg = service.get_jpeg()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length < 0:
                    raise ValueError
            except ValueError:
                self._send_json({"ok": False, "message": "请求长度无效"}, HTTPStatus.BAD_REQUEST)
                return
            if self.path == "/api/image":
                if length > MAX_IMAGE_BYTES:
                    self.close_connection = True
                    self._send_json({"ok": False, "message": "图片不能超过 20 MB"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                name = unquote(self.headers.get("X-Image-Name", "图片"))
                data = self.rfile.read(length)
                if len(data) != length:
                    self._send_json({"ok": False, "message": "图片接收不完整，请重试"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(service.set_image(data, name))
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = None
            if not isinstance(payload, dict):
                self._send_json({"ok": False, "message": "请求格式错误"}, HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/config":
                self._send_json(service.update_config(payload))
            elif self.path == "/api/mark_expression":
                self._send_json(service.mark_expression(payload.get("track_id"), payload.get("label"),
                                                        payload.get("frame_id")))
            elif self.path == "/api/source":
                src = payload.get("source", 0)
                self._send_json(service.set_source(src))
            elif self.path == "/api/toggle_pause":
                self._send_json(service.toggle_pause(payload.get("source_id")))
            elif self.path == "/api/seek":
                self._send_json(service.seek_video(payload.get("source_id"), payload.get("frame_index"),
                                                   resume_if_ended=payload.get("resume_if_ended", False)))
            elif self.path == "/api/reset_timeline":
                self._send_json(service.reset_timeline(payload.get("track_id")))
            elif self.path == "/api/calibrate_neutral":
                self._send_json(service.calibrate_neutral(payload.get("track_id")))
            elif self.path == "/api/calibrate_expression":
                self._send_json(service.calibrate_expression(payload.get("track_id"), payload.get("label")))
            elif self.path == "/api/snapshot":
                self._send_json(service.save_snapshot())
            elif self.path == "/api/toggle_logging":
                self._send_json(service.toggle_logging())
            elif self.path == "/api/pick_video":
                self._send_json(service.pick_local_video())
            elif self.path == "/api/shutdown":
                self._send_json({"ok": True, "message": "正在安全关闭系统..."})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="现代中文桌面前端：人脸关键点与时序表情识别系统")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", default=0, help="默认视频源 (0=摄像头，也可传视频文件路径)")
    sources.add_argument("--images", action="store_true", help="启动后等待选择或粘贴图片，不自动打开摄像头")
    parser.add_argument("--backend", choices=["mediapipe"], default="mediapipe", help="五类模型使用 MediaPipe 关键点")
    parser.add_argument("--port", type=int, default=8765, help="本地服务端口")
    parser.add_argument("--no-browser", action="store_true", help="仅启动服务，不自动弹窗口")
    parser.add_argument("--debug", action="store_true", help="在终端同步实时打印调试日志")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--v8", action="store_true", help="使用 MediaPipe 关键点与图像 CNN 五类融合模型")
    version.add_argument("--v8-pout", action="store_true", help="使用五类增强版（默认），可在同一帧比较增强融合和原版融合")
    args = parser.parse_args()

    src: str | int = int(args.source) if isinstance(args.source, str) and args.source.isdigit() else args.source
    try:
        service = InferenceEngineService(
            initial_source=None if args.images else src, initial_backend=args.backend,
            console_debug=args.debug, use_v8=args.v8, use_v8_pout=not args.v8,
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))
    port = _pick_free_port(args.port)
    service.start()
    server = create_server(service, host="127.0.0.1", port=port)

    url = f"http://127.0.0.1:{port}"
    print("============================================================")
    print("  面向复杂头部姿态的人脸关键点与时序表情识别系统 (中文前端)")
    print(f"  本地地址: {url}")
    print("  提示: 点击窗口右上角“退出系统”或在终端按 Ctrl+C 安全退出")
    print("============================================================")

    if not args.no_browser:
        threading.Timer(0.5, _launch_desktop_window, args=(url,)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.stop()
        print("[Done] 服务已安全退出。")


if __name__ == "__main__":
    main()
