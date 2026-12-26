"""
realtime_demo.py
任务 C 核心：面向复杂头部姿态的实时人脸 68 关键点、时序表情识别与长时趋势分析系统。

功能亮点：
1. 双后端实时热切换（按 [B] 切换）：
   - HRFFA ONNX (DEIMv2-Wholebody49 整头检测 + HRFFA-ViTT-256 68点与3类可见性)：大角度侧脸/俯仰不丢帧。
   - MediaPipe FaceLandmarker (修正 iBUG-68 + 51维 Blendshapes)：正面与中角度帧率高、识别稳。
2. 两级时序分析（TemporalExpressionAnalyzer）：
   - 短时滑窗平滑 + 滞回切换（按 [W] 循环切换 1 / 5 / 7 / 11 帧窗口，直观演示抗抖动效果）。
   - 长时滑动时间窗（默认 15s）：实时绘制概率时序折线图、当前表情持续时长、表观效价条与长时序表观趋势状态
     （明确标注为基于可见面部形态的趋势参考，不用于真实心理/医学诊断）。
3. 支持 [L] 录制含时序指标的稳定性日志、[S] 中文路径安全截图、[M] 关键点可见性网格、[T] 切换 ML/规则。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from core.classifier import EXPRESSION_CLASSES, ExpressionClassifier
from core.feature_extractor import (
    CURRENT_DIR,
    IBUG68_CHAINS,
    MODELS_DIR,
    create_feature_extractor,
    imwrite_unicode,
)
from core.temporal_analyzer import TREND_DISCLAIMER_EN, TemporalExpressionAnalyzer

CLASS_COLORS = {
    "neutral": (220, 220, 220),   # 灰白
    "smile": (60, 210, 60),       # 绿色
    "surprise": (0, 215, 255),    # 金黄
    "sad": (255, 160, 40),        # 蓝色
    "disgust": (200, 100, 255),   # 紫色
}

TREND_COLORS = {
    "positive_active": (60, 230, 90),
    "calm_stable": (220, 220, 220),
    "subdued_low": (255, 165, 50),
    "alert_surprised": (0, 215, 255),
    "fluctuating": (80, 130, 255),
    "mixed_moderate": (200, 220, 180),
    "observing": (170, 170, 170),
}

VIS_COLORS = {
    2: (0, 235, 0),     # visible
    1: (0, 165, 255),   # occluded
    0: (0, 0, 255),     # outside
}

WINDOW_CYCLE = (1, 5, 7, 11)
MODE_CYCLE = (
    ("EMA(0.18)+3f", 9, 0.18, 0.12, 3),
    ("MA(7)+3f", 7, None, 0.12, 3),
    ("MA(11)+4f", 11, None, 0.14, 4),
    ("Raw(1)", 1, None, 0.0, 1),
)


def resolve_default_model_for_backend(backend: str, user_model: Optional[str] = None) -> Optional[Path]:
    if user_model:
        p = Path(user_model)
        if not p.is_absolute():
            p = CURRENT_DIR / p
        if p.exists():
            return p

    if backend == "hrffa":
        candidates = [
            MODELS_DIR / "deploy_v3_hrffa_svm.pkl",
            MODELS_DIR / "deploy_hrffa_svm.pkl",
            MODELS_DIR / "raf_hrffa_svm.pkl",
            MODELS_DIR / "raf_hrffa_hgb.pkl",
            MODELS_DIR / "raf_hrffa_mlp.pkl",
        ]
    else:
        candidates = [
            MODELS_DIR / "deploy_v3_mp_fused_hgb.pkl",
            MODELS_DIR / "deploy_mp_fused_hgb.pkl",
            MODELS_DIR / "raf_mp_fused_hgb.pkl",
            MODELS_DIR / "raf_mp_fused_svm.pkl",
            MODELS_DIR / "raf_mp_landmarks_svm.pkl",
            MODELS_DIR / "raf_mp_fused_mlp.pkl",
            CURRENT_DIR / "model_mlp.pkl",
            CURRENT_DIR / "model_svm.pkl",
        ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _draw_temporal_panel(
    frame: np.ndarray,
    analyzer: TemporalExpressionAnalyzer,
    temporal_res: Dict,
) -> None:
    """在画面右下角绘制实时概率时序波形图、表观效价条与长时序状态趋势卡片。"""
    h, w = frame.shape[:2]
    panel_w = min(295, max(230, int(w * 0.44)))
    panel_h = 178
    x1 = w - panel_w - 10
    y2 = h - 38
    y1 = max(10, y2 - panel_h)
    x2 = w - 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (16, 18, 22), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 75, 85), 1)

    trend = temporal_res["trend"]
    win_sec = int(round(trend["window_sec"]))
    obs_sec = trend["observed_sec"]
    trend_code = trend["trend_code"]
    trend_color = TREND_COLORS.get(trend_code, (220, 220, 220))

    filter_tag = f"EMA({analyzer.ema_alpha:.2f})" if analyzer.ema_alpha is not None else f"MA({analyzer.window_size}f)"
    cv2.putText(
        frame,
        f"Temporal Trend ({obs_sec:.0f}s/{win_sec}s | {filter_tag})",
        (x1 + 8, y1 + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (195, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        trend["trend_label_en"],
        (x1 + 8, y1 + 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        trend_color,
        1,
        cv2.LINE_AA,
    )

    # 表观效价条 (Apparent Valence: -1.0 sad .. +1.0 smile)
    val = float(trend["apparent_valence"])
    bar_x1, bar_x2 = x1 + 66, x2 - 10
    bar_y1, bar_y2 = y1 + 46, y1 + 56
    mid_x = (bar_x1 + bar_x2) // 2
    cv2.putText(frame, "Valence:", (x1 + 8, bar_y2 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 45, 50), -1)
    cv2.line(frame, (mid_x, bar_y1 - 1), (mid_x, bar_y2 + 1), (130, 130, 130), 1)
    fill_x = int(mid_x + val * (bar_x2 - bar_x1) * 0.5)
    v_color = (60, 210, 80) if val >= 0 else (255, 155, 50)
    cv2.rectangle(frame, (min(mid_x, fill_x), bar_y1 + 1), (max(mid_x, fill_x), bar_y2 - 1), v_color, -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (85, 85, 95), 1)

    # 实时概率时序折线图
    gx1, gx2 = x1 + 8, x2 - 8
    gy1, gy2 = y1 + 64, y1 + 132
    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (26, 28, 34), -1)
    cv2.line(frame, (gx1, (gy1 + gy2) // 2), (gx2, (gy1 + gy2) // 2), (50, 52, 60), 1)
    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (70, 74, 82), 1)

    classes, mat = analyzer.get_timeline_series(max_points=90)
    if len(mat) >= 2:
        xs = np.linspace(gx1 + 2, gx2 - 2, len(mat))
        for c_idx, cls_name in enumerate(classes):
            ys = gy2 - 2 - np.clip(mat[:, c_idx], 0.0, 1.0) * (gy2 - gy1 - 4)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            color = CLASS_COLORS.get(cls_name, (200, 200, 200))
            cv2.polylines(frame, [pts], False, color, 1, cv2.LINE_AA)

    # 长时窗口比例与波动率
    ratios = trend["ratios"]
    ratio_str = (
        f"N:{int(ratios.get('neutral', 0)*100)}% "
        f"Sm:{int(ratios.get('smile', 0)*100)}% "
        f"Su:{int(ratios.get('surprise', 0)*100)}% "
        f"Sa:{int(ratios.get('sad', 0)*100)}% | "
        f"Sw:{trend['transitions_per_min']:.0f}/m"
    )
    cv2.putText(frame, ratio_str, (x1 + 8, y1 + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 215, 215), 1, cv2.LINE_AA)
    cv2.putText(frame, "*Ref only (apparent facial trend, not diagnosis)", (x1 + 8, y1 + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (145, 150, 160), 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    feat_res: Dict,
    temporal_res: Dict,
    analyzer: TemporalExpressionAnalyzer,
    fps: float,
    backend_name: str,
    model_tag: str,
    show_mesh: bool = True,
    use_ml_model: bool = True,
    logging_active: bool = False,
) -> None:
    h, w = frame.shape[:2]
    pred_label = temporal_res["smooth_label"]
    conf = temporal_res["smooth_conf"]
    smoothed_probs = temporal_res["smoothed_probs"]
    hold_sec = temporal_res["hold_duration_sec"]

    # 1. 绘制头部检测框与 68 关键点（按可见性着色）
    if show_mesh and feat_res.get("detected"):
        if backend_name == "hrffa" and "head_bbox" in feat_res:
            x1, y1, x2, y2 = [int(round(v)) for v in feat_res["head_bbox"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 210, 0), 1, cv2.LINE_AA)

        pts = feat_res["landmarks_68"].astype(np.int32)
        vis = feat_res.get("visibility_68", np.full(68, 2, dtype=np.int64))
        for chain, closed in IBUG68_CHAINS:
            idx = chain + ([chain[0]] if closed else [])
            poly = pts[idx].reshape(-1, 1, 2)
            cv2.polylines(frame, [poly], False, (180, 230, 180), 1, cv2.LINE_AA)
        for (px, py), v in zip(pts, vis):
            color = VIS_COLORS.get(int(v), (0, 255, 255))
            cv2.circle(frame, (int(px), int(py)), 2, color, -1, cv2.LINE_AA)

    # 2. 左上角半透明信息看板
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (355, 276), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    pose = feat_res.get("head_pose", {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}) if feat_res.get("detected") else {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    yaw, pitch, roll = pose["yaw"], pose["pitch"], pose["roll"]
    abs_yaw = abs(yaw)
    if abs_yaw < 15:
        pose_status, pose_color = "Frontal (<15 deg)", (80, 240, 80)
    elif abs_yaw < 35:
        pose_status, pose_color = "Moderate Turn (15-35)", (0, 215, 255)
    else:
        pose_status, pose_color = "Large Angle (>35 deg)", (0, 110, 255)

    backend_disp = "HRFFA-ViTT-256 ONNX" if backend_name == "hrffa" else "MediaPipe FaceLandmarker"
    engine_disp = f"ML: {model_tag}" if use_ml_model else "FACS Rules (Baseline)"
    infer_ms = float(feat_res.get("infer_ms", 0.0))
    vis_pct = float(feat_res.get("visible_ratio", 0.0)) * 100.0 if feat_res.get("detected") else 0.0

    cv2.putText(frame, f"Backend : {backend_disp}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Engine  : {engine_disp}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 240, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f} | Infer: {infer_ms:.1f} ms | Vis: {vis_pct:.0f}%", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 205, 205), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Yaw: {yaw:+5.1f}  Pitch: {pitch:+5.1f}  Roll: {roll:+5.1f}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Pose    : {pose_status}", (20, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.46, pose_color, 1, cv2.LINE_AA)

    # 3. 当前预测表情、置信度与持续时长
    res_color = CLASS_COLORS.get(pred_label, (255, 255, 255))
    cv2.putText(frame, f"Expression (Hold: {hold_sec:.1f}s):", (20, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (195, 195, 195), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{pred_label.upper()} ({conf * 100:.1f}%)", (20, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.90, res_color, 2, cv2.LINE_AA)
    cv2.putText(frame, "Pt Vis: [G]Visible [O]Occluded [R]Out", (20, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    if logging_active:
        cv2.putText(frame, "[REC] Logging Stability & Temporal Trend...", (20, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 70, 255), 2, cv2.LINE_AA)

    # 4. 右上角各类别概率柱状图
    right_overlay = frame.copy()
    num_classes = max(1, len(smoothed_probs))
    panel_h = min(h // 2, 42 + num_classes * 26)
    cv2.rectangle(right_overlay, (w - 245, 10), (w - 10, panel_h), (18, 18, 22), -1)
    cv2.addWeighted(right_overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(frame, "Smoothed Probabilities", (w - 235, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1, cv2.LINE_AA)
    y_off = 52
    for cls_name, p in smoothed_probs.items():
        c = CLASS_COLORS.get(cls_name, (200, 200, 200))
        cv2.putText(frame, f"{cls_name[:8]:8s}", (w - 235, y_off + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        bar_len = int(np.clip(p, 0.0, 1.0) * 110)
        cv2.rectangle(frame, (w - 155, y_off), (w - 155 + bar_len, y_off + 13), c, -1)
        cv2.rectangle(frame, (w - 155, y_off), (w - 45, y_off + 13), (85, 85, 85), 1)
        cv2.putText(frame, f"{int(round(p * 100)):3d}%", (w - 42, y_off + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 215, 215), 1, cv2.LINE_AA)
        y_off += 26

    # 5. 右下角长时序波形与表观状态趋势面板
    _draw_temporal_panel(frame, analyzer, temporal_res)

    # 6. 底部快捷键说明
    cv2.rectangle(frame, (0, h - 32), (w, h), (15, 15, 18), -1)
    cv2.putText(
        frame,
        "[Q]Quit [B]HRFFA/MP [W]Window [T]ML/Rules [M]Mesh [L]Log [S]Snap",
        (12, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (205, 205, 205),
        1,
        cv2.LINE_AA,
    )


def _save_stability_log(records: list, final_trend: Dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    path = out_dir / f"live_stability_{ts}.json"
    detected_recs = [r for r in records if r["detected"]]
    raw_flips = sum(1 for i in range(1, len(detected_recs)) if detected_recs[i]["raw_pred"] != detected_recs[i - 1]["raw_pred"])
    sm_flips = sum(1 for i in range(1, len(detected_recs)) if detected_recs[i]["pred"] != detected_recs[i - 1]["pred"])
    summary = {
        "total_frames": len(records),
        "detected_frames": len(detected_recs),
        "detection_rate": round(len(detected_recs) / max(1, len(records)), 4),
        "raw_label_flips": raw_flips,
        "smoothed_label_flips": sm_flips,
        "raw_flip_rate": round(raw_flips / max(1, len(detected_recs) - 1), 4),
        "smoothed_flip_rate": round(sm_flips / max(1, len(detected_recs) - 1), 4),
        "mean_infer_ms": round(float(np.mean([r["infer_ms"] for r in records])), 2) if records else 0.0,
        "long_term_trend_summary": final_trend,
        "disclaimer": TREND_DISCLAIMER_EN,
        "frames": records,
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_pipeline(
    source: str | int = 0,
    backend: str = "hrffa",
    model_path: Optional[str] = None,
    window_size: int = 9,
    ema_alpha: Optional[float] = 0.18,
    trend_window_sec: float = 15.0,
    hysteresis_margin: float = 0.12,
    confirm_frames: int = 3,
    surprise_scale: float = 0.65,
    engine: str = "ml",
    detect_every: int = 3,
    save_video: Optional[str] = None,
    debug: bool = False,
) -> None:
    if window_size < 1:
        raise ValueError("window_size must be positive")

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    active_backend = backend.lower().strip()
    extractors: Dict[str, object] = {}
    classifiers: Dict[str, ExpressionClassifier] = {}

    def get_backend_pair(b_name: str):
        if b_name not in extractors:
            print(f">>> 正在初始化 {b_name.upper()} 关键点提取器...")
            kwargs = {"detect_every": detect_every} if b_name == "hrffa" else {}
            extractors[b_name] = create_feature_extractor(b_name, static_mode=False, **kwargs)
        if b_name not in classifiers:
            mp_arg = model_path if b_name == active_backend else None
            resolved = resolve_default_model_for_backend(b_name, user_model=mp_arg)
            classifiers[b_name] = ExpressionClassifier(model_path=resolved)
        return extractors[b_name], classifiers[b_name]

    extractor, classifier = get_backend_pair(active_backend)
    use_ml_model = engine == "ml"
    if use_ml_model and classifier.model is None:
        extractor.close()
        raise ValueError(f"ML 引擎缺少可用模型权重（backend={active_backend}），请先运行 train_experiments.py")

    analyzer = TemporalExpressionAnalyzer(
        classes=classifier.classes if (use_ml_model and classifier.model) else EXPRESSION_CLASSES,
        window_size=window_size,
        ema_alpha=ema_alpha,
        hysteresis_margin=hysteresis_margin,
        confirm_frames=confirm_frames,
        surprise_scale=surprise_scale,
        trend_window_sec=trend_window_sec,
    )
    mode_idx = 0

    print(f">>> 正在打开视频源: {source} ...")
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        cap.release()
        for ex in extractors.values():
            ex.close()
        raise RuntimeError(f"无法打开视频输入源: {source}")

    writer = None
    if save_video:
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        vfps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not np.isfinite(vfps) or vfps <= 1.0:
            vfps = 25.0
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), vfps, (vw, vh))

    show_mesh = True
    logging_active = False
    log_records: list = []

    fps = 0.0
    frame_count = 0
    t_start = time.perf_counter()

    print("\n[SUCCESS] 实时时序表情识别系统已启动！")
    print("  [B] 切换 HRFFA/MediaPipe | [W] 切换平滑窗口(1/5/7/11) | [T] ML/规则 | [M] 关键点 | [L] 日志 | [S] 截图 | [Q] 退出")

    last_temporal = analyzer.update(None, detected=False)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if isinstance(source, int):
                frame = cv2.flip(frame, 1)

            res = extractor.process_frame(frame)
            if res["detected"]:
                can_use_ml = use_ml_model and classifier.model is not None
                _, _, prob_dict = classifier.predict(use_ml_model=can_use_ml, feat_res=res)
                last_temporal = analyzer.update(
                    prob_dict,
                    detected=True,
                    geo_metrics=res.get("geo_metrics"),
                    head_pose=res.get("head_pose"),
                    blendshapes=res.get("blendshapes"),
                )
                if debug and last_temporal.get("switched"):
                    geo = res.get("geo_metrics", {})
                    print(
                        f"[DEBUG] {last_temporal['switch_note']} | raw={last_temporal['raw_probs']} | "
                        f"mar_in={geo.get('mar_inner', 0):.3f} ear={geo.get('ear', 0):.3f}",
                        flush=True,
                    )
            else:
                last_temporal = analyzer.update(None, detected=False)

            frame_count += 1
            if frame_count >= 10:
                t_now = time.perf_counter()
                fps = frame_count / max(t_now - t_start, 1e-6)
                frame_count = 0
                t_start = t_now

            if logging_active:
                pose = res.get("head_pose", {"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
                log_records.append(
                    {
                        "ts": round(time.time(), 3),
                        "backend": active_backend,
                        "window_size": analyzer.window_size,
                        "detected": bool(res["detected"]),
                        "raw_pred": last_temporal["raw_label"],
                        "pred": last_temporal["smooth_label"],
                        "conf": round(float(last_temporal["smooth_conf"]), 4),
                        "hold_sec": last_temporal["hold_duration_sec"],
                        "trend_code": last_temporal["trend"]["trend_code"],
                        "valence": last_temporal["trend"]["apparent_valence"],
                        "yaw": round(float(pose.get("yaw", 0.0)), 2),
                        "pitch": round(float(pose.get("pitch", 0.0)), 2),
                        "roll": round(float(pose.get("roll", 0.0)), 2),
                        "visible_ratio": round(float(res.get("visible_ratio", 0.0)), 4),
                        "infer_ms": round(float(res.get("infer_ms", 0.0)), 2),
                    }
                )

            model_tag = f"{classifier.model_type.upper()} ({classifier.feature_set})" if classifier.model else "None"
            draw_hud(
                frame=frame,
                feat_res=res,
                temporal_res=last_temporal,
                analyzer=analyzer,
                fps=fps,
                backend_name=active_backend,
                model_tag=model_tag,
                show_mesh=show_mesh,
                use_ml_model=(use_ml_model and classifier.model is not None),
                logging_active=logging_active,
            )

            if writer is not None:
                writer.write(frame)

            cv2.imshow("SSPU Exp5 - Pose-Aware Temporal Expression System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                show_mesh = not show_mesh
            elif key in (ord("w"), ord("W")):
                mode_idx = (mode_idx + 1) % len(MODE_CYCLE)
                m_name, m_win, m_ema, m_hyst, m_conf = MODE_CYCLE[mode_idx]
                analyzer.ema_alpha = m_ema
                analyzer.hysteresis_margin = m_hyst
                analyzer.confirm_frames = m_conf
                analyzer.set_window_size(m_win)
                analyzer.reset_short_term()
                print(f"[Temporal] 时序滤波模式已切换为: {m_name}")
            elif key in (ord("b"), ord("B")):
                next_backend = "hrffa" if active_backend == "mediapipe" else "mediapipe"
                try:
                    next_extractor, next_classifier = get_backend_pair(next_backend)
                    if next_classifier.model is None:
                        raise RuntimeError("ML model unavailable")
                    extractor, classifier = next_extractor, next_classifier
                    active_backend = next_backend
                    analyzer.clear_neutral_baseline()
                    analyzer.reset_all()
                    if hasattr(extractor, "reset_tracker"):
                        extractor.reset_tracker()
                    if classifier.model is not None:
                        use_ml_model = True
                    print(f"[Backend] 已切换至: {active_backend.upper()}")
                except Exception as exc:
                    print(f"[Warn] 切换至 {next_backend} 失败: {exc}")
            elif key in (ord("t"), ord("T")):
                if active_backend == "hrffa":
                    print("[Info] HRFFA 后端不提供 MediaPipe Blendshapes，仅使用 ML 分类器。")
                    continue
                if not use_ml_model and classifier.model is None:
                    print("[Warn] 当前未加载 ML 模型，无法切换至 ML 模式。")
                    continue
                use_ml_model = not use_ml_model
                analyzer.reset_short_term()
                print(f"[Engine] 已切换为: {'ML 模型' if use_ml_model else 'FACS 规则基线'}")
            elif key in (ord("l"), ord("L")):
                if not logging_active:
                    log_records.clear()
                    logging_active = True
                    print("[Log] 开始记录稳定性与长时趋势日志，再按一次 [L] 保存...")
                else:
                    logging_active = False
                    saved = _save_stability_log(log_records, last_temporal["trend"], CURRENT_DIR / "outputs" / "stability_logs")
                    print(f"[Log] 已保存: {saved} ({len(log_records)} 帧)")
            elif key in (ord("s"), ord("S")):
                snap_path = CURRENT_DIR / "outputs" / "snapshots" / f"snap_{active_backend}_{int(time.time())}.jpg"
                if imwrite_unicode(snap_path, frame):
                    print(f"[Snapshot] 截图已保存: {snap_path}")
    finally:
        if logging_active and log_records:
            saved = _save_stability_log(log_records, last_temporal["trend"], CURRENT_DIR / "outputs" / "stability_logs")
            print(f"[Log] 退出前已自动保存日志: {saved}")
        cap.release()
        if writer is not None:
            writer.release()
        for ex in extractors.values():
            ex.close()
        cv2.destroyAllWindows()
    print("[Done] 程序已安全退出。")


def main() -> None:
    parser = argparse.ArgumentParser(description="面向复杂头部姿态的实时人脸关键点与时序表情分析系统")
    parser.add_argument("--source", default=0, help="视频输入源 (0 表示默认摄像头，也可传入视频文件路径)")
    parser.add_argument("--backend", choices=["mediapipe", "hrffa"], default="hrffa", help="初始关键点后端 (运行中按 B 热切换)")
    parser.add_argument("--model", default=None, help="自定义 .pkl 分类器模型路径（不传则自动匹配最优 4 类模型）")
    parser.add_argument("--window", type=int, default=9, help="短时概率平滑窗口帧数 (默认 9，当 --ema 0 时启用)")
    parser.add_argument("--ema", type=float, default=0.18, help="指数移动平均系数 (默认 0.18，设 0 则改用固定滑窗 MA)")
    parser.add_argument("--trend-sec", type=float, default=15.0, help="长时序表观趋势滑动统计时长（秒，默认 15s）")
    parser.add_argument("--hysteresis", type=float, default=0.12, help="滞回切换阈值（默认 0.12）")
    parser.add_argument("--confirm-frames", type=int, default=3, help="连续确认帧数（默认 3）")
    parser.add_argument("--surprise-scale", type=float, default=0.65, help="惊讶灵敏度系数（默认 0.65，越小越不易误触）")
    parser.add_argument("--debug", action="store_true", help="在终端输出切换调试日志")
    parser.add_argument("--engine", choices=["ml", "rules"], default="ml", help="推理引擎 (默认 ml)")
    parser.add_argument("--detect-every", type=int, default=3, help="HRFFA 模式下隔帧头部检测步长")
    parser.add_argument("--save-video", default=None, help="可选：保存叠加 HUD 后的演示视频路径 (.mp4)")
    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        backend=args.backend,
        model_path=args.model,
        window_size=args.window,
        ema_alpha=(args.ema if args.ema > 0 else None),
        trend_window_sec=args.trend_sec,
        hysteresis_margin=args.hysteresis,
        confirm_frames=args.confirm_frames,
        surprise_scale=args.surprise_scale,
        engine=args.engine,
        detect_every=args.detect_every,
        save_video=args.save_video,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
