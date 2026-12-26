"""
feature_extractor.py
面向复杂头部姿态的人脸 68 关键点提取、可见性估计、Roll 旋转对齐、
尺度归一化、几何动作特征提取与头部姿态角 (Yaw, Pitch, Roll) 估计。

支持双后端统一输出标准 iBUG-68 格式：
1. HRFFA ONNX 后端（DEIMv2-Wholebody49 头部检测 + HRFFA-ViTT-256 关键点与 3 类可见性）
   - 专为大角度头部姿态（Yaw ±90°、Pitch ±85°、Roll 360°）设计。
2. MediaPipe FaceLandmarker 后端（修正版对称 iBUG-68 映射 + 52 维 ARKit Blendshapes）
   - 轻量快速，并提供额外的 52 维面部动作基用于特征融合消融实验。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = CURRENT_DIR / "models"

DEFAULT_MEDIAPIPE_MODEL = MODELS_DIR / "face_landmarker.task"
DEFAULT_HRFFA_DETECTOR = MODELS_DIR / "deimv2_hgnetv2_n_wholebody49_boxes_only_webgpu.onnx"
DEFAULT_HRFFA_ALIGNER = MODELS_DIR / "hrffa_vitt_ibug68_1x3x256x256.onnx"

FEATURE_SCHEMA_VERSION = "ibug68_roll_v2"

# 标准 iBUG-68 解剖学对称映射（修正了旧版鼻尖错映至 195 以及下巴不对称问题）
MEDIAPIPE_TO_IBUG68: List[int] = [
    # 下巴轮廓 (0-16): 画面左耳(右颊) -> 下巴中点(8=152) -> 画面右耳(左颊)
    234, 93, 132, 58, 172, 136, 150, 148, 152, 377, 379, 365, 397, 288, 361, 323, 454,
    # 右眉 (17-21, 画面左侧外->内)
    70, 63, 105, 66, 107,
    # 左眉 (22-26, 画面右侧内->外)
    336, 296, 334, 293, 300,
    # 鼻梁至鼻尖 (27-30, 其中第 30 点为鼻尖顶点)
    168, 6, 5, 4,
    # 鼻底 (31-35, 画面左鼻翼 -> 鼻柱 -> 右鼻翼)
    98, 97, 2, 326, 327,
    # 右眼 (36-41, 画面左侧外眼角起顺时针)
    33, 160, 158, 133, 153, 144,
    # 左眼 (42-47, 画面右侧内眼角起顺时针)
    362, 385, 387, 263, 373, 380,
    # 嘴唇外轮廓 (48-59, 画面左嘴角起顺时针)
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    # 嘴唇内轮廓 (60-67, 画面左内角起顺时针)
    78, 82, 13, 312, 308, 317, 14, 87,
]
assert len(MEDIAPIPE_TO_IBUG68) == 68
# 向后兼容别名
MEDIAPIPE_TO_68 = MEDIAPIPE_TO_IBUG68

# 标准 iBUG-68 轮廓连接定义（用于 HUD 可视化）
IBUG68_CHAINS = (
    (list(range(0, 17)), False),    # 下巴轮廓
    (list(range(17, 22)), False),   # 右眉
    (list(range(22, 27)), False),   # 左眉
    (list(range(27, 31)), False),   # 鼻梁
    (list(range(31, 36)), False),   # 鼻底
    (list(range(36, 42)), True),    # 右眼
    (list(range(42, 48)), True),    # 左眼
    (list(range(48, 60)), True),    # 嘴唇外轮廓
    (list(range(60, 68)), True),    # 嘴唇内轮廓
)

# 3D 通用人脸模型点（与 OpenCV 相机坐标系一致：+X 向右, +Y 向下, +Z 朝向面部后方）
# 对应标准 iBUG-68 索引: 30 鼻尖, 8 下巴, 36 右外眼角, 45 左外眼角, 48 右嘴角, 54 左嘴角
PNP_IBUG68_INDICES = [30, 8, 36, 45, 48, 54]
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # 30: 鼻尖 (最靠近相机)
        (0.0, 330.0, 65.0),       # 8:  下巴 (+Y 向下)
        (-225.0, -170.0, 135.0),  # 36: 右外眼角 (画面左上方)
        (225.0, -170.0, 135.0),   # 45: 左外眼角 (画面右上方)
        (-150.0, 150.0, 125.0),   # 48: 右嘴角 (画面左下方)
        (150.0, 150.0, 125.0),    # 54: 左嘴角 (画面右下方)
    ],
    dtype=np.float64,
)

# MediaPipe 标准 52 维 ARKit Blendshapes 固定顺序（排除 _neutral）
BLENDSHAPE_NAMES: List[str] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]

# 36 维身份无关的几何表情特征固定顺序（纯由对齐后的 68 关键点计算，双后端通用）
GEO_FEATURE_NAMES: List[str] = [
    "ear_r", "ear_l", "ear", "ear_diff", "eye_h_r", "eye_h_l",
    "mar", "mar_inner", "mouth_width_ratio", "mouth_h_outer", "mouth_h_inner", "mouth_area",
    "smile_curv_r", "smile_curv_l", "smile_curvature",
    "lip_corner_eye_r", "lip_corner_eye_l", "lip_corner_nose_r", "lip_corner_nose_l",
    "upper_lip_nose", "lower_lip_chin", "upper_lip_thick", "lower_lip_thick",
    "inner_brow_dist",
    "brow_inner_h_r", "brow_inner_h_l",
    "brow_mid_h_r", "brow_mid_h_l", "brow_eye_dist",
    "brow_outer_h_r", "brow_outer_h_l",
    "brow_slope_r", "brow_slope_l",
    "brow_arch_r", "brow_arch_l",
    "yaw_proxy", "pitch_proxy",
]


def imread_unicode(path: str | Path) -> Optional[np.ndarray]:
    """Windows 中文路径安全读图。"""
    p = Path(path)
    if not p.exists():
        return None
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image_bgr: np.ndarray) -> bool:
    """Windows 中文路径安全写图。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        return False
    encoded.tofile(str(p))
    return True


def normalize_landmarks_68(pts_68: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    标准 68 关键点几何对齐与归一化（严格平移、尺度、面内 Roll 旋转不变）：
    1. 中心化：以鼻尖（索引 30）为原点。
    2. Roll 旋转对齐：根据左右眼中心连线逆向旋转，消除歪头（Roll）带来的坐标偏移。
    3. 姿态稳定尺度归一化：结合双瞳距 (IOD) 与眼中心-鼻尖纵距构建复合尺度，
       保持严格相似变换不变性，同时减轻大角度侧脸 (Yaw) 时水平瞳距缩短引起的纵向畸变。

    返回: (norm_vector[136], aligned_pts[68, 2], scale, roll_rad)
    """
    pts = np.asarray(pts_68, dtype=np.float64)
    nose_tip = pts[30]
    centered = pts - nose_tip

    eye_r = centered[36:42].mean(axis=0)
    eye_l = centered[42:48].mean(axis=0)
    d_eye = eye_l - eye_r
    roll_rad = float(np.arctan2(d_eye[1], d_eye[0]))

    cos_a = float(np.cos(-roll_rad))
    sin_a = float(np.sin(-roll_rad))
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    rotated = centered @ rot.T

    eye_r_rot = rotated[36:42].mean(axis=0)
    eye_l_rot = rotated[42:48].mean(axis=0)
    eye_mid_rot = 0.5 * (eye_r_rot + eye_l_rot)

    iod = float(np.linalg.norm(eye_l_rot - eye_r_rot))
    eye_to_nose = float(np.linalg.norm(eye_mid_rot))  # 鼻尖在原点 (0, 0)
    scale = max(0.5 * iod + 0.9 * eye_to_nose, 1e-6)

    aligned = (rotated / scale).astype(np.float32)
    return aligned.reshape(-1), aligned, scale, roll_rad


def _polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def calculate_geometric_metrics(aligned_pts: np.ndarray) -> Dict[str, float]:
    """
    基于已完成中心化、Roll 对齐与尺度归一化的 68 点计算 37 维可解释面部动作几何指标。
    坐标系约定：+x 向画面右，+y 向画面下，鼻尖在 (0, 0)，基准尺度为 1.0。
    """
    p = np.asarray(aligned_pts, dtype=np.float64)
    dist = lambda a, b: float(np.linalg.norm(p[a] - p[b]))

    # 1. 眼部几何 (EAR & 眼睑开合高度)
    r_eye_w = dist(36, 39) + 1e-6
    l_eye_w = dist(42, 45) + 1e-6
    eye_h_r = 0.5 * (dist(37, 41) + dist(38, 40))
    eye_h_l = 0.5 * (dist(43, 47) + dist(44, 46))
    ear_r = eye_h_r / r_eye_w
    ear_l = eye_h_l / l_eye_w
    ear = 0.5 * (ear_r + ear_l)
    ear_diff = abs(ear_r - ear_l)

    # 2. 嘴部几何 (MAR、嘴角上扬/下撇曲率、面积、唇厚与相对位置)
    mouth_w = dist(48, 54) + 1e-6
    mouth_w_in = dist(60, 64) + 1e-6
    mouth_h_outer = (dist(50, 58) + dist(51, 57) + dist(52, 56)) / 3.0
    mouth_h_inner = (dist(61, 67) + dist(62, 66) + dist(63, 65)) / 3.0
    mar = mouth_h_outer / mouth_w
    mar_inner = mouth_h_inner / mouth_w_in
    mouth_area = _polygon_area(p[60:68])

    mouth_center_y = 0.5 * (p[51, 1] + p[57, 1])
    # 图像坐标 y 向下为正：嘴角高于中心 -> 正值（微笑），嘴角低于中心 -> 负值（难过）
    smile_curv_r = float(mouth_center_y - p[48, 1])
    smile_curv_l = float(mouth_center_y - p[54, 1])
    smile_curvature = 0.5 * (smile_curv_r + smile_curv_l)

    eye_r_c = p[36:42].mean(axis=0)
    eye_l_c = p[42:48].mean(axis=0)
    lip_corner_eye_r = float(np.linalg.norm(p[48] - eye_r_c))
    lip_corner_eye_l = float(np.linalg.norm(p[54] - eye_l_c))
    lip_corner_nose_r = dist(48, 30)
    lip_corner_nose_l = dist(54, 30)
    upper_lip_nose = dist(51, 33)
    lower_lip_chin = dist(57, 8)
    upper_lip_thick = dist(51, 62)
    lower_lip_thick = dist(57, 66)

    # 3. 眉毛几何 (皱眉 AU4 vs 难过 AU1 vs 惊讶 AU1+2 核心判别特征)
    inner_brow_dist = dist(21, 22)
    brow_inner_h_r = float(p[39, 1] - p[21, 1])
    brow_inner_h_l = float(p[42, 1] - p[22, 1])
    brow_mid_h_r = float(eye_r_c[1] - p[19, 1])
    brow_mid_h_l = float(eye_l_c[1] - p[24, 1])
    brow_eye_dist = 0.5 * (brow_mid_h_r + brow_mid_h_l)
    brow_outer_h_r = float(p[36, 1] - p[17, 1])
    brow_outer_h_l = float(p[45, 1] - p[26, 1])

    # 眉斜率：内眉高于外眉为正（难过“八字眉”），内眉低于外眉为负（皱眉/愤怒“倒八字”）
    brow_slope_r = float(p[17, 1] - p[21, 1])
    brow_slope_l = float(p[26, 1] - p[22, 1])
    # 眉弓弯度：眉峰高于内外眉连线中点的程度
    brow_arch_r = float(0.5 * (p[17, 1] + p[21, 1]) - p[19, 1])
    brow_arch_l = float(0.5 * (p[26, 1] + p[22, 1]) - p[24, 1])

    # 4. 姿态与对称代理特征（帮助分类器自适应侧脸和俯仰带来的透视形变）
    d_r = abs(p[30, 0] - eye_r_c[0])
    d_l = abs(eye_l_c[0] - p[30, 0])
    yaw_proxy = float((d_l - d_r) / (d_l + d_r + 1e-6))
    eye_mid_y = 0.5 * (eye_r_c[1] + eye_l_c[1])
    upper_h = max(p[30, 1] - eye_mid_y, 1e-4)
    lower_h = max(mouth_center_y - p[30, 1], 1e-4)
    pitch_proxy = float((upper_h - lower_h) / (upper_h + lower_h + 1e-6))

    return {
        "ear_r": float(ear_r),
        "ear_l": float(ear_l),
        "ear": float(ear),
        "ear_diff": float(ear_diff),
        "eye_h_r": float(eye_h_r),
        "eye_h_l": float(eye_h_l),
        "mar": float(mar),
        "mar_inner": float(mar_inner),
        "mouth_width_ratio": float(mouth_w),
        "mouth_h_outer": float(mouth_h_outer),
        "mouth_h_inner": float(mouth_h_inner),
        "mouth_area": float(mouth_area),
        "smile_curv_r": float(smile_curv_r),
        "smile_curv_l": float(smile_curv_l),
        "smile_curvature": float(smile_curvature),
        "lip_corner_eye_r": float(lip_corner_eye_r),
        "lip_corner_eye_l": float(lip_corner_eye_l),
        "lip_corner_nose_r": float(lip_corner_nose_r),
        "lip_corner_nose_l": float(lip_corner_nose_l),
        "upper_lip_nose": float(upper_lip_nose),
        "lower_lip_chin": float(lower_lip_chin),
        "upper_lip_thick": float(upper_lip_thick),
        "lower_lip_thick": float(lower_lip_thick),
        "inner_brow_dist": float(inner_brow_dist),
        "brow_inner_h_r": float(brow_inner_h_r),
        "brow_inner_h_l": float(brow_inner_h_l),
        "brow_mid_h_r": float(brow_mid_h_r),
        "brow_mid_h_l": float(brow_mid_h_l),
        "brow_eye_dist": float(brow_eye_dist),
        "brow_outer_h_r": float(brow_outer_h_r),
        "brow_outer_h_l": float(brow_outer_h_l),
        "brow_slope_r": float(brow_slope_r),
        "brow_slope_l": float(brow_slope_l),
        "brow_arch_r": float(brow_arch_r),
        "brow_arch_l": float(brow_arch_l),
        "yaw_proxy": float(yaw_proxy),
        "pitch_proxy": float(pitch_proxy),
    }


def geo_dict_to_vector(geo: Dict[str, float]) -> np.ndarray:
    return np.array([float(geo.get(k, 0.0)) for k in GEO_FEATURE_NAMES], dtype=np.float32)


def blendshapes_dict_to_vector(bs: Dict[str, float]) -> np.ndarray:
    return np.array([float(bs.get(k, 0.0)) for k in BLENDSHAPE_NAMES], dtype=np.float32)


def estimate_head_pose_from_68(pts_68: np.ndarray, w: int, h: int) -> Dict[str, float]:
    """
    基于标准 iBUG-68 的 6 个稳定锚点利用 solvePnP 估计头部欧拉角 (Yaw, Pitch, Roll)。
    使用 RQDecomp3x3 保证角度连续且符号一致，避免万向节翻折跳变。
    """
    image_points = np.asarray(pts_68[PNP_IBUG68_INDICES], dtype=np.float64)
    focal_length = float(max(w, h))
    camera_matrix = np.array(
        [[focal_length, 0.0, w / 2.0], [0.0, focal_length, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # 初始化基于鼻尖像素位置的外参初值，避免偏中心人脸陷入 solvePnP 镜像翻折局部极小值
    tz = focal_length * 1.5
    tx = (image_points[0, 0] - w / 2.0) * tz / focal_length
    ty = (image_points[0, 1] - h / 2.0) * tz / focal_length
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[tx], [ty], [tz]], dtype=np.float64)

    ok, rot_vec, trans_vec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or float(trans_vec[2, 0]) <= 0.0:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    # 右手系旋转矩阵分解 (R = Rz(roll) @ Ry(yaw) @ Rx(pitch))，正面严格对应 (0, 0, 0)
    sy = float(np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2))
    if sy >= 1e-6:
        pitch = float(np.degrees(np.arctan2(rot_mat[2, 1], rot_mat[2, 2])))
        yaw = float(np.degrees(np.arctan2(-rot_mat[2, 0], sy)))
    else:
        pitch = float(np.degrees(np.arctan2(-rot_mat[1, 2], rot_mat[1, 1])))
        yaw = float(np.degrees(np.arctan2(-rot_mat[2, 0], sy)))

    # 用双目连线直接校准面内 Roll，更贴近视觉直觉
    eye_r = pts_68[36:42].mean(axis=0)
    eye_l = pts_68[42:48].mean(axis=0)
    roll_2d = float(np.degrees(np.arctan2(eye_l[1] - eye_r[1], eye_l[0] - eye_r[0])))

    return {
        "yaw": float(np.clip(yaw, -90.0, 90.0)),
        "pitch": float(np.clip(pitch, -90.0, 90.0)),
        "roll": float(np.clip(roll_2d, -180.0, 180.0)),
    }


def _pack_detection_result(
    backend_name: str,
    pts_68: np.ndarray,
    visibility_68: np.ndarray,
    w: int,
    h: int,
    head_bbox: Optional[Tuple[float, float, float, float]] = None,
    head_score: float = 1.0,
    blendshapes: Optional[Dict[str, float]] = None,
    infer_ms: float = 0.0,
) -> Dict:
    norm_vector, aligned_pts, scale, roll_rad = normalize_landmarks_68(pts_68)
    geo_metrics = calculate_geometric_metrics(aligned_pts)
    geo_vector = geo_dict_to_vector(geo_metrics)
    head_pose = estimate_head_pose_from_68(pts_68, w, h)
    vis = np.asarray(visibility_68, dtype=np.int64)
    bs_dict = blendshapes or {}

    if head_bbox is None:
        x1, y1 = float(np.min(pts_68[:, 0])), float(np.min(pts_68[:, 1]))
        x2, y2 = float(np.max(pts_68[:, 0])), float(np.max(pts_68[:, 1]))
        head_bbox = (x1, y1, x2, y2)

    return {
        "detected": True,
        "backend": backend_name,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "landmarks_68": pts_68.astype(np.float32),
        "visibility_68": vis,  # 0=outside, 1=occluded, 2=visible
        "visible_ratio": float(np.mean(vis == 2)),
        "aligned_landmarks_68": aligned_pts,
        "norm_vector": norm_vector,
        "geo_metrics": geo_metrics,
        "geo_vector": geo_vector,
        "blendshapes": bs_dict,
        "blendshape_vector": blendshapes_dict_to_vector(bs_dict),
        "head_pose": head_pose,
        "head_bbox": head_bbox,
        "head_score": float(head_score),
        "scale": float(scale),
        "roll_deg": float(np.degrees(roll_rad)),
        "infer_ms": float(infer_ms),
    }


class FaceFeatureExtractor:
    """MediaPipe FaceLandmarker 后端（修正标准 iBUG-68 + 可见性 + 52 维 Blendshapes）。"""

    backend_name = "mediapipe"

    def __init__(self, model_asset_path: Optional[str | Path] = None, static_mode: bool = False, max_faces: int = 1):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        path = Path(model_asset_path) if model_asset_path else DEFAULT_MEDIAPIPE_MODEL
        if not path.is_absolute():
            path = CURRENT_DIR / path
        if not path.exists():
            raise FileNotFoundError(
                f"[Error] 找不到 MediaPipe 模型: {path}。请先运行 python -m tools.download_model"
            )

        # 以字节流加载，规避 Windows 中文路径 C++ 层崩溃
        model_bytes = path.read_bytes()
        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=max_faces,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(options)
        self.static_mode = static_mode

    def close(self) -> None:
        self.detector.close()

    def process_frame(self, frame_bgr: np.ndarray) -> Dict:
        faces, infer_ms = self.process_faces(frame_bgr)
        return faces[0] if faces else {"detected": False, "backend": self.backend_name, "infer_ms": infer_ms}

    def process_faces(self, frame_bgr: np.ndarray) -> Tuple[List[Dict], float]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.detector.detect(mp_image)
        faces = []
        for face_idx, raw_landmarks in enumerate(result.face_landmarks):
            pts_68 = np.zeros((68, 2), dtype=np.float32)
            vis_68 = np.full(68, 2, dtype=np.int64)
            for i, idx in enumerate(MEDIAPIPE_TO_IBUG68):
                lm = raw_landmarks[idx]
                px, py = lm.x * w, lm.y * h
                pts_68[i] = (px, py)
                if px < 0.0 or px >= w or py < 0.0 or py >= h:
                    vis_68[i] = 0
                elif getattr(lm, "visibility", None) is not None and lm.visibility < 0.5:
                    vis_68[i] = 1
            bs_dict: Dict[str, float] = {}
            if face_idx < len(result.face_blendshapes or []):
                for cat in result.face_blendshapes[face_idx]:
                    if cat.category_name != "_neutral":
                        bs_dict[cat.category_name] = float(cat.score)
            packed = _pack_detection_result(
                backend_name=self.backend_name, pts_68=pts_68, visibility_68=vis_68,
                w=w, h=h, blendshapes=bs_dict, infer_ms=0.0,
            )
            packed["raw_mesh"] = raw_landmarks
            if packed.get("detected"):
                faces.append(packed)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        for face in faces:
            face["infer_ms"] = infer_ms
        return faces, infer_ms

    def process_cropped_face(self, frame_bgr: np.ndarray, pad_ratio: float = 0.20) -> Dict:
        """对紧裁剪公开数据集人脸（如 48x48 CK+ 或 100x100 RAF-DB）适度留边并放大，提高检出率。"""
        h, w = frame_bgr.shape[:2]
        pad = int(round(max(h, w) * pad_ratio))
        if pad > 0:
            padded = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        else:
            padded = frame_bgr
        resized = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_CUBIC)
        res = self.process_frame(resized)
        if not res["detected"]:
            # 回退：尝试无黑边直接放大检测
            resized_direct = cv2.resize(frame_bgr, (256, 256), interpolation=cv2.INTER_CUBIC)
            res = self.process_frame(resized_direct)
        return res

    # 兼容旧测试与调用接口
    def _normalize_landmarks(self, pts_68: np.ndarray) -> np.ndarray:
        norm_vector, _, _, _ = normalize_landmarks_68(pts_68)
        return norm_vector


class HRFFAFeatureExtractor:
    """
    HRFFA ONNX 高姿态鲁棒双阶段人脸关键点提取器：
    Stage 1: DEIMv2-Wholebody49 ONNX 整头检测 (class 7 = head)
    Stage 2: HRFFA-ViTT-256 ONNX 68 点关键点 + 3 类可见性预测 (0=出界, 1=遮蔽, 2=可见)

    视频模式下支持隔帧整头检测 + 帧间关键点头部跟踪 (detect_every=3)，
    在纯 CPU 上兼顾高实时帧率与大角度姿态鲁棒性。
    """

    backend_name = "hrffa"
    HEAD_CLASS_ID = 7

    def __init__(
        self,
        detector_path: Optional[str | Path] = None,
        aligner_path: Optional[str | Path] = None,
        head_score_threshold: float = 0.35,
        crop_pad: float = 0.05,
        detect_every: int = 3,
        static_mode: bool = False,
        intra_op_threads: int = 0,
    ):
        import onnxruntime as ort

        det_p = Path(detector_path) if detector_path else DEFAULT_HRFFA_DETECTOR
        aln_p = Path(aligner_path) if aligner_path else DEFAULT_HRFFA_ALIGNER
        if not det_p.is_absolute():
            det_p = CURRENT_DIR / det_p
        if not aln_p.is_absolute():
            aln_p = CURRENT_DIR / aln_p

        if not aln_p.exists():
            raise FileNotFoundError(
                f"[Error] 找不到 HRFFA ONNX 模型: {aln_p}。请先运行 python -m tools.download_model --backend hrffa"
            )
        if not static_mode and not det_p.exists():
            raise FileNotFoundError(
                f"[Error] 找不到 DEIMv2 头部检测 ONNX 模型: {det_p}。请先运行 python -m tools.download_model --backend hrffa"
            )

        so = ort.SessionOptions()
        so.log_severity_level = 3
        if intra_op_threads > 0:
            so.intra_op_num_threads = intra_op_threads
            so.inter_op_num_threads = 1

        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        # 全部以 bytes 内存加载，完全规避 Windows 中文目录问题
        self.aligner_sess = ort.InferenceSession(aln_p.read_bytes(), sess_options=so, providers=providers)
        aln_inp = self.aligner_sess.get_inputs()[0]
        self.aln_input_name = aln_inp.name
        self.aln_size = int(aln_inp.shape[2])

        self.detector_sess = None
        if det_p.exists():
            self.detector_sess = ort.InferenceSession(det_p.read_bytes(), sess_options=so, providers=providers)
            det_inp = self.detector_sess.get_inputs()[0]
            self.det_input_name = det_inp.name
            self.det_input_names = {i.name for i in self.detector_sess.get_inputs()}
            self.det_hw = (int(det_inp.shape[2]), int(det_inp.shape[3]))

        self.head_score_threshold = float(head_score_threshold)
        self.crop_pad = float(crop_pad)
        self.static_mode = bool(static_mode)
        self.detect_every = 1 if static_mode else max(1, int(detect_every))

        self._mean = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)

        self._frame_idx = 0
        self._smooth_box_state: Optional[Tuple[float, float, float, float]] = None  # (cx, cy, side, score)
        self._prev_lm_center: Optional[np.ndarray] = None
        self._prev_pts68: Optional[np.ndarray] = None
        self._missed_det: int = 0

    def close(self) -> None:
        self._smooth_box_state = None
        self._prev_lm_center = None
        self._prev_pts68 = None
        self._missed_det = 0

    def reset_tracker(self) -> None:
        self._frame_idx = 0
        self._smooth_box_state = None
        self._prev_lm_center = None
        self._prev_pts68 = None
        self._missed_det = 0

    def _detect_heads(self, frame_bgr: np.ndarray, max_faces: int = 4) -> List[Tuple[float, float, float, float, float]]:
        if self.detector_sess is None:
            return []
        img_h, img_w = frame_bgr.shape[:2]
        dh, dw = self.det_hw
        resized = cv2.resize(frame_bgr, (dw, dh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        inp = rgb.transpose(2, 0, 1).astype(np.float32)[None] / 255.0
        feed = {self.det_input_name: inp}
        if "orig_target_sizes" in self.det_input_names:
            feed["orig_target_sizes"] = np.array([[img_w, img_h]], dtype=np.float32)

        (pred,) = self.detector_sess.run(["label_xyxy_score"], feed)
        pred = pred[0]
        keep = (pred[:, 0].astype(np.int64) == self.HEAD_CLASS_ID) & (pred[:, 5] >= self.head_score_threshold)
        candidates = pred[keep]
        if len(candidates) == 0:
            return []

        ranked = []
        for _, x1, y1, x2, y2, score in candidates:
            if "orig_target_sizes" not in self.det_input_names:
                x1, x2 = x1 * img_w, x2 * img_w
                y1, y2 = y1 * img_h, y2 * img_h
            x1, x2 = float(np.clip(x1, 0, img_w - 1)), float(np.clip(x2, 0, img_w - 1))
            y1, y2 = float(np.clip(y1, 0, img_h - 1)), float(np.clip(y2, 0, img_h - 1))
            bw, bh = x2 - x1, y2 - y1
            if bw < 12 or bh < 12:
                continue
            # 优先选择画面中面积较大且高置信度的主目标头部
            priority = float(score) * (bw * bh) ** 0.35
            ranked.append((priority, (x1, y1, x2, y2, float(score))))
        result = []
        for _, box in sorted(ranked, key=lambda item: item[0], reverse=True):
            if all(self._box_iou_xyxy(box[:4], prev[:4]) < 0.55 for prev in result):
                result.append(box)
                if len(result) >= max_faces:
                    break
        return result

    def _detect_head(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
        boxes = self._detect_heads(frame_bgr, max_faces=1)
        return boxes[0] if boxes else None

    def process_faces(self, frame_bgr: np.ndarray, max_faces: int = 4) -> Tuple[List[Dict], float]:
        """One shared detector pass, independent alignment for each head; no single-face tracker state."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        faces = []
        for x1, y1, x2, y2, score in self._detect_heads(frame_bgr, max_faces=max_faces):
            cx, cy = (x1+x2)*.5, (y1+y2)*.5
            side = max(x2-x1, y2-y1, 12.)
            crop_box = (cx-side*.5, cy-side*.5, cx+side*.5, cy+side*.5)
            pts, vis = self._align_head(frame_bgr, crop_box)
            if np.count_nonzero(vis > 0) < 12 or not np.isfinite(pts).all():
                continue
            face = _pack_detection_result(
                backend_name=self.backend_name, pts_68=pts, visibility_68=vis,
                w=w, h=h, head_bbox=(x1,y1,x2,y2), head_score=score,
                blendshapes=None, infer_ms=0.0,
            )
            if face.get("detected"):
                faces.append(face)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        for face in faces:
            face["infer_ms"] = infer_ms
        return faces, infer_ms


    def _crop_transform(self, box: Tuple[float, float, float, float]) -> np.ndarray:
        x1, y1, x2, y2 = box
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(x2 - x1, y2 - y1, 4.0) * (1.0 + 2.0 * self.crop_pad)
        s = self.aln_size / side
        half = self.aln_size / 2.0
        return np.array(
            [[s, 0.0, half - s * cx], [0.0, s, half - s * cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def _align_head(
        self, frame_bgr: np.ndarray, box: Tuple[float, float, float, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = self._crop_transform(box)
        crop = cv2.warpPerspective(
            frame_bgr,
            T,
            (self.aln_size, self.aln_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0
        inp = ((rgb - self._mean) / self._std)[None]
        pts_norm, vis_logits = self.aligner_sess.run(["points", "vis_logits"], {self.aln_input_name: inp})
        crop_xy = pts_norm[0].astype(np.float64) * self.aln_size
        homo = np.concatenate([crop_xy, np.ones((len(crop_xy), 1), dtype=np.float64)], axis=1)
        img_xy = (np.linalg.inv(T) @ homo.T).T[:, :2].astype(np.float32)
        vis = vis_logits[0].argmax(axis=1).astype(np.int64)
        return img_xy, vis

    @staticmethod
    def _box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return float(inter / union) if union > 0.0 else 0.0

    def process_frame(self, frame_bgr: np.ndarray) -> Dict:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        run_detector = (self._smooth_box_state is None) or (self._frame_idx % self.detect_every == 0)
        self._frame_idx += 1

        if run_detector:
            det = self._detect_head(frame_bgr)
            if det is None:
                if self._smooth_box_state is not None and self._missed_det < 2:
                    self._missed_det += 1
                else:
                    self._smooth_box_state = None
                    self._prev_lm_center = None
                    self._prev_pts68 = None
                    self._missed_det = 0
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    return {"detected": False, "backend": self.backend_name, "infer_ms": infer_ms}
            else:
                self._missed_det = 0
                dx1, dy1, dx2, dy2, dscore = det
                det_cx = 0.5 * (dx1 + dx2)
                det_cy = 0.5 * (dy1 + dy2)
                det_side = max(dx2 - dx1, dy2 - dy1, 12.0)

                if self._smooth_box_state is None:
                    self._smooth_box_state = (det_cx, det_cy, det_side, dscore)
                    self._prev_pts68 = None
                    self._prev_lm_center = None
                else:
                    cx, cy, side, _ = self._smooth_box_state
                    prev_xyxy = (cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side)
                    det_xyxy = (dx1, dy1, dx2, dy2)
                    if self._box_iou_xyxy(prev_xyxy, det_xyxy) < 0.25:
                        self._smooth_box_state = (det_cx, det_cy, det_side, dscore)
                        self._prev_pts68 = None
                        self._prev_lm_center = None
                    else:
                        # 自适应死区速度 EMA：静止时强滤波消除抖动，快速移动时自动提速跟随
                        rel_shift = float(np.hypot(det_cx - cx, det_cy - cy) / max(side, 1.0))
                        rel_scale = float(abs(det_side - side) / max(side, 1.0))
                        a_pos = 0.08 if rel_shift < 0.022 else float(np.clip(rel_shift * 4.5, 0.12, 0.85))
                        a_side = 0.06 if rel_scale < 0.05 else float(np.clip(rel_scale * 3.0, 0.10, 0.65))
                        ncx = (1.0 - a_pos) * cx + a_pos * det_cx
                        ncy = (1.0 - a_pos) * cy + a_pos * det_cy
                        nside = (1.0 - a_side) * side + a_side * det_side
                        self._smooth_box_state = (ncx, ncy, nside, dscore)

        cx, cy, side, score = self._smooth_box_state
        # 严格保持正方形裁剪框供 _align_head 使用，避免靠近画面边缘时裁剪纵横比畸变
        crop_box = (cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side)
        disp_box = (
            float(np.clip(crop_box[0], 0, w - 1)),
            float(np.clip(crop_box[1], 0, h - 1)),
            float(np.clip(crop_box[2], 0, w - 1)),
            float(np.clip(crop_box[3], 0, h - 1)),
        )

        pts_68, vis_68 = self._align_head(frame_bgr, crop_box)

        # 若整脸关键点几乎全部在画面外，则视为丢脸
        if np.sum(vis_68 > 0) < 12:
            self._smooth_box_state = None
            self._prev_lm_center = None
            self._prev_pts68 = None
            self._missed_det = 0
            infer_ms = (time.perf_counter() - t0) * 1000.0
            return {"detected": False, "backend": self.backend_name, "infer_ms": infer_ms}

        # 非检测帧仅按内脸关键点质心位移平移 (cx, cy)，严格保持 side 不变，彻底消除缩框-回弹锯齿
        lm_center = pts_68[17:].mean(axis=0)
        if not self.static_mode and not run_detector and self._prev_lm_center is not None:
            delta = lm_center - self._prev_lm_center
            if float(np.linalg.norm(delta)) > 1.2:
                cx += 0.65 * float(delta[0])
                cy += 0.65 * float(delta[1])
                self._smooth_box_state = (cx, cy, side, score)
        self._prev_lm_center = lm_center

        # 视频模式逐点自适应稳定器：抑制静止帧关键点高频微抖，同时保留真实表情动作速度
        if not self.static_mode:
            if self._prev_pts68 is not None:
                disp = np.linalg.norm(pts_68 - self._prev_pts68, axis=1, keepdims=True) / max(side, 1.0)
                w_pt = np.clip((disp - 0.003) / 0.012, 0.28, 0.92).astype(np.float32)
                pts_68 = w_pt * pts_68 + (1.0 - w_pt) * self._prev_pts68
            self._prev_pts68 = pts_68.copy()

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return _pack_detection_result(
            backend_name=self.backend_name,
            pts_68=pts_68,
            visibility_68=vis_68,
            w=w,
            h=h,
            head_bbox=disp_box,
            head_score=score,
            blendshapes=None,
            infer_ms=infer_ms,
        )

    def process_cropped_face(self, frame_bgr: np.ndarray, pad_ratio: float = 0.16) -> Dict:
        """
        对紧裁剪的公开表情数据集图像（如 100x100 RAF-DB 或 48x48 CK+）直接执行 HRFFA 68 点对齐，
        通过等比黑边填充匹配 HRFFA 头部框上下文，无需先跑整身头部检测。
        """
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        pad = int(round(max(h, w) * pad_ratio))
        if pad > 0:
            canvas = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        else:
            canvas = frame_bgr
        ch, cw = canvas.shape[:2]
        box = (0.0, 0.0, float(cw - 1), float(ch - 1))
        pts_68, vis_68 = self._align_head(canvas, box)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return _pack_detection_result(
            backend_name=self.backend_name,
            pts_68=pts_68,
            visibility_68=vis_68,
            w=cw,
            h=ch,
            head_bbox=box,
            head_score=1.0,
            blendshapes=None,
            infer_ms=infer_ms,
        )

    def _normalize_landmarks(self, pts_68: np.ndarray) -> np.ndarray:
        norm_vector, _, _, _ = normalize_landmarks_68(pts_68)
        return norm_vector


def create_feature_extractor(backend: str = "hrffa", static_mode: bool = False, **kwargs):
    """统一工厂：创建 HRFFA ONNX 或 MediaPipe 后端。"""
    b = backend.lower().strip()
    if b == "hrffa":
        return HRFFAFeatureExtractor(static_mode=static_mode, **kwargs)
    if b == "mediapipe":
        return FaceFeatureExtractor(static_mode=static_mode, **kwargs)
    raise ValueError(f"不支持的关键点后端: {backend}，可选 'hrffa' 或 'mediapipe'")
