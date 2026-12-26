"""
classifier.py
任务 B 核心模块：表情分类器训练、跨人/跨集严格评测、特征消融与可视化图表导出。

核心改进（相对旧版 v1）：
1. 完整支持 5 类目标表情（含 neutral 自然类），彻底解决旧版 CK+ 模型无法识别平静表情的缺陷。
2. 全部模型封装为 sklearn Pipeline (StandardScaler -> Classifier)，确保缩放参数严格在折内/训练集内拟合，零泄漏。
3. 支持三种经典轻量分类器对比：SVM (RBF)、MLP (多层感知机)、RandomForest / HistGradientBoosting。
4. 支持特征消融对比：
   - landmarks         : 136 维 Roll 对齐归一化 68 关键点坐标（基础输入）
   - landmarks_geo     : 136 维关键点 + 37 维关键点派生几何特征（173 维，HRFFA 与 MediaPipe 通用）
   - landmarks_geo_vis : 173 维 + 68 维可见性编码（241 维，遮蔽感知）
   - fused_blendshapes : 173 维 + 51 维 MediaPipe Blendshapes（224 维，高精度融合分支）
5. 训练集专用水平镜像增强（按 iBUG-68 解剖学对称置换左右点并翻转 x），提升左右侧脸对称鲁棒性。
6. 自动输出 Accuracy、Macro-F1、各类别 Recall、混淆矩阵热力图与按头部偏航角 (Yaw) 分桶的性能分析。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from core.feature_extractor import (
    BLENDSHAPE_NAMES,
    FEATURE_SCHEMA_VERSION,
    GEO_FEATURE_NAMES,
    calculate_geometric_metrics,
    geo_dict_to_vector,
)

CURRENT_DIR = Path(__file__).resolve().parents[1]

EXPRESSION_CLASSES = ["neutral", "smile", "surprise", "sad"]
SEVEN_EXPRESSION_CLASSES = EXPRESSION_CLASSES + ["anger", "disgust", "fear"]
EXPRESSION_NAMES_ZH = {
    "neutral": "自然 (Neutral)",
    "smile": "微笑 (Smile)",
    "surprise": "惊讶 (Surprise)",
    "sad": "难过 (Sad)",
    "disgust": "厌恶 (Disgust)",
    "anger": "愤怒 (Anger)",
    "fear": "害怕 (Fear)",
}

# 标准 iBUG-68 水平镜像对称索引置换表（满足 perm[perm] == arange(68)）
IBUG68_MIRROR_PERM = np.array(
    [
        # 下巴 0..16 <-> 16..0
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        # 眉毛 17..26 <-> 26..17
        26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        # 鼻梁 27..30 不变
        27, 28, 29, 30,
        # 鼻底 31..35 <-> 35..31
        35, 34, 33, 32, 31,
        # 眼睛 36..41 <-> 42..47
        45, 44, 43, 42, 47, 46,
        39, 38, 37, 36, 41, 40,
        # 外唇 48..59
        54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55,
        # 内唇 60..67
        64, 63, 62, 61, 60, 67, 66, 65,
    ],
    dtype=np.int64,
)
assert np.array_equal(IBUG68_MIRROR_PERM[IBUG68_MIRROR_PERM], np.arange(68))


def _build_blendshape_mirror_perm() -> np.ndarray:
    name_to_idx = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}
    perm = []
    for name in BLENDSHAPE_NAMES:
        if "Left" in name:
            swapped = name.replace("Left", "Right")
            perm.append(name_to_idx.get(swapped, name_to_idx[name]))
        elif "Right" in name:
            swapped = name.replace("Right", "Left")
            perm.append(name_to_idx.get(swapped, name_to_idx[name]))
        else:
            perm.append(name_to_idx[name])
    return np.array(perm, dtype=np.int64)


BLENDSHAPE_MIRROR_PERM = _build_blendshape_mirror_perm()


def get_feature_columns(feature_set: str) -> List[str]:
    lm_cols = [f"feat_{i}" for i in range(136)]
    geo_cols = [f"geo_{k}" for k in GEO_FEATURE_NAMES]
    vis_cols = [f"vis_{i}" for i in range(68)]
    bs_cols = [f"bs_{k}" for k in BLENDSHAPE_NAMES]

    fs = feature_set.lower().strip()
    if fs == "landmarks":
        return lm_cols
    if fs == "landmarks_geo":
        return lm_cols + geo_cols
    if fs == "landmarks_geo_vis":
        return lm_cols + geo_cols + vis_cols
    if fs == "fused_blendshapes":
        return lm_cols + geo_cols + bs_cols
    raise ValueError(f"未知特征组合: {feature_set}")


def extract_feature_vector_from_result(feat_res: Dict, feature_set: str) -> np.ndarray:
    """根据已加载模型记录的 feature_set 自动拼接精确一致的推理特征向量。"""
    norm_vec = np.asarray(feat_res["norm_vector"], dtype=np.float32).reshape(-1)
    fs = feature_set.lower().strip()
    if fs == "landmarks":
        return norm_vec

    geo_vec = feat_res.get("geo_vector")
    if geo_vec is None:
        geo_vec = geo_dict_to_vector(feat_res.get("geo_metrics", {}))
    geo_vec = np.asarray(geo_vec, dtype=np.float32).reshape(-1)
    if fs == "landmarks_geo":
        return np.concatenate([norm_vec, geo_vec])

    if fs == "landmarks_geo_vis":
        vis = np.asarray(feat_res.get("visibility_68", np.full(68, 2)), dtype=np.float32).reshape(-1)
        return np.concatenate([norm_vec, geo_vec, vis])

    if fs == "fused_blendshapes":
        bs_vec = feat_res.get("blendshape_vector")
        if bs_vec is None:
            raise ValueError("该模型需要 MediaPipe Blendshapes 特征，但当前提取结果不包含 blendshapes")
        bs_vec = np.asarray(bs_vec, dtype=np.float32).reshape(-1)
        return np.concatenate([norm_vec, geo_vec, bs_vec])

    raise ValueError(f"未知特征组合: {feature_set}")


def augment_mirror_training_data(
    X: np.ndarray, y: np.ndarray, feature_set: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    仅在训练集上执行水平镜像数据增强（零测试泄漏）：
    - 将 68 点归一化坐标按解剖学左右对称表置换，并将 x 坐标取反；
    - 由镜像后的 68 点重新精确计算 37 维几何特征；
    - 同步镜像可见性与 Blendshapes 的 Left/Right 通道。
    """
    n = len(X)
    pts = X[:, :136].reshape(n, 68, 2).copy()
    pts_mir = pts[:, IBUG68_MIRROR_PERM, :]
    pts_mir[:, :, 0] *= -1.0
    lm_mir = pts_mir.reshape(n, 136).astype(np.float32)

    fs = feature_set.lower().strip()
    if fs == "landmarks":
        X_mir = lm_mir
    else:
        geo_list = [geo_dict_to_vector(calculate_geometric_metrics(pts_mir[i])) for i in range(n)]
        geo_mir = np.vstack(geo_list).astype(np.float32)
        if fs == "landmarks_geo":
            X_mir = np.hstack([lm_mir, geo_mir])
        elif fs == "landmarks_geo_vis":
            vis = X[:, 136 + len(GEO_FEATURE_NAMES) : 136 + len(GEO_FEATURE_NAMES) + 68]
            vis_mir = vis[:, IBUG68_MIRROR_PERM].astype(np.float32)
            X_mir = np.hstack([lm_mir, geo_mir, vis_mir])
        elif fs == "fused_blendshapes":
            bs = X[:, 136 + len(GEO_FEATURE_NAMES) : 136 + len(GEO_FEATURE_NAMES) + len(BLENDSHAPE_NAMES)]
            bs_mir = bs[:, BLENDSHAPE_MIRROR_PERM].astype(np.float32)
            X_mir = np.hstack([lm_mir, geo_mir, bs_mir])
        else:
            raise ValueError(f"未知特征组合: {feature_set}")

    return np.vstack([X, X_mir]), np.concatenate([y, y])


def compute_mild_class_weights(y: np.ndarray, power: float = 0.5) -> Dict[str, float]:
    """平方根逆频次类别权重：既缓解少数类 (frown) 召回偏低，又避免过度加权导致自然表情误报。"""
    classes, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    k = float(len(classes))
    return {str(c): float((total / (k * cnt)) ** power) for c, cnt in zip(classes, counts)}


class StringLabelMLP(BaseEstimator, ClassifierMixin):
    """兼容 scikit-learn 1.8 的 MLP 封装：内部将字符串标签编码为整数，确保 early_stopping 稳定运行。"""

    def __init__(
        self,
        hidden_layer_sizes=(256, 128),
        alpha=3e-3,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=350,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        self._le = LabelEncoder()
        y_enc = self._le.fit_transform(np.asarray(y, dtype=str))
        self.classes_ = self._le.classes_
        self._mlp = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            alpha=self.alpha,
            batch_size=min(self.batch_size, max(16, len(y_enc) // 4)),
            learning_rate="adaptive",
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            early_stopping=self.early_stopping and len(y_enc) >= 100,
            validation_fraction=self.validation_fraction,
            n_iter_no_change=self.n_iter_no_change,
            random_state=self.random_state,
        )
        if sample_weight is not None:
            self._mlp.fit(X, y_enc, sample_weight=sample_weight)
        else:
            self._mlp.fit(X, y_enc)
        return self

    def predict(self, X):
        return self._le.inverse_transform(self._mlp.predict(X))

    def predict_proba(self, X):
        return self._mlp.predict_proba(X)


def build_classifier(
    model_type: str,
    y_train: Optional[np.ndarray] = None,
    balance_power: float = 0.5,
    need_proba: bool = True,
) -> Pipeline:
    mt = model_type.lower().strip()
    cw = compute_mild_class_weights(y_train, power=balance_power) if (y_train is not None and balance_power > 0) else None

    if mt == "svm":
        est = SVC(
            kernel="rbf",
            C=5.0,
            gamma="scale",
            class_weight=cw,
            probability=need_proba,
            cache_size=1024,
            random_state=42,
        )
    elif mt == "mlp":
        est = StringLabelMLP(
            hidden_layer_sizes=(256, 128),
            alpha=3e-3,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=350,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )
    elif mt == "rf":
        est = RandomForestClassifier(
            n_estimators=300,
            max_depth=24,
            min_samples_leaf=2,
            class_weight=cw,
            n_jobs=-1,
            random_state=42,
        )
    elif mt == "hgb":
        est = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
    else:
        raise ValueError(f"未知模型类型: {model_type}，可选 svm / mlp / rf / hgb")

    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def _fit_pipeline_with_balance(
    pipe: Pipeline,
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    balance_power: float = 0.5,
) -> Pipeline:
    mt = model_type.lower().strip()
    if mt == "hgb" and balance_power > 0:
        cw = compute_mild_class_weights(y_train, power=balance_power)
        sw = np.array([cw[str(lbl)] for lbl in y_train], dtype=np.float64)
        pipe.fit(X_train, y_train, clf__sample_weight=sw)
    elif mt == "mlp" and balance_power > 0:
        # 对 MLP 使用温和的少数类过采样（仅限训练集内部，防止小类欠拟合）
        rng = np.random.default_rng(42)
        classes, counts = np.unique(y_train, return_counts=True)
        target_ref = int(np.median(counts))
        idx_list = [np.arange(len(y_train))]
        for c, cnt in zip(classes, counts):
            if cnt < target_ref:
                c_idx = np.where(y_train == c)[0]
                extra = int((target_ref - cnt) * balance_power)
                if extra > 0:
                    idx_list.append(rng.choice(c_idx, size=extra, replace=True))
        all_idx = np.concatenate(idx_list)
        rng.shuffle(all_idx)
        pipe.fit(X_train[all_idx], y_train[all_idx])
    else:
        pipe.fit(X_train, y_train)
    return pipe


def apply_class_score_weights(probs, classes, weights=None):
    """Optional validation-selected cost adjustment; output is a score, not calibrated probability."""
    arr = np.asarray(probs, dtype=float).copy()
    if weights:
        arr *= np.asarray([float(weights.get(str(c), 1.0)) for c in classes])
        total = arr.sum(axis=-1, keepdims=True)
        arr = np.divide(arr, total, out=np.zeros_like(arr), where=total > 0)
    return arr


class ExpressionClassifier:
    """表情分类推理器：支持自动适配模型特征 schema，兼容旧版规则模式作为对比基线。"""

    def __init__(self, model_path: Optional[str | Path] = None):
        self.classes: List[str] = list(EXPRESSION_CLASSES)
        self.model = None
        self.model_path: Optional[str] = None
        self.metadata: Dict = {}
        self.feature_set: str = "landmarks"
        self.expected_backend: Optional[str] = None
        self.model_type: str = "rules"
        self.rejection_threshold: float = 0.45  # legacy provisional fallback; v3 derives it from validation
        self.min_visible_ratio: float = 0.10

        if model_path:
            p = Path(model_path)
            if not p.is_absolute():
                p = CURRENT_DIR / p
            if p.exists():
                self.load_model(p)
            else:
                print(f"[Info] 未找到模型文件 {p}，将回退至规则引擎。")

    def load_model(self, path: str | Path) -> None:
        p = Path(path)
        data = joblib.load(p)
        self.model = data.get("model")
        if self.model is None:
            raise ValueError(f"模型文件 {p} 中缺少 'model' 对象")
        self.classes = [str(c) for c in self.model.classes_]
        self.model_path = str(p)
        self.metadata = {k: v for k, v in data.items() if k != "model"}
        self.feature_set = str(data.get("feature_set", "landmarks"))
        self.expected_backend = data.get("backend")
        self.model_type = str(data.get("type", type(self.model).__name__))
        self.rejection_threshold = float(data.get("rejection_threshold", 0.45))
        self.min_visible_ratio = float(data.get("min_visible_ratio", 0.70 if self.expected_backend == "mediapipe" else 0.10))
        print(
            f"[Success] 加载模型: {p.name} | type={self.model_type} | "
            f"feature_set={self.feature_set} | classes={self.classes}"
        )

    def predict_many(self, features: Sequence[Dict], use_ml_model: bool = True) -> List[Tuple[str, float, Dict[str, float]]]:
        """Classify all faces in one model invocation, preserving input order."""
        if not features:
            return []
        if not use_ml_model:
            return [self.predict(feat_res=f, use_ml_model=False) for f in features]
        if self.model is None:
            raise ValueError("ML engine requested but no model is loaded")
        expected_schema = self.metadata.get("feature_schema")
        vectors = []
        for feature in features:
            if self.expected_backend and feature.get("backend") is not None and self.expected_backend != feature.get("backend"):
                raise ValueError("Model backend mismatch")
            if expected_schema and feature.get("feature_schema") is not None and expected_schema != feature.get("feature_schema"):
                raise ValueError("Model feature schema mismatch")
            vectors.append(extract_feature_vector_from_result(feature, self.feature_set))
        x = np.stack(vectors)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(x)
        else:
            decision = np.asarray(self.model.decision_function(x))
            if decision.ndim == 1:
                decision = np.column_stack((-decision, decision))
            exp_d = np.exp(decision - np.max(decision, axis=1, keepdims=True))
            probs = exp_d / exp_d.sum(axis=1, keepdims=True)
        probs = apply_class_score_weights(probs, self.classes, self.metadata.get("class_score_weights"))
        result = []
        for row in probs:
            best = int(np.argmax(row))
            result.append((self.classes[best], float(row[best]), {c:float(v) for c,v in zip(self.classes,row)}))
        return result

    def predict(
        self,
        norm_vector: Optional[np.ndarray] = None,
        geo_metrics: Optional[Dict[str, float]] = None,
        blendshapes: Optional[Dict[str, float]] = None,
        use_ml_model: bool = True,
        feat_res: Optional[Dict] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        if use_ml_model:
            if feat_res is not None:
                return self.predict_many([feat_res])[0]
            if self.model is None:
                raise ValueError("ML engine requested but no model is loaded")

            if norm_vector is None:
                raise ValueError("norm_vector or feat_res is required for ML inference")
            if self.feature_set == "landmarks":
                vec = np.asarray(norm_vector, dtype=np.float32).reshape(-1)
            else:
                pseudo = {"norm_vector": norm_vector, "geo_metrics": geo_metrics or {}, "blendshapes": blendshapes or {}}
                vec = extract_feature_vector_from_result(pseudo, self.feature_set)

            x = vec.reshape(1, -1)
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(x)[0]
            else:
                decision = self.model.decision_function(x)[0]
                exp_d = np.exp(decision - np.max(decision))
                probs = exp_d / np.sum(exp_d)

            probs = apply_class_score_weights(probs, self.classes, self.metadata.get("class_score_weights"))
            best_idx = int(np.argmax(probs))
            pred_label = self.classes[best_idx]
            conf = float(probs[best_idx])
            prob_dict = {cls_name: float(p) for cls_name, p in zip(self.classes, probs)}
            return pred_label, conf, prob_dict

        # 规则模式（仅作 MediaPipe 对照基线，非主要 ML 方案）
        g = geo_metrics if geo_metrics is not None else (feat_res.get("geo_metrics") if feat_res else {})
        b = blendshapes if blendshapes is not None else (feat_res.get("blendshapes") if feat_res else {})
        return self._predict_facs(g, b)

    def _predict_facs(self, geo: Optional[Dict], bs: Optional[Dict]) -> Tuple[str, float, Dict[str, float]]:
        bs = bs or {}
        geo = geo or {}
        classes = EXPRESSION_CLASSES
        scores = {c: 0.1 for c in classes}
        scores["neutral"] = 1.0

        smile_bs = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        smile_dimple = 0.5 * (bs.get("mouthDimpleLeft", 0.0) + bs.get("mouthDimpleRight", 0.0))
        smile_curv = geo.get("smile_curvature", 0.0)
        smile_strength = smile_bs * 1.5 + smile_dimple * 0.5
        if smile_curv > 0.04:
            smile_strength += (smile_curv - 0.03) * 8.0
        if smile_strength > 0.18:
            scores["smile"] += smile_strength * 5.5
            scores["neutral"] -= min(0.8, smile_strength * 1.8)

        jaw_open = bs.get("jawOpen", 0.0)
        brow_inner_up = bs.get("browInnerUp", 0.0)
        mar = geo.get("mar", 0.15)
        surprise_strength = jaw_open * 1.7 + brow_inner_up * 0.5
        if mar > 0.42:
            surprise_strength += (mar - 0.35) * 5.0
        if surprise_strength > 0.22:
            scores["surprise"] += surprise_strength * 5.2
            scores["neutral"] -= min(0.8, surprise_strength * 1.8)

        mouth_frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
        mouth_roll = bs.get("mouthRollLower", 0.0)
        sad_strength = mouth_frown * 1.6 + mouth_roll * 0.6
        if smile_curv < -0.05:
            sad_strength += (-smile_curv - 0.03) * 5.0
        if sad_strength > 0.20:
            scores["sad"] += sad_strength * 4.8
            scores["neutral"] -= min(0.8, sad_strength * 1.8)

        arr = np.array([scores[c] for c in classes], dtype=np.float64)
        exp_s = np.exp(arr - np.max(arr))
        probs = exp_s / np.sum(exp_s)
        prob_dict = {c: float(p) for c, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        return classes[best_idx], float(probs[best_idx]), prob_dict


def load_feature_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"数据集文件不存在: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def compute_metrics_summary(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Optional[Sequence[str]] = None
) -> Dict:
    y_t = np.asarray(y_true, dtype=str)
    y_p = np.asarray(y_pred, dtype=str)
    lbls = list(labels) if labels is not None else sorted(np.unique(y_t).tolist())
    cm = confusion_matrix(y_t, y_p, labels=lbls)
    recalls = recall_score(y_t, y_p, labels=lbls, average=None, zero_division=0)
    f1s = f1_score(y_t, y_p, labels=lbls, average=None, zero_division=0)
    return {
        "samples": int(len(y_t)),
        "labels": lbls,
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_f1": float(f1_score(y_t, y_p, labels=lbls, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, labels=lbls, average="weighted", zero_division=0)),
        "per_class_recall": {l: float(r) for l, r in zip(lbls, recalls)},
        "per_class_f1": {l: float(f) for l, f in zip(lbls, f1s)},
        "confusion_matrix": cm.tolist(),
    }


def evaluate_by_pose_buckets(
    y_true: np.ndarray, y_pred: np.ndarray, yaw_deg: np.ndarray, labels: Sequence[str]
) -> Dict[str, Dict]:
    """按头部偏航角 |Yaw| 分桶评估性能稳定性（正面 / 中度侧转 / 大角度侧脸）。"""
    abs_yaw = np.abs(np.asarray(yaw_deg, dtype=np.float64))
    buckets = [
        ("frontal_0_15", (abs_yaw < 15.0)),
        ("moderate_15_30", (abs_yaw >= 15.0) & (abs_yaw < 30.0)),
        ("large_30_plus", (abs_yaw >= 30.0)),
    ]
    out: Dict[str, Dict] = {}
    for name, mask in buckets:
        n = int(np.sum(mask))
        if n == 0:
            out[name] = {"samples": 0, "accuracy": None, "macro_f1": None}
            continue
        m = compute_metrics_summary(y_true[mask], y_pred[mask], labels=labels)
        out[name] = {
            "samples": n,
            "accuracy": round(m["accuracy"], 4),
            "macro_f1": round(m["macro_f1"], 4),
        }
    return out


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: Sequence[str],
    title: str,
    save_path: str | Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized Recall", fontsize=9)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(title, fontsize=11, pad=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            cnt = int(cm_arr[i, j])
            txt_color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val * 100:.1f}%\n({cnt})", ha="center", va="center", color=txt_color, fontsize=9)

    fig.tight_layout()
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p), dpi=160)
    plt.close(fig)


def train_and_evaluate(
    csv_path: str | Path,
    model_type: str = "svm",
    n_splits: int = 5,
    save_path: Optional[str | Path] = None,
    feature_set: str = "landmarks",
    mirror_augment: bool = True,
    balance_power: float = 0.5,
) -> Tuple[pd.DataFrame, Dict]:
    """
    跨受试者 GroupKFold 评测（适用于 CK+ 或自采多人数据）：
    - 严格按 subject_id 隔离训练与测试受试者；
    - 仅在每折训练集内执行镜像增强与 StandardScaler 拟合；
    - 评测完成后使用全量数据重训并保存自描述模型包。
    """
    df = load_feature_table(csv_path)
    feature_cols = get_feature_columns(feature_set)
    required = ["subject_id", "label", *feature_cols]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要列: {missing[:5]} (共缺 {len(missing)} 列)")
    if df[required].isna().any().any() or not np.isfinite(df[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError("数据包含缺失值或非有限数值 (NaN/Inf)")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()
    groups = df["subject_id"].astype(str).to_numpy()

    unique_subjects = int(len(np.unique(groups)))
    if unique_subjects < 2 or n_splits < 2:
        raise ValueError("Cross-subject evaluation requires at least two subjects and folds")

    gkf = GroupKFold(n_splits=min(n_splits, unique_subjects))
    all_y_true: List[str] = []
    all_y_pred: List[str] = []

    print(
        f"\n==== [{Path(csv_path).name}] {model_type.upper()} | feat={feature_set} ({X.shape[1]}D) | "
        f"GroupKFold ({gkf.get_n_splits()} folds, {unique_subjects} subjects) ===="
    )
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        if mirror_augment:
            X_tr, y_tr = augment_mirror_training_data(X_tr, y_tr, feature_set)

        pipe = build_classifier(model_type, y_train=y_tr, balance_power=balance_power, need_proba=False)
        _fit_pipeline_with_balance(pipe, model_type, X_tr, y_tr, balance_power=balance_power)
        preds = pipe.predict(X_te)
        all_y_true.extend(y_te.tolist())
        all_y_pred.extend(preds.tolist())
        print(f"  Fold {fold_idx}/{gkf.get_n_splits()} Acc={accuracy_score(y_te, preds)*100:.2f}%")

    ordered_labels = [c for c in EXPRESSION_CLASSES if c in set(all_y_true)] + sorted(
        set(all_y_true) - set(EXPRESSION_CLASSES)
    )
    metrics = compute_metrics_summary(all_y_true, all_y_pred, labels=ordered_labels)
    print(classification_report(all_y_true, all_y_pred, labels=ordered_labels, digits=4, zero_division=0))
    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"True_{l}" for l in ordered_labels],
        columns=[f"Pred_{l}" for l in ordered_labels],
    )
    print(cm_df)

    if save_path:
        X_full, y_full = (
            augment_mirror_training_data(X, y, feature_set) if mirror_augment else (X, y)
        )
        final_pipe = build_classifier(model_type, y_train=y_full, balance_power=balance_power)
        _fit_pipeline_with_balance(final_pipe, model_type, X_full, y_full, balance_power=balance_power)
        backend_val = str(df["backend"].iloc[0]) if "backend" in df.columns else "unknown"
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": final_pipe,
                "classes": [str(c) for c in final_pipe.classes_],
                "type": model_type,
                "backend": backend_val,
                "feature_set": feature_set,
                "feature_cols": feature_cols,
                "feature_schema": str(df["feature_schema"].iloc[0]) if "feature_schema" in df.columns else FEATURE_SCHEMA_VERSION,
                "training_samples": int(len(df)),
                "training_subjects": unique_subjects,
                "mirror_augmented": bool(mirror_augment),
                "cv_accuracy": metrics["accuracy"],
                "cv_macro_f1": metrics["macro_f1"],
                "metrics": metrics,
            },
            out_p,
        )
        print(f"[Saved] 模型已保存至: {out_p}")

    return cm_df, metrics


def train_and_evaluate_split_dataset(
    data_path: str | Path,
    model_type: str = "mlp",
    feature_set: str = "landmarks_geo",
    save_path: Optional[str | Path] = None,
    mirror_augment: bool = True,
    balance_power: float = 0.5,
    val_ratio: float = 0.15,
    cm_plot_path: Optional[str | Path] = None,
) -> Dict:
    """
    适用于带官方 train / test 划分的公开多姿态数据集（如 RAF-DB）：
    - 训练集内部再划分 train_sub (85%) / val (15%) 用于模型验证与选择；
    - 独立官方去重 test 集严格保留至最终测试，并输出按头部偏航角分桶的性能；
    - 部署模型使用完整 train 集（不含 test）重新训练并保存，确保 test 指标无泄漏。
    """
    df = load_feature_table(data_path)
    feature_cols = get_feature_columns(feature_set)
    required = ["split", "label", *feature_cols]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要列: {missing[:5]}")

    df_train_all = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    if len(df_train_all) == 0 or len(df_test) == 0:
        raise ValueError("数据集必须同时包含 train 和 test 划分")

    X_train_all = df_train_all[feature_cols].to_numpy(dtype=np.float32)
    y_train_all = df_train_all["label"].astype(str).to_numpy()
    X_test = df_test[feature_cols].to_numpy(dtype=np.float32)
    y_test = df_test["label"].astype(str).to_numpy()

    # 从 train 中分出验证集
    if "subject_id" in df_train_all.columns and df_train_all["subject_id"].nunique() < len(df_train_all):
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
        tr_idx, val_idx = next(splitter.split(X_train_all, y_train_all, groups=df_train_all["subject_id"]))
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
        tr_idx, val_idx = next(splitter.split(X_train_all, y_train_all))

    X_tr, y_tr = X_train_all[tr_idx], y_train_all[tr_idx]
    X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]

    if mirror_augment:
        X_tr_fit, y_tr_fit = augment_mirror_training_data(X_tr, y_tr, feature_set)
    else:
        X_tr_fit, y_tr_fit = X_tr, y_tr

    val_pipe = build_classifier(model_type, y_train=y_tr_fit, balance_power=balance_power, need_proba=False)
    _fit_pipeline_with_balance(val_pipe, model_type, X_tr_fit, y_tr_fit, balance_power=balance_power)
    val_preds = val_pipe.predict(X_val)

    ordered_labels = [c for c in EXPRESSION_CLASSES if c in set(y_test)]
    val_metrics = compute_metrics_summary(y_val, val_preds, labels=ordered_labels)

    # 在完整 train 上训练最终模型，在严格隔离的官方 test 上评估
    if mirror_augment:
        X_full_fit, y_full_fit = augment_mirror_training_data(X_train_all, y_train_all, feature_set)
    else:
        X_full_fit, y_full_fit = X_train_all, y_train_all

    final_pipe = build_classifier(
        model_type,
        y_train=y_full_fit,
        balance_power=balance_power,
        need_proba=(save_path is not None),
    )
    _fit_pipeline_with_balance(final_pipe, model_type, X_full_fit, y_full_fit, balance_power=balance_power)
    test_preds = final_pipe.predict(X_test)
    test_metrics = compute_metrics_summary(y_test, test_preds, labels=ordered_labels)

    pose_metrics = {}
    if "yaw" in df_test.columns:
        pose_metrics = evaluate_by_pose_buckets(y_test, test_preds, df_test["yaw"].to_numpy(), labels=ordered_labels)

    backend_val = str(df["backend"].iloc[0]) if "backend" in df.columns else "unknown"
    print(
        f"[{backend_val} | {model_type.upper():3s} | {feature_set:17s}] "
        f"Val Acc={val_metrics['accuracy']*100:.2f}% F1={val_metrics['macro_f1']:.4f} | "
        f"Test Acc={test_metrics['accuracy']*100:.2f}% Macro-F1={test_metrics['macro_f1']:.4f}"
    )

    if cm_plot_path:
        title = (
            f"RAF-DB Test ({backend_val.upper()} / {model_type.upper()} / {feature_set})\n"
            f"Acc={test_metrics['accuracy']*100:.2f}%, Macro-F1={test_metrics['macro_f1']:.4f}"
        )
        save_confusion_matrix_plot(
            np.array(test_metrics["confusion_matrix"]), ordered_labels, title=title, save_path=cm_plot_path
        )

    if save_path:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": final_pipe,
                "classes": [str(c) for c in final_pipe.classes_],
                "type": model_type,
                "backend": backend_val,
                "feature_set": feature_set,
                "feature_cols": feature_cols,
                "feature_schema": FEATURE_SCHEMA_VERSION,
                "dataset": Path(data_path).name,
                "training_samples": int(len(df_train_all)),
                "test_samples": int(len(df_test)),
                "mirror_augmented": bool(mirror_augment),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_metrics": test_metrics,
                "pose_breakdown": pose_metrics,
            },
            out_p,
        )

    return {
        "backend": backend_val,
        "model_type": model_type,
        "feature_set": feature_set,
        "feature_dim": int(X_train_all.shape[1]),
        "train_samples": int(len(df_train_all)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(df_test)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "pose_breakdown": pose_metrics,
    }
