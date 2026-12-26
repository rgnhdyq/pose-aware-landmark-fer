"""
train_deploy_models.py
训练实时摄像头部署专用的纵横比不变 & 眨眼解耦模型（保留 models/raf_*.pkl 纯基准评测权重不变）：
1. models/deploy_mp_fused_hgb.pkl  (MediaPipe, fused_blendshapes 224D, HGB)
2. models/deploy_hrffa_svm.pkl     (HRFFA ONNX, landmarks_geo 173D, SVM RBF)

关键设计（根治摄像头静息自然脸全被判为 sad 的跨域污染问题）：
1. 严禁混入无 neutral 类别且纵横比被 4:3->1:1 挤压 (纵向拉伸 ~1.28x) 的 CK+ 数据！
   仅使用 RAF-DB 官方训练集训练，CK+ 仅作为严格零样本 (Zero-Shot) 睁眼难过召回测试集。
2. 四类均衡纵向比例增强 (Balanced 4-Class Vertical Aspect Augmentation, y_scale ~ U[0.92, 1.26])：
   对 4 类按完全一致的原始先验比例抽样缩放 68 点纵向坐标并精确重算 normalize_landmarks_68 与 37 维几何特征，
   消除广角笔记本摄像头焦距/长脸眉眼距差异引发的类别偏置（零类别先验偏移）。
3. 训练集内 18% neutral 眨眼 + 轻微低头负样本增强（精确重算 68 点归一化与几何指标，保持标签为 neutral），
   切断“眨眼 / 轻微低头 -> sad”伪相关。
4. 温和类别均衡指数 balance_power=0.30，兼顾静息自然脸稳定性与真实难过/惊讶召回。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.classifier import (
    _fit_pipeline_with_balance,
    augment_mirror_training_data,
    build_classifier,
    compute_metrics_summary,
    compute_mild_class_weights,
    get_feature_columns,
)
from core.feature_extractor import (
    CURRENT_DIR,
    FEATURE_SCHEMA_VERSION,
    GEO_FEATURE_NAMES,
    calculate_geometric_metrics,
    geo_dict_to_vector,
    normalize_landmarks_68,
)
from core.temporal_analyzer import calibrate_expression_probs

DATA_DIR = CURRENT_DIR / "data"
MODELS_DIR = CURRENT_DIR / "models"
OUTPUTS_DIR = CURRENT_DIR / "outputs"

FEAT_136_COLS = [f"feat_{i}" for i in range(136)]
GEO_37_COLS = [f"geo_{name}" for name in GEO_FEATURE_NAMES]


def _recompute_norm_and_geo_inplace(df: pd.DataFrame, pts_68_batch: np.ndarray) -> None:
    """对修改后的 (N, 68, 2) 关键点批量重算严格一致的 136D 归一化坐标与 37D 几何特征。"""
    n = len(df)
    norm_mat = np.empty((n, 136), dtype=np.float32)
    geo_mat = np.empty((n, len(GEO_37_COLS)), dtype=np.float32)
    for i in range(n):
        norm_vec, aligned, _, _ = normalize_landmarks_68(pts_68_batch[i])
        norm_mat[i] = norm_vec
        geo_mat[i] = geo_dict_to_vector(calculate_geometric_metrics(aligned))
    df[FEAT_136_COLS] = norm_mat
    df[GEO_37_COLS] = geo_mat


def _apply_balanced_aspect_aug(
    df_train: pd.DataFrame,
    frac: float = 0.35,
    y_min: float = 0.92,
    y_max: float = 1.26,
    seed: int = 42,
) -> pd.DataFrame:
    """按 4 类严格分层等比例抽样，施加纵向焦距/脸型比例扰动并精确重算归一化与几何特征（零类别先验偏移）。"""
    rng = np.random.default_rng(seed)
    parts = [
        grp.sample(frac=frac, random_state=seed + idx)
        for idx, (_, grp) in enumerate(df_train.groupby("label", sort=True))
    ]
    aug = pd.concat(parts, ignore_index=True).copy()
    pts = aug[FEAT_136_COLS].to_numpy(dtype=np.float64, copy=True).reshape(-1, 68, 2)
    y_scales = rng.uniform(y_min, y_max, size=(len(aug), 1))
    pts[:, :, 1] *= y_scales
    _recompute_norm_and_geo_inplace(aug, pts)
    return aug


def _make_vertical_stretch_copy(df_sub: pd.DataFrame, y_scale: float = 1.28) -> pd.DataFrame:
    """构造纵向拉伸 (如 4:3->1:1 或广角近距透视) 测试副本，检验自然脸纵向比例鲁棒性。"""
    sim = df_sub.copy()
    pts = sim[FEAT_136_COLS].to_numpy(dtype=np.float64, copy=True).reshape(-1, 68, 2)
    pts[:, :, 1] *= float(y_scale)
    _recompute_norm_and_geo_inplace(sim, pts)
    return sim


def _apply_blink_pitch_neg_aug(
    df_neu: pd.DataFrame,
    backend: str,
    frac: float = 0.18,
    seed: int = 108,
) -> pd.DataFrame:
    """仅对 RAF-DB 训练集内抽样的 neutral 样本构造几何自洽的眨眼/轻微低头负样本（保持标签为 neutral）。"""
    rng = np.random.default_rng(seed)
    aug = df_neu.sample(frac=frac, random_state=seed).copy()
    pts = aug[FEAT_136_COLS].to_numpy(dtype=np.float64, copy=True).reshape(-1, 68, 2)

    # 收缩上下眼睑模拟半闭眼/眨眼，眉毛轻微下移模拟轻微低头
    close_ratio = rng.uniform(0.28, 0.50, size=(len(aug), 1))
    for eye_up, eye_lo in [(37, 41), (38, 40), (43, 47), (44, 46)]:
        cy = 0.5 * (pts[:, eye_up, 1:2] + pts[:, eye_lo, 1:2])
        half_h = 0.5 * np.abs(pts[:, eye_lo, 1:2] - pts[:, eye_up, 1:2]) * close_ratio
        pts[:, eye_up, 1:2] = cy - half_h
        pts[:, eye_lo, 1:2] = cy + half_h
    pts[:, 17:27, 1] += rng.uniform(0.015, 0.035, size=(len(aug), 1))
    _recompute_norm_and_geo_inplace(aug, pts)

    if backend == "mediapipe":
        blink_val = rng.uniform(0.60, 0.86, size=len(aug)).astype(np.float32)
        if "bs_eyeBlinkLeft" in aug.columns:
            aug["bs_eyeBlinkLeft"] = blink_val
        if "bs_eyeBlinkRight" in aug.columns:
            aug["bs_eyeBlinkRight"] = blink_val
        for wide_col in ("bs_eyeWideLeft", "bs_eyeWideRight"):
            if wide_col in aug.columns:
                aug[wide_col] = 0.0
    return aug


def _make_blink_eval_copy(df_neu_te: pd.DataFrame, backend: str) -> pd.DataFrame:
    sim = df_neu_te.copy()
    pts = sim[FEAT_136_COLS].to_numpy(dtype=np.float64, copy=True).reshape(-1, 68, 2)
    for eye_up, eye_lo in [(37, 41), (38, 40), (43, 47), (44, 46)]:
        cy = 0.5 * (pts[:, eye_up, 1] + pts[:, eye_lo, 1])
        half_h = 0.5 * np.abs(pts[:, eye_lo, 1] - pts[:, eye_up, 1]) * 0.38
        pts[:, eye_up, 1] = cy - half_h
        pts[:, eye_lo, 1] = cy + half_h
    pts[:, 17:27, 1] += 0.025
    _recompute_norm_and_geo_inplace(sim, pts)

    if backend == "mediapipe":
        if "bs_eyeBlinkLeft" in sim.columns:
            sim["bs_eyeBlinkLeft"] = 0.75
        if "bs_eyeBlinkRight" in sim.columns:
            sim["bs_eyeBlinkRight"] = 0.75
        for wide_col in ("bs_eyeWideLeft", "bs_eyeWideRight"):
            if wide_col in sim.columns:
                sim[wide_col] = 0.0
    return sim


def _eval_calibrated_rate(pipe, df_eval: pd.DataFrame, cols: list[str], target_label: str) -> float:
    """结合实时推理一致的 calibrate_expression_probs 评估预测为 target_label 的比例。"""
    X = df_eval[cols].to_numpy(dtype=np.float32)
    proba = pipe.predict_proba(X)
    classes = [str(c) for c in pipe.classes_]
    bs_cols = [c for c in df_eval.columns if c.startswith("bs_")]

    hits = 0
    for idx in range(len(df_eval)):
        row = df_eval.iloc[idx]
        raw_p = {cls: float(proba[idx, j]) for j, cls in enumerate(classes)}
        geo = {name: float(row[f"geo_{name}"]) for name in GEO_FEATURE_NAMES if f"geo_{name}" in row}
        bs = {c[3:]: float(row[c]) for c in bs_cols} if bs_cols else None
        cal_p, _ = calibrate_expression_probs(raw_p, geo_metrics=geo, blendshapes=bs)
        pred = max(cal_p.keys(), key=lambda k: cal_p[k])
        if pred == target_label:
            hits += 1
    return float(hits / max(1, len(df_eval)))


def train_one_deploy(
    backend: str,
    feature_set: str,
    model_type: str,
    raf_path: Path,
    ck_path: Path,
    save_path: Path,
    old_baseline_path: Path,
) -> Dict:
    t0 = time.perf_counter()
    cols = get_feature_columns(feature_set)
    raf = pd.read_parquet(raf_path)
    ck = pd.read_parquet(ck_path)  # 仅用作零样本跨库评测，绝不混入训练集！

    tr_raf = raf[raf["split"] == "train"].copy()
    te_raf = raf[raf["split"] == "test"].copy()

    # 在注入 neutral 负样本前基于原始 RAF-DB 先验计算温和类别权重，并适度巩固静息自然类边界
    base_y = tr_raf["label"].astype(str).to_numpy()
    balance_power = 0.25
    cw = compute_mild_class_weights(base_y, power=balance_power)
    cw["neutral"] = float(cw["neutral"] * (1.24 if model_type == "svm" else 1.18))

    aspect_aug = _apply_balanced_aspect_aug(tr_raf, frac=0.45, y_min=0.90, y_max=1.32, seed=42)
    neu_neg_aug = _apply_blink_pitch_neg_aug(tr_raf[tr_raf["label"] == "neutral"], backend=backend, frac=0.20, seed=108)

    tr_pure_raf = pd.concat([tr_raf, aspect_aug, neu_neg_aug], ignore_index=True)
    X_tr_raw = tr_pure_raf[cols].to_numpy(dtype=np.float32)
    y_tr_raw = tr_pure_raf["label"].astype(str).to_numpy()
    X_tr, y_tr = augment_mirror_training_data(X_tr_raw, y_tr_raw, feature_set)

    sw = np.array([cw[str(lbl)] for lbl in y_tr], dtype=np.float64)
    if model_type == "svm":
        base_svc = SVC(
            kernel="rbf",
            C=4.0,
            gamma="scale",
            probability=False,
            cache_size=1024,
            random_state=42,
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(base_svc, cv=3, n_jobs=-1)),
            ]
        )
        pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
    elif model_type == "hgb":
        pipe = build_classifier(model_type, y_train=None, balance_power=0.0, need_proba=True)
        pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
    else:
        pipe = build_classifier(model_type, y_train=y_tr, balance_power=balance_power, need_proba=True)
        _fit_pipeline_with_balance(pipe, model_type, X_tr, y_tr, balance_power=balance_power)

    # 1. Held-out RAF-DB Test 总体评测
    X_te = te_raf[cols].to_numpy(dtype=np.float32)
    y_te = te_raf["label"].astype(str).to_numpy()
    pr_te = pipe.predict(X_te)
    raf_metrics = compute_metrics_summary(y_te, pr_te, labels=["neutral", "smile", "surprise", "sad"])

    # 2. 用户摄像头同分布静息几何子集 (brow_eye_dist>=0.40, ear>=0.27, mar_inner<0.05) 误报率验证
    te_neu = te_raf[te_raf["label"] == "neutral"].copy()
    cam_like_mask = (
        (te_neu["geo_brow_eye_dist"] >= 0.40)
        & (te_neu["geo_ear"] >= 0.27)
        & (te_neu["geo_mar_inner"] < 0.05)
    )
    te_neu_cam = te_neu[cam_like_mask] if int(cam_like_mask.sum()) >= 10 else te_neu
    X_neu_cam = te_neu_cam[cols].to_numpy(dtype=np.float32)
    proba_cam = pipe.predict_proba(X_neu_cam)
    cls_list = [str(c) for c in pipe.classes_]
    idx_neu = cls_list.index("neutral")
    idx_sad = cls_list.index("sad")
    cam_neu_mean_p = float(proba_cam[:, idx_neu].mean())
    cam_sad_mean_p = float(proba_cam[:, idx_sad].mean())
    cam_sad_fp_raw = float((pipe.predict(X_neu_cam) == "sad").mean())
    cam_sad_fp_cal = _eval_calibrated_rate(pipe, te_neu_cam, cols, "sad")

    # 3. 1.28x 纵向拉伸自然脸 -> Sad 误报率验证（专门检验广角/不同焦距纵横比不变性）
    te_neu_stretch = _make_vertical_stretch_copy(te_neu, y_scale=1.28)
    X_stretch = te_neu_stretch[cols].to_numpy(dtype=np.float32)
    stretch_sad_fp_raw = float((pipe.predict(X_stretch) == "sad").mean())
    stretch_sad_fp_cal = _eval_calibrated_rate(pipe, te_neu_stretch, cols, "sad")

    # 4. Neutral + Blink -> Sad 误报率验证
    neu_blink_df = _make_blink_eval_copy(te_neu, backend=backend)
    X_blink = neu_blink_df[cols].to_numpy(dtype=np.float32)
    new_blink_sad_fp_raw = float((pipe.predict(X_blink) == "sad").mean())
    new_blink_sad_fp_cal = _eval_calibrated_rate(pipe, neu_blink_df, cols, "sad")

    # 5. 严格零样本 (Zero-Shot, 0 CK+ 训练样本) CK+ 睁眼难过召回
    ck_sad_df = ck[ck["label"] == "sad"]
    X_ck_sad = ck_sad_df[cols].to_numpy(dtype=np.float32)
    new_ck_sad_rec_raw = float((pipe.predict(X_ck_sad) == "sad").mean())
    new_ck_sad_rec_cal = _eval_calibrated_rate(pipe, ck_sad_df, cols, "sad")

    # 安全性断言：杜绝静息自然脸大规模误判为 sad 的回归
    assert cam_sad_fp_cal < 0.14, f"[{save_path.name}] Webcam-like calibrated neutral->sad FP too high: {cam_sad_fp_cal:.3f}"
    assert stretch_sad_fp_cal < 0.14, f"[{save_path.name}] 1.28x vertical calibrated neutral->sad FP too high: {stretch_sad_fp_cal:.3f}"
    assert new_blink_sad_fp_cal < 0.12, f"[{save_path.name}] Blink calibrated neutral->sad FP too high: {new_blink_sad_fp_cal:.3f}"

    old_blink_sad_fp = None
    old_ck_sad_rec = None
    old_raf_acc = None
    old_raf_f1 = None
    if old_baseline_path.exists():
        old_pipe = joblib.load(old_baseline_path)["model"]
        old_pr = old_pipe.predict(X_te)
        old_raf_acc = float(accuracy_score(y_te, old_pr))
        old_raf_f1 = float(f1_score(y_te, old_pr, average="macro"))
        old_blink_sad_fp = float((old_pipe.predict(X_blink) == "sad").mean())
        old_ck_sad_rec = float((old_pipe.predict(X_ck_sad) == "sad").mean())

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipe,
            "classes": cls_list,
            "type": model_type,
            "backend": backend,
            "feature_set": feature_set,
            "feature_cols": cols,
            "feature_schema": FEATURE_SCHEMA_VERSION,
            "dataset": "Pure_RAF-DB_train + balanced_4class_aspect_aug + neutral_blink_neg_aug (0_CK+)",
            "training_samples": int(len(X_tr)),
            "test_accuracy": raf_metrics["accuracy"],
            "test_macro_f1": raf_metrics["macro_f1"],
            "test_metrics": raf_metrics,
        },
        save_path,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n==== [{save_path.name}] ({elapsed:.1f}s, pure-RAF train_rows={len(X_tr)}) ====")
    print(
        f"  RAF-DB Test                : Acc={raf_metrics['accuracy']*100:.2f}% F1={raf_metrics['macro_f1']:.4f} "
        f"(pure baseline: Acc={old_raf_acc*100:.2f}% F1={old_raf_f1:.4f})"
    )
    print(
        f"  Webcam-like Neutral (n={len(te_neu_cam):3d}) : P(neu)={cam_neu_mean_p:.3f} P(sad)={cam_sad_mean_p:.3f} | "
        f"Sad FP Raw={cam_sad_fp_raw*100:.2f}% / Cal={cam_sad_fp_cal*100:.2f}%"
    )
    print(
        f"  1.28x Vertical Neutral     : Sad FP Raw={stretch_sad_fp_raw*100:.2f}% / Cal={stretch_sad_fp_cal*100:.2f}%"
    )
    print(
        f"  Neutral+Blink -> Sad FP    : Baseline={old_blink_sad_fp*100:.1f}%  ->  NEW Raw={new_blink_sad_fp_raw*100:.2f}% / Cal={new_blink_sad_fp_cal*100:.2f}%"
    )
    print(
        f"  Zero-Shot CK+ Sad Recall   : Baseline={old_ck_sad_rec*100:.1f}%  ->  NEW Raw={new_ck_sad_rec_raw*100:.1f}% / Calibrated={new_ck_sad_rec_cal*100:.1f}%"
    )
    return {
        "model_file": save_path.name,
        "backend": backend,
        "feature_set": feature_set,
        "model_type": model_type,
        "ck_mixed_in_training": False,
        "elapsed_sec": round(elapsed, 2),
        "raf_test_accuracy": round(raf_metrics["accuracy"], 4),
        "raf_test_macro_f1": round(raf_metrics["macro_f1"], 4),
        "raf_neutral_recall": round(float(raf_metrics["per_class_recall"]["neutral"]), 4),
        "raf_sad_recall": round(float(raf_metrics["per_class_recall"]["sad"]), 4),
        "webcam_like_neutral_count": int(len(te_neu_cam)),
        "webcam_like_mean_p_neutral": round(cam_neu_mean_p, 4),
        "webcam_like_mean_p_sad": round(cam_sad_mean_p, 4),
        "webcam_like_sad_fp_raw": round(cam_sad_fp_raw, 4),
        "webcam_like_sad_fp_cal": round(cam_sad_fp_cal, 4),
        "vertical_128x_neutral_sad_fp_raw": round(stretch_sad_fp_raw, 4),
        "vertical_128x_neutral_sad_fp_cal": round(stretch_sad_fp_cal, 4),
        "old_raf_test_accuracy": round(old_raf_acc, 4) if old_raf_acc is not None else None,
        "old_raf_test_macro_f1": round(old_raf_f1, 4) if old_raf_f1 is not None else None,
        "old_blink_sad_fp": round(old_blink_sad_fp, 4) if old_blink_sad_fp is not None else None,
        "new_blink_sad_fp_raw": round(new_blink_sad_fp_raw, 4),
        "new_blink_sad_fp_cal": round(new_blink_sad_fp_cal, 4),
        "old_ck_sad_recall": round(old_ck_sad_rec, 4) if old_ck_sad_rec is not None else None,
        "zero_shot_ck_sad_recall_raw": round(new_ck_sad_rec_raw, 4),
        "zero_shot_ck_sad_recall_calibrated": round(new_ck_sad_rec_cal, 4),
    }


def main() -> None:
    results = [
        train_one_deploy(
            backend="mediapipe",
            feature_set="fused_blendshapes",
            model_type="hgb",
            raf_path=DATA_DIR / "raf_mediapipe_v2.parquet",
            ck_path=DATA_DIR / "ck_mediapipe_v2.parquet",
            save_path=MODELS_DIR / "deploy_mp_fused_hgb.pkl",
            old_baseline_path=MODELS_DIR / "raf_mp_fused_hgb.pkl",
        ),
        train_one_deploy(
            backend="hrffa",
            feature_set="landmarks_geo",
            model_type="svm",
            raf_path=DATA_DIR / "raf_hrffa_v2.parquet",
            ck_path=DATA_DIR / "ck_hrffa_v2.parquet",
            save_path=MODELS_DIR / "deploy_hrffa_svm.pkl",
            old_baseline_path=MODELS_DIR / "raf_hrffa_svm.pkl",
        ),
    ]
    out_json = OUTPUTS_DIR / "deploy_model_summary.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 纯 RAF-DB 纵横比不变部署模型训练汇总已保存至: {out_json}")


if __name__ == "__main__":
    main()
