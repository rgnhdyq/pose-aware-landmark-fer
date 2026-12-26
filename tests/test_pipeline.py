"""
test_pipeline.py
端到端自动化回归测试：覆盖双后端提取器、相似变换（平移/缩放/Roll旋转）不变性、
iBUG-68 镜像对称置换、防泄漏跨人训练、模型加载与推理接口。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from core.classifier import (
    EXPRESSION_CLASSES,
    SEVEN_EXPRESSION_CLASSES,
    IBUG68_MIRROR_PERM,
    ExpressionClassifier,
    augment_mirror_training_data,
    train_and_evaluate,
)
from core.feature_extractor import (
    DEFAULT_HRFFA_ALIGNER,
    DEFAULT_HRFFA_DETECTOR,
    MODEL_POINTS_3D,
    PNP_IBUG68_INDICES,
    FaceFeatureExtractor,
    HRFFAFeatureExtractor,
    create_feature_extractor,
    estimate_head_pose_from_68,
    normalize_landmarks_68,
)
from core.temporal_analyzer import TemporalExpressionAnalyzer, calibrate_expression_probs


class PipelineTests(unittest.TestCase):
    def test_rules_keep_neutral(self):
        clf = ExpressionClassifier()
        label, score, probs = clf.predict(np.zeros(136), {}, {}, use_ml_model=False)
        self.assertEqual(label, "neutral")
        self.assertEqual(set(probs), set(EXPRESSION_CLASSES))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
        self.assertTrue(np.isfinite(score))

    def test_smile_actions_rules(self):
        label, _, _ = ExpressionClassifier().predict(
            np.zeros(136),
            {},
            {"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85},
            use_ml_model=False,
        )
        self.assertEqual(label, "smile")

    def test_ml_uses_estimator_class_order(self):
        with tempfile.TemporaryDirectory() as folder:
            model = DummyClassifier(strategy="prior").fit(np.zeros((3, 136)), ["sad", "smile", "smile"])
            path = str(Path(folder) / "model.pkl")
            joblib.dump({"model": model, "classes": ["smile", "sad"], "feature_set": "landmarks"}, path)
            clf = ExpressionClassifier(path)
            label, _, probs = clf.predict(np.zeros(136), use_ml_model=True)
            self.assertEqual(label, "smile")
            self.assertAlmostEqual(probs["smile"], 2 / 3)

    def test_missing_ml_model_is_error(self):
        with self.assertRaises(ValueError):
            ExpressionClassifier().predict(np.zeros(136), use_ml_model=True)

    def test_normalization_translation_scale_and_roll(self):
        pts = np.random.default_rng(42).normal(scale=30.0, size=(68, 2)).astype(np.float32) + 120.0
        v0, _, _, _ = normalize_landmarks_68(pts)

        theta = np.radians(28.0)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
        pts_t = (pts * 2.4) @ rot.T + np.array([31.5, -18.2], dtype=np.float32)
        v1, _, _, _ = normalize_landmarks_68(pts_t)
        np.testing.assert_allclose(v0, v1, atol=1e-4)

    def test_mirror_permutation_is_involution(self):
        np.testing.assert_array_equal(IBUG68_MIRROR_PERM[IBUG68_MIRROR_PERM], np.arange(68))
        X = np.random.default_rng(1).normal(size=(4, 136)).astype(np.float32)
        y = np.array(["neutral", "smile", "sad", "surprise"])
        X_aug, y_aug = augment_mirror_training_data(X, y, "landmarks")
        self.assertEqual(X_aug.shape, (8, 136))
        self.assertEqual(len(y_aug), 8)

    def test_pnp_head_pose_frontal_and_yaw(self):
        w, h = 640, 480
        K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
        for yaw_gt, pitch_gt in [(0.0, 0.0), (25.0, 0.0), (-20.0, 12.0)]:
            ry, rx = np.radians(yaw_gt), np.radians(pitch_gt)
            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            rvec, _ = cv2.Rodrigues(Ry @ Rx)
            tvec = np.array([[0.0], [0.0], [1200.0]])
            proj, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, tvec, K, np.zeros((4, 1)))
            pts68 = np.zeros((68, 2), dtype=np.float32)
            for idx, p in zip(PNP_IBUG68_INDICES, proj.reshape(-1, 2)):
                pts68[idx] = p
            pts68[36:42] = pts68[36]
            pts68[42:48] = pts68[45]
            est = estimate_head_pose_from_68(pts68, w, h)
            self.assertAlmostEqual(est["yaw"], yaw_gt, delta=2.0)
            self.assertAlmostEqual(est["pitch"], pitch_gt, delta=2.0)

    def test_blank_image_has_no_face_both_backends(self):
        blank = np.zeros((240, 320, 3), np.uint8)
        for backend in ("mediapipe", "hrffa"):
            with self.subTest(backend=backend):
                if backend == "hrffa" and not (DEFAULT_HRFFA_ALIGNER.is_file() and DEFAULT_HRFFA_DETECTOR.is_file()):
                    self.skipTest("Optional HRFFA weights: python -m tools.download_model --backend hrffa")
                ext = create_feature_extractor(backend, static_mode=True)
                try:
                    self.assertFalse(ext.process_frame(blank)["detected"])
                finally:
                    ext.close()

    def test_training_refits_and_validates_subjects(self):
        with tempfile.TemporaryDirectory() as folder:
            df = pd.DataFrame(
                np.random.default_rng(4).normal(size=(18, 136)),
                columns=[f"feat_{i}" for i in range(136)],
            )
            df["subject_id"] = np.repeat(["a", "b", "c"], 6)
            df["label"] = ["smile", "sad", "neutral"] * 6
            csv = str(Path(folder) / "data.csv")
            saved = str(Path(folder) / "model.pkl")
            df.to_csv(csv, index=False)
            train_and_evaluate(
                csv,
                model_type="svm",
                n_splits=3,
                save_path=saved,
                feature_set="landmarks",
                mirror_augment=False,
            )
            data = joblib.load(saved)
            self.assertEqual(data["training_samples"], 18)
            self.assertEqual(data["feature_set"], "landmarks")

            df["subject_id"] = "one"
            df.to_csv(csv, index=False)
            with self.assertRaises(ValueError):
                train_and_evaluate(csv, feature_set="landmarks")

    def test_temporal_smoothing_hysteresis_and_trend(self):
        analyzer = TemporalExpressionAnalyzer(
            classes=EXPRESSION_CLASSES,
            window_size=5,
            hysteresis_margin=0.08,
            trend_window_sec=10.0,
            min_trend_sec=1.0,
        )
        # 1. 持续微笑 3 秒应识别为积极微笑趋势
        t = 0.0
        for _ in range(30):
            out = analyzer.update(
                {"neutral": 0.1, "smile": 0.8, "surprise": 0.05, "sad": 0.05},
                detected=True,
                timestamp=t,
            )
            t += 0.1
        self.assertEqual(out["smooth_label"], "smile")
        self.assertGreaterEqual(out["hold_duration_sec"], 2.5)
        self.assertEqual(out["trend"]["trend_code"], "positive_active")
        self.assertGreater(out["trend"]["apparent_valence"], 0.5)

        # 2. 单帧噪声尖峰不应立刻导致标签跳变（平滑 + 滞回防抖）
        spike = analyzer.update(
            {"neutral": 0.1, "smile": 0.2, "surprise": 0.65, "sad": 0.05},
            detected=True,
            timestamp=t,
        )
        self.assertEqual(spike["smooth_label"], "smile")

        # 3. 人脸丢失超过宽限帧数时清空短时状态并返回 No Face
        for k in range(analyzer.missing_grace_frames):
            lost = analyzer.update(None, detected=False, timestamp=t + 0.1 * (k + 1))
        self.assertEqual(lost["smooth_label"], "No Face")
        classes, mat = analyzer.get_timeline_series(max_points=20)
        self.assertEqual(len(classes), 4)
        self.assertEqual(mat.shape[1], 4)
        self.assertGreater(mat.shape[0], 0)

    def test_dropout_grace_period_preserves_state(self):
        analyzer = TemporalExpressionAnalyzer(
            classes=EXPRESSION_CLASSES,
            window_size=9,
            ema_alpha=0.18,
            hysteresis_margin=0.12,
            confirm_frames=3,
            missing_grace_frames=8,
        )
        t = 0.0
        for _ in range(6):
            analyzer.update(
                {"neutral": 0.78, "smile": 0.10, "surprise": 0.06, "sad": 0.06},
                detected=True,
                timestamp=t,
            )
            t += 0.05
        # 短暂 2 帧丢脸不应触发 No Face 或清空 EMA
        for _ in range(2):
            held = analyzer.update(None, detected=False, timestamp=t)
            self.assertEqual(held["smooth_label"], "neutral")
            self.assertIn("grace_hold", held["switch_note"])
            t += 0.05
        # 恢复检测后应平滑保持而不是 init->
        back = analyzer.update(
            {"neutral": 0.75, "smile": 0.12, "surprise": 0.06, "sad": 0.07},
            detected=True,
            timestamp=t,
        )
        self.assertEqual(back["smooth_label"], "neutral")
        self.assertNotIn("init->", back["switch_note"])
        # 连续丢脸达到 missing_grace_frames 后返回 No Face
        for _ in range(8):
            lost = analyzer.update(None, detected=False, timestamp=t)
            t += 0.05
        self.assertEqual(lost["smooth_label"], "No Face")

    def test_blink_damping_and_posed_sad_boost(self):
        raw = {"neutral": 0.45, "smile": 0.05, "surprise": 0.05, "sad": 0.45}
        # 纯眨眼 + 无悲伤嘴眉形态 -> P(sad) 应明显下降
        p_blink, _ = calibrate_expression_probs(
            raw,
            geo_metrics={"ear": 0.09, "mar_inner": 0.02, "smile_curvature": 0.02, "brow_slope_l": 0.05, "brow_slope_r": 0.05},
            head_pose={"pitch": 5.0},
            blendshapes={"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.8},
        )
        self.assertLess(p_blink["sad"], 0.30)

        # 睁眼 + 嘴角下撇 + mouthFrown -> P(sad) 应明显提升
        p_sad, _ = calibrate_expression_probs(
            raw,
            geo_metrics={"ear": 0.25, "mar_inner": 0.02, "smile_curvature": -0.03, "brow_slope_l": 0.13, "brow_slope_r": 0.13},
            head_pose={"pitch": 0.0},
            blendshapes={"mouthFrownLeft": 0.18, "mouthFrownRight": 0.18},
        )
        self.assertGreater(p_sad["sad"], 0.65)

    @unittest.skipUnless(
        DEFAULT_HRFFA_ALIGNER.is_file() and DEFAULT_HRFFA_DETECTOR.is_file()
        and (Path(__file__).resolve().parents[1] / "data/raf_db_test.parquet").is_file(),
        "Requires optional HRFFA weights and local RAF-DB test data",
    )
    def test_hrffa_outer_box_stability_no_sawtooth(self):
        ext = create_feature_extractor("hrffa", static_mode=False, detect_every=3)
        try:
            # 读取真实 RAF-DB 人脸作为裁剪目标，并模拟 DEIMv2 ±2px 高斯微抖
            te = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "raf_db_test.parquet")
            face = cv2.imdecode(np.frombuffer(te[te["label"] == 7].iloc[0]["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            frame = np.full((480, 640, 3), 24, dtype=np.uint8)
            frame[120:360, 200:440] = cv2.resize(face, (240, 240), interpolation=cv2.INTER_CUBIC)

            rng = np.random.default_rng(123)
            ext._detect_head = lambda _img: (
                170.0 + float(rng.normal(0, 2.0)),
                90.0 + float(rng.normal(0, 2.0)),
                470.0 + float(rng.normal(0, 2.0)),
                390.0 + float(rng.normal(0, 2.0)),
                0.95,
            )

            boxes = []
            for _ in range(12):
                res = ext.process_frame(frame)
                self.assertTrue(res["detected"])
                boxes.append(res["head_bbox"])

            arr = np.array(boxes[3:], dtype=np.float64)
            cx = 0.5 * (arr[:, 0] + arr[:, 2])
            cy = 0.5 * (arr[:, 1] + arr[:, 3])
            side = np.maximum(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
            self.assertLess(float(np.max(side) - np.min(side)), 1.5)
            self.assertLess(float(np.max(cx) - np.min(cx)), 1.5)
            self.assertLess(float(np.max(cy) - np.min(cy)), 1.5)
        finally:
            ext.close()

    def test_closed_mouth_prevents_neutral_surprise_oscillation(self):
        analyzer = TemporalExpressionAnalyzer(
            classes=EXPRESSION_CLASSES,
            window_size=9,
            ema_alpha=0.18,
            hysteresis_margin=0.12,
            confirm_frames=3,
            surprise_scale=0.65,
        )
        # 模拟闭口静息人脸在 neutral / surprise 边缘震荡（大眼或仰拍常见情况）
        t = 0.0
        labels = []
        for i in range(30):
            p_surp = 0.54 if i % 2 == 0 else 0.44
            p_neu = 0.92 - p_surp
            out = analyzer.update(
                {"neutral": p_neu, "smile": 0.04, "surprise": p_surp, "sad": 0.04},
                detected=True,
                timestamp=t,
                geo_metrics={"mar_inner": 0.015},
            )
            labels.append(out["smooth_label"])
            t += 0.05
        # 全程应稳定锁定在 neutral，零误跳变
        self.assertTrue(all(l == "neutral" for l in labels), f"Unexpected oscillation: {set(labels)}")

        # 真实张大嘴惊讶（mar_inner=0.22）持续若干帧后应顺利切换到 surprise
        for _ in range(15):
            out = analyzer.update(
                {"neutral": 0.10, "smile": 0.03, "surprise": 0.84, "sad": 0.03},
                detected=True,
                timestamp=t,
                geo_metrics={"mar_inner": 0.22},
            )
            t += 0.05
        self.assertEqual(out["smooth_label"], "surprise")

    def test_suppressed_closed_mouth_surprise_goes_to_neutral_not_sad(self):
        # 复现 HRFFA 闭口重归一化陷阱：原始概率 surprise=0.56, sad=0.35, neutral=0.05
        # 闭口抑制伪惊讶后，被削减的概率应回流至 neutral，绝不能把 sad 意外放大成第一名
        raw = {"neutral": 0.05, "smile": 0.04, "surprise": 0.56, "sad": 0.35}
        cal, _ = calibrate_expression_probs(
            raw,
            geo_metrics={"mar_inner": 0.05, "ear": 0.28, "smile_curvature": 0.01, "brow_slope_l": 0.08, "brow_slope_r": 0.08},
            surprise_scale=0.65,
        )
        top_cls = max(cal.keys(), key=lambda k: cal[k])
        self.assertEqual(top_cls, "neutral")
        self.assertGreater(cal["neutral"], cal["sad"])

    def test_neutral_baseline_calibration_and_reset(self):
        analyzer = TemporalExpressionAnalyzer(
            classes=EXPRESSION_CLASSES,
            window_size=5,
            ema_alpha=0.35,
            hysteresis_margin=0.08,
            confirm_frames=2,
        )
        biased_raw = {"neutral": 0.26, "smile": 0.04, "surprise": 0.05, "sad": 0.65}
        rest_geo = {"mar_inner": 0.02, "ear": 0.29, "smile_curvature": 0.005, "brow_slope_l": 0.09, "brow_slope_r": 0.09}
        analyzer.set_neutral_baseline(biased_raw, rest_geo)

        t = 0.0
        for _ in range(5):
            out = analyzer.update(biased_raw, detected=True, timestamp=t, geo_metrics=rest_geo)
            t += 0.05
        self.assertEqual(out["smooth_label"], "neutral")

        # 真实微笑与真实嘴角下撇难过仍可正常触发
        smile_geo = {"mar_inner": 0.08, "ear": 0.26, "smile_curvature": 0.075, "brow_slope_l": 0.07, "brow_slope_r": 0.07}
        for _ in range(6):
            out_sm = analyzer.update(
                {"neutral": 0.12, "smile": 0.78, "surprise": 0.05, "sad": 0.05},
                detected=True,
                timestamp=t,
                geo_metrics=smile_geo,
            )
            t += 0.05
        self.assertEqual(out_sm["smooth_label"], "smile")

        analyzer.clear_neutral_baseline()
        self.assertIsNone(analyzer.neutral_baseline)

    def test_pout_and_downcast_eyes_triggers_sad_without_blink_false_positive(self):
        # 1. 复现真实委屈撅嘴 + 低头眼下看日志帧 (raw Sa=0.77, ear=0.11, pitch=+15°, pout=0.45)：稳定识别为 sad
        cal_down, note_down = calibrate_expression_probs(
            {"neutral": 0.18, "smile": 0.04, "surprise": 0.01, "sad": 0.77},
            geo_metrics={"ear": 0.11, "mar_inner": 0.02, "smile_curvature": 0.07, "brow_slope_l": 0.08, "brow_slope_r": 0.08},
            head_pose={"pitch": 15.0},
            blendshapes={"mouthPucker": 0.45, "eyeLookDownLeft": 0.50, "eyeLookDownRight": 0.50},
        )
        self.assertEqual(max(cal_down, key=cal_down.get), "sad")
        self.assertGreater(cal_down["sad"], 0.80)
        self.assertNotIn("sad*=0.28", note_down)

        # 2. 复现【光低头无面部表情变化】真实日志帧 (14:48:33: raw Sa=0.89, pitch=+18°, ear=0.12, pout=0.03, fr=0.00, curv=+0.13)：
        # 嘴部未发生任何难过动作，必须压回 neutral，绝不能判成难过
        cal_head_only, note_head = calibrate_expression_probs(
            {"neutral": 0.09, "smile": 0.01, "surprise": 0.00, "sad": 0.89},
            geo_metrics={"ear": 0.12, "mar_inner": 0.01, "smile_curvature": 0.13, "brow_slope_l": 0.06, "brow_slope_r": 0.06},
            head_pose={"pitch": 18.0},
            blendshapes={"mouthFrownLeft": 0.00, "mouthFrownRight": 0.00, "mouthPucker": 0.03, "eyeLookDownLeft": 0.40, "eyeLookDownRight": 0.40},
        )
        self.assertEqual(max(cal_head_only, key=cal_head_only.get), "neutral")
        self.assertGreater(cal_head_only["neutral"], 0.65)
        self.assertIn("sad*=0.28", note_head)

        # 3. 复现普通静息眨眼日志帧 (raw N=0.63, Sa=0.31, ear=0.07)：仍保持 neutral
        cal_blink, note_blink = calibrate_expression_probs(
            {"neutral": 0.63, "smile": 0.05, "surprise": 0.01, "sad": 0.31},
            geo_metrics={"ear": 0.07, "mar_inner": 0.01, "smile_curvature": 0.01, "brow_slope_l": 0.06, "brow_slope_r": 0.06},
            head_pose={"pitch": 2.0},
            blendshapes={"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.85},
        )
        self.assertEqual(max(cal_blink, key=cal_blink.get), "neutral")
        self.assertLess(cal_blink["sad"], 0.15)
        self.assertIn("sad*=0.28", note_blink)


class SevenClassTests(unittest.TestCase):
    pose = {"yaw": 0., "pitch": 3., "roll": 0.}
    neutral = dict(ear=.26, brow_slope_l=.04, brow_slope_r=.04, brow_inner_h_l=.25,
                   brow_inner_h_r=.25, inner_brow_dist=.37, smile_curvature=.04,
                   mar_inner=.02, mouth_width_ratio=.87, upper_lip_nose=.21, mouth_h_outer=.26)
    actions = {
        "sad": dict(brow_slope_l=.13, brow_slope_r=.12, smile_curvature=-.04),
        "anger": dict(brow_slope_l=-.04, brow_slope_r=-.06, inner_brow_dist=.27),
        "disgust": dict(ear=.155, upper_lip_nose=.12, mouth_h_outer=.32),
        "fear": dict(ear=.34, mar_inner=.18, mouth_width_ratio=1.07, mouth_h_outer=.44),
    }

    def scores(self, top="neutral"):
        return {c: (.76 if c == top else .04) for c in SEVEN_EXPRESSION_CLASSES}

    def test_sustained_weak_lead_switches_even_with_ema(self):
        # 16:09:08 调试日志中的舍入分数。旧逻辑即使无限重复也不切换。
        p = dict(neutral=.16, smile=.01, surprise=0., sad=.36, anger=.39, disgust=.06, fear=.02)
        a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
        a.update(dict(p, sad=.55, anger=.20))
        results = [a.update(p) for _ in range(35)]
        self.assertEqual(results[0]["smooth_label"], "sad")
        self.assertEqual(results[-1]["smooth_label"], "anger")
        self.assertEqual(sum(r["switched"] for r in results), 1)

    def test_weak_lead_must_be_continuous(self):
        for label in self.actions:
            a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES, ema_alpha=1.)
            a.update(self.scores())
            p = dict(self.scores(), neutral=.36)
            p[label] = .44
            for _ in range(5):
                self.assertEqual(a.update(p)["smooth_label"], "neutral")
            a.update(None, detected=False)
            for _ in range(5):
                self.assertEqual(a.update(p)["smooth_label"], "neutral")
            self.assertEqual(a.update(p)["smooth_label"], label)
            self.assertEqual(a.update(self.scores("smile"))["smooth_label"], label)
            self.assertEqual(a.update(self.scores("smile"))["smooth_label"], label)
            self.assertEqual(a.update(self.scores("smile"))["smooth_label"], "smile")

    def test_seven_low_eyes_guard_needs_personal_reference(self):
        a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
        p = dict(self.scores(), neutral=.27, sad=.53)
        blink = dict(self.neutral, ear=.105)
        self.assertEqual(a.update(p, geo_metrics=blink)["smooth_label"], "sad")
        a.set_neutral_baseline(self.scores(), self.neutral)
        out = a.update(p, geo_metrics=blink)
        self.assertEqual(out["smooth_label"], "neutral")
        self.assertIn("sad_guard", out["calibration_note"])
        a.reset_short_term()
        posed = dict(blink, **self.actions["sad"])
        self.assertEqual(a.update(p, geo_metrics=posed)["smooth_label"], "sad")

    def test_personal_templates_match_repeated_actions_only(self):
        a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
        a.set_neutral_baseline(self.scores(), self.neutral)
        for j, (label, action) in enumerate(self.actions.items()):
            geo = dict(self.neutral, **action)
            for i in range(15):
                a.update(self.scores(), geo_metrics=geo, head_pose=self.pose, timestamp=j*3+i*.1)
            a.personal.register(label, j*3+1.5)
        for label, action in self.actions.items():
            geo = dict(self.neutral, **action)
            geo["smile_curvature"] += .008
            a.reset_short_term()
            r = a.update(self.scores(), geo_metrics=geo, head_pose=self.pose)
            self.assertEqual(r["raw_label"], "neutral")
            self.assertEqual(r["matched_expression"], label)
            self.assertEqual(r["smooth_label"], label)
            self.assertAlmostEqual(sum(r["calibrated_probs"].values()), 1.)
            tilted = a.update(self.scores(), geo_metrics=geo, head_pose=dict(self.pose, pitch=30))
            self.assertIsNone(tilted["matched_expression"])
        for label, geo in [
            ("neutral", self.neutral),
            ("smile", dict(self.neutral, smile_curvature=.17, mouth_width_ratio=1.12)),
            ("surprise", dict(self.neutral, ear=.38, mar_inner=.51, mouth_h_outer=.60)),
        ]:
            a.reset_short_term()
            r = a.update(self.scores(label), geo_metrics=geo, head_pose=self.pose)
            self.assertIsNone(r["matched_expression"])
            self.assertEqual(r["smooth_label"], label)
        a.set_neutral_baseline(self.scores(), self.neutral)
        self.assertFalse(a.personal.examples)

    def test_personal_rejects_neutral_stale_and_duplicate_samples(self):
        a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
        a.set_neutral_baseline(self.scores(), self.neutral)
        for i in range(15):
            a.update(self.scores(), geo_metrics=self.neutral, head_pose=self.pose, timestamp=i*.1)
        with self.assertRaisesRegex(ValueError, "自然脸过于接近"):
            a.personal.register("fear", 1.5)
        for t in (2, 4):
            for i in range(15):
                a.update(self.scores(), geo_metrics=dict(self.neutral, **self.actions["anger"]),
                         head_pose=self.pose, timestamp=t+i*.1)
            if t == 2:
                with self.assertRaisesRegex(ValueError, "保持目标表情"):
                    a.personal.register("anger", 4.)
                a.personal.register("anger", 3.5)
            else:
                with self.assertRaisesRegex(ValueError, "太相似"):
                    a.personal.register("disgust", 5.5)
        self.assertEqual(list(a.personal.examples), ["anger"])

    def test_stronger_repeat_of_same_pose_and_unrelated_motion(self):
        a = TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
        a.set_neutral_baseline(self.scores(), self.neutral)
        first = dict(self.neutral, ear=.22, mar_inner=.14, upper_lip_nose=.16,
                     brow_inner_h_l=.19, brow_inner_h_r=.19)
        for i in range(15):
            a.update(self.scores(), geo_metrics=first, head_pose=self.pose, timestamp=i*.1)
        a.personal.register("disgust", 1.5)
        a.reset_short_term()
        model = dict(neutral=.04, smile=0., surprise=.56, sad=.01, anger=.23, disgust=.13, fear=.03)
        repeat = dict(first, mar_inner=.25, upper_lip_nose=.15)
        out = a.update(model, geo_metrics=repeat, head_pose=self.pose, timestamp=2.)
        self.assertEqual(out["smooth_label"], "disgust")
        self.assertEqual(out["raw_label"], "surprise")
        other = dict(self.neutral, mar_inner=.25, ear=.32)
        self.assertIsNone(a.update(model, geo_metrics=other, head_pose=self.pose, timestamp=2.1)["matched_expression"])

    def test_personal_service_is_per_track_and_raw_bypasses_calibration(self):
        import time
        from unittest.mock import patch
        import web_app
        with tempfile.TemporaryDirectory() as td, patch.object(web_app, "DEBUG_LOG_PATH", Path(td)/"debug.log"):
            s = web_app.InferenceEngineService()
            s.seven_classes = True
            s._active_classes = list(SEVEN_EXPRESSION_CLASSES)
            def feed(t, geo):
                obs = [({"detected": True, "head_bbox": (x, 5, x+80, 95), "geo_metrics": geo,
                         "head_pose": self.pose, "visible_ratio": .9}, self.scores()) for x in (1,150)]
                s._visible_tracks = s._tracker.update(obs, t)
                s._select_track_locked(1)
            now = time.time()
            feed(now-1.55, self.neutral)
            s.analyzer.set_neutral_baseline(self.scores(), self.neutral)
            geo = dict(self.neutral, **self.actions["fear"])
            for i in range(15):
                feed(now-1.5+i*.1, geo)
            self.assertFalse(s.calibrate_expression(2, "fear")["ok"])
            self.assertFalse(s.calibrate_expression(1, "smile")["ok"])
            self.assertTrue(s.calibrate_expression(1, "fear")["ok"])
            feed(now, geo)
            state = s.get_state()
            self.assertEqual(state["calibrated_expressions"], ["fear"])
            self.assertEqual([f["label"] for f in state["faces"]], ["fear", "neutral"])
            s.update_config({"filter_preset": "raw"})
            feed(now+.1, geo)
            self.assertEqual(s.get_state()["smooth_label"], "neutral")
            self.assertFalse(s.calibrate_expression(1, "fear")["ok"])
            s.update_config({"filter_preset": "ema_hyst"})
            feed(now+.2, geo)
            self.assertEqual(s.get_state()["matched_expression"], "fear")
            s.reset_timeline(1)
            feed(now+.3, geo)
            self.assertEqual(s.get_state()["calibrated_expressions"], [])


class RuntimeRegressionTests(unittest.TestCase):
    def test_rejection_does_not_add_false_trend(self):
        a = TemporalExpressionAnalyzer()
        good = {"neutral": .8, "smile": .1, "surprise": .05, "sad": .05}
        low = {"neutral": .3, "smile": .3, "surprise": .2, "sad": .2}
        a.update(good, timestamp=1, min_confidence=.45)
        out = a.update(low, timestamp=2, min_confidence=.45)
        self.assertEqual(out["smooth_label"], "Unknown")
        self.assertEqual(out["trend"]["samples"], 1)
        out = a.update(good, timestamp=3, visible_ratio=.2, min_visible_ratio=.45)
        self.assertEqual(out["smooth_label"], "Unknown")
        self.assertEqual(out["trend"]["samples"], 1)
        self.assertEqual(a.update(good, timestamp=4, min_confidence=.45)["smooth_label"], "neutral")

    def test_live_demo_accepts_low_scores_and_low_visibility(self):
        from unittest.mock import patch, Mock
        import time
        import web_app
        with tempfile.TemporaryDirectory() as td, patch.object(web_app, "DEBUG_LOG_PATH", Path(td) / "debug.log"):
            for backend in ("hrffa", "mediapipe"):
                with self.subTest(backend=backend):
                    s = web_app.InferenceEngineService(
                        initial_backend=backend, demo_image=np.zeros((40, 40, 3), dtype=np.uint8), four_class=True)
                    s.show_mesh = False
                    ext = Mock()
                    ext.process_faces.return_value = ([{
                        "detected": True, "backend": backend, "visible_ratio": .02, "head_bbox": (2,2,20,25),
                    }], 1.0)
                    clf = Mock(model_path="model.pkl", rejection_threshold=.60, min_visible_ratio=.95)
                    clf.predict_many.side_effect = lambda features, **kw: [("neutral", .40, {
                        "neutral": .40, "smile": .30, "surprise": .15, "sad": .15}) for _ in features]
                    with patch.object(s, "_get_backend_pair", return_value=(ext, clf)):
                        s.start()
                        try:
                            deadline = time.monotonic() + 3
                            while not s.get_state()["detected"] and time.monotonic() < deadline:
                                time.sleep(.02)
                            state = s.get_state()
                            self.assertTrue(state["detected"], state["status"])
                            self.assertEqual(state["smooth_label"], "neutral")
                            self.assertGreater(state["smooth_conf"], 0)
                            ext.process_faces.return_value = ([], 1.0)
                            deadline = time.monotonic() + 3
                            while s.get_state()["smooth_label"] != "No Face" and time.monotonic() < deadline:
                                time.sleep(.02)
                            self.assertFalse(s.get_state()["detected"])
                            self.assertEqual(s.get_state()["smooth_label"], "No Face")
                        finally:
                            s.stop()

    def test_multi_track_independent_history_and_reorder(self):
        from core.multi_face_tracker import MultiFaceTracker
        tracker = MultiFaceTracker(TemporalExpressionAnalyzer)
        a = {"neutral": .9, "smile": .04, "surprise": .03, "sad": .03}
        b = {"neutral": .04, "smile": .9, "surprise": .03, "sad": .03}
        def face(x, p):
            return ({"head_bbox": (x, 20, x+70, 100), "detected": True}, p)
        first = tracker.update([face(10,a),face(130,b)], timestamp=10)
        self.assertEqual([t.temporal["smooth_label"] for t in first], ["neutral","smile"])
        next_frame = tracker.update([face(127,b),face(14,a)], timestamp=10.1)
        self.assertEqual([t.track_id for t in next_frame], [1,2])
        self.assertEqual([t.temporal["smooth_label"] for t in next_frame], ["neutral","smile"])
        self.assertTrue(all(t.temporal["trend"]["samples"]==2 for t in next_frame))
        self.assertEqual(next_frame[0].temporal["trend"]["ratios"]["neutral"], 1)
        self.assertEqual(next_frame[1].temporal["trend"]["ratios"]["smile"], 1)
        tracker.update([face(15,a)], timestamp=10.2)
        reacquired = tracker.update([face(126,b),face(16,a)],timestamp=10.3)
        self.assertEqual([t.track_id for t in reacquired],[1,2])
        after_gap = tracker.update([face(16,a)],timestamp=11.2)
        self.assertEqual(after_gap[0].track_id,3)
        self.assertEqual(after_gap[0].temporal["trend"]["samples"],1)
        tracker.reset()
        self.assertEqual(tracker.update([face(16,a)],timestamp=11.3)[0].track_id,4)

    def test_web_multi_selection_isolation(self):
        from unittest.mock import patch, Mock
        import time
        import web_app
        with tempfile.TemporaryDirectory() as td, patch.object(web_app, "DEBUG_LOG_PATH", Path(td)/"debug.log"):
            s = web_app.InferenceEngineService(initial_backend="mediapipe",demo_image=np.zeros((200,300,3),np.uint8),four_class=True)
            s.show_mesh = False
            a = {"detected":True,"head_bbox":(5,20,75,100),"visible_ratio":.8}
            b = {"detected":True,"head_bbox":(150,20,220,100),"visible_ratio":.8}
            probs_a = {"neutral":.90,"smile":.04,"surprise":.03,"sad":.03}
            probs_b = {"neutral":.04,"smile":.90,"surprise":.03,"sad":.03}
            ext=Mock(); ext.process_faces.return_value=([a,b],1.)
            clf=Mock(model_path="test.pkl")
            clf.predict_many.side_effect=lambda features, **kw: [("",0.,probs_a if f is a else probs_b) for f in features]
            with patch.object(s,"_get_backend_pair",return_value=(ext,clf)):
                s.start()
                try:
                    deadline=time.monotonic()+3
                    while s.get_state()["face_count"]!=2 and time.monotonic()<deadline:
                        time.sleep(.02)
                    state=s.get_state()
                    self.assertEqual(state["face_count"],2,state["status"])
                    self.assertEqual(state["smooth_label"],"neutral")
                    self.assertEqual([f["label"] for f in state["faces"]],["neutral","smile"])
                    second=state["faces"][1]["track_id"]
                    self.assertTrue(s.update_config({"selected_track_id":second})["ok"])
                    self.assertEqual(s.get_state()["smooth_label"],"smile")
                    self.assertFalse(s.calibrate_neutral(track_id=999)["ok"])
                    self.assertFalse(s.reset_timeline(track_id=999)["ok"])
                    self.assertTrue(s.update_config({"trend_sec":30})["ok"])
                    self.assertTrue(all(t.analyzer.trend_window_sec==30 for t in s._tracker.tracks.values()))
                    self.assertTrue(s.update_config({"selected_track_id":state["faces"][0]["track_id"]})["ok"])
                    self.assertEqual(s.get_state()["smooth_label"],"neutral")
                    self.assertTrue(s.set_source(str(Path(td)/"missing.mp4"))["pending"])
                    self.assertEqual(s.get_state()["face_count"],0)
                finally:
                    s.stop()

    def test_seven_class_temporal_new_labels(self):
        from core.classifier import SEVEN_EXPRESSION_CLASSES
        from core.temporal_analyzer import calibrate_expression_probs
        for label in ("anger","disgust","fear"):
            with self.subTest(label=label):
                probs={c:(.82 if c==label else .03) for c in SEVEN_EXPRESSION_CLASSES}
                cal,_=calibrate_expression_probs(probs,geo_metrics={"ear":.05,"mar_inner":.01})
                self.assertAlmostEqual(cal[label],.82)
                analyzer=TemporalExpressionAnalyzer(classes=SEVEN_EXPRESSION_CLASSES)
                for i in range(30):
                    out=analyzer.update(probs,timestamp=10+i*.1)
                self.assertEqual(out["smooth_label"],label)
                self.assertEqual(out["trend"]["dominant_expression"],label)
                self.assertEqual(out["trend"]["ratios"][label],1.)
                self.assertEqual(len(analyzer.get_timeline_series()[0]),7)
                self.assertLess(out["trend"]["apparent_valence"],0)

    def test_source_switch_clears_old_frame_and_baseline(self):
        from unittest.mock import patch
        import web_app
        with tempfile.TemporaryDirectory() as td, patch.object(web_app, "DEBUG_LOG_PATH", Path(td) / "debug.log"):
            s = web_app.InferenceEngineService(demo_image=np.zeros((40, 40, 3), dtype=np.uint8))
            # Populate real service state as if a frame was already published.
            s._latest_feat = {"detected": True}
            s._latest_frame_bgr = np.zeros((40,40,3), dtype=np.uint8)
            s._latest_temporal = s.analyzer.update({"neutral": .8,"smile": .1,"surprise": .05,"sad": .05})
            s.analyzer.set_neutral_baseline({"neutral": .8,"sad": .2})
            self.assertTrue(s.set_source(str(Path(td)/"missing.mp4"))["pending"])
            state = s.get_state()
            self.assertFalse(state["detected"])
            self.assertEqual(state["smooth_label"], "No Face")
            self.assertFalse(state["neutral_calibrated"])
            self.assertFalse(s.save_snapshot()["ok"])

    def test_calibration_needs_recent_multi_frame_samples(self):
        from unittest.mock import patch
        import time
        import web_app
        with tempfile.TemporaryDirectory() as td, patch.object(web_app, "DEBUG_LOG_PATH", Path(td) / "debug.log"):
            s = web_app.InferenceEngineService()
            s._latest_feat = {"detected": True}
            self.assertFalse(s.calibrate_neutral()["ok"])
            now = time.monotonic()
            for i in range(10):
                p = {"neutral": .75 if i != 4 else .1, "sad": .25 if i != 4 else .9}
                g = {"ear": .25 if i != 4 else .1, "mar_inner": .03}
                s._neutral_samples.append((now-2.1+i*.23,p,g))
            self.assertTrue(s.calibrate_neutral()["ok"])
            self.assertAlmostEqual(s.analyzer.neutral_baseline["raw_probs"]["neutral"], .75)
            self.assertAlmostEqual(s.analyzer.neutral_baseline["ear"], .25)



if __name__ == "__main__":
    unittest.main(verbosity=2)
