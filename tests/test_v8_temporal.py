"""Offline, synthetic five-action sequences and temporary mark files."""
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.action_labels import FIVE_CLASSES, FIVE_NAMES_ZH
from core.expression_marks import ExpressionMarks
from tools import summarize_marks as report
from core.temporal_analyzer import (
    DEFAULT_CLASSES, SEVEN_CLASSES, TemporalExpressionAnalyzer, calibrate_expression_probs,
)


def scores(top, classes=FIVE_CLASSES):
    return {c: .8 if c == top else .2 / (len(classes) - 1) for c in classes}


def raw_analyzer(classes=FIVE_CLASSES):
    return TemporalExpressionAnalyzer(classes=classes, window_size=1, ema_alpha=None,
                                      hysteresis_margin=0, confirm_frames=1)


class ActionTemporalTests(unittest.TestCase):
    def test_raw_order_and_immediate_switching_without_calibration(self):
        self.assertEqual(FIVE_CLASSES, ["neutral", "smile", "surprise", "frown", "pout"])
        a = raw_analyzer(list(reversed(FIVE_CLASSES)))
        self.assertEqual(list(a.compute_long_term_trend(0)["ratios"]), FIVE_CLASSES)
        for i, top in enumerate(FIVE_CLASSES):
            p = scores(top, list(reversed(FIVE_CLASSES)))
            row = a.update(p, timestamp=i)
            self.assertEqual(row["calibration_note"], "raw")
            self.assertEqual(row["smooth_label"], top)
            for key in ("raw_probs", "calibrated_probs", "smoothed_probs"):
                self.assertEqual(list(row[key]), FIVE_CLASSES)
                self.assertEqual(row[key], p)
        labels, mat = a.get_timeline_series()
        self.assertEqual(labels, FIVE_CLASSES)
        self.assertEqual(mat.shape, (5, 5))
        self.assertEqual(mat.argmax(axis=1).tolist(), list(range(5)))
        self.assertEqual(row["trend"]["transitions"], 4)
        self.assertEqual(row["trend"]["ratios"], dict.fromkeys(FIVE_CLASSES, .2))

    def test_five_actions_bypass_prior_and_legacy_guards(self):
        a = TemporalExpressionAnalyzer(classes=FIVE_CLASSES, neutral_guard=True, blink_guard=True,
                                       dynamic_weight=True, surprise_scale=.1)
        geo = dict(ear=.05, mar_inner=.004, smile_curvature=-.05)
        bs = dict(eyeBlinkLeft=.95, eyeBlinkRight=.93, mouthPucker=.92)
        pose = dict(pitch=30., yaw=5.)
        p = scores("surprise")
        a.set_neutral_baseline(p, geo)
        self.assertIsNone(a.neutral_baseline)
        calibrated, note = calibrate_expression_probs(
            p, geo, .1, pose, bs, neutral_baseline={"raw_probs": p})
        self.assertEqual((calibrated, note), (p, "none"))
        with (patch.object(a, "_stability_margin", side_effect=AssertionError("dynamic")),
              patch.object(a, "_relaxed_face", side_effect=AssertionError("neutral")),
              patch.object(a, "_hold_blink", side_effect=AssertionError("blink")),
              patch.object(a.personal, "observe", side_effect=AssertionError("personal"))):
            for i in range(20):
                row = a.update(p, timestamp=i/5, geo_metrics=geo, head_pose=pose, blendshapes=bs)
                self.assertEqual(row["calibrated_probs"], p)
                self.assertEqual(row["calibration_note"], "none")
                self.assertEqual(row["stability_bonus"], 0.)
                self.assertIsNone(row["matched_expression"])

    def test_ema_confirmation_and_small_sustained_lead(self):
        a = TemporalExpressionAnalyzer(classes=FIVE_CLASSES, ema_alpha=.5, confirm_frames=2)
        a.update(scores("neutral"), timestamp=0.)
        for i in (1, 2, 3):
            row = a.update(scores("pout"), timestamp=i/10)
            self.assertAlmostEqual(row["smoothed_probs"]["pout"], .8 - .75 * .5**i)
            self.assertEqual(row["smooth_label"], "neutral" if i < 3 else "pout")
        a = TemporalExpressionAnalyzer(classes=FIVE_CLASSES, ema_alpha=1.)
        a.update(scores("neutral"), timestamp=0.)
        for i in range(1, 7):
            p = dict(scores("frown"), neutral=.4, frown=.45)
            row = a.update(p, timestamp=i/10)
            self.assertEqual(row["smooth_label"], "neutral" if i < 6 else "frown")

    def test_trends_use_observed_actions_and_clear_across_versions(self):
        a = raw_analyzer(list(SEVEN_CLASSES))
        a.update(scores("sad", SEVEN_CLASSES), timestamp=0.)
        for i, label in enumerate(FIVE_CLASSES):
            a.reset_all()
            a.update(scores(label), timestamp=1.)
            trend = a.update(scores(label), timestamp=4.)["trend"]
            self.assertEqual(trend["samples"], 2)
            self.assertEqual(trend["dominant_expression"], label)
            self.assertEqual(trend["trend_code"], "action_" + label)
            self.assertEqual(trend["trend_label_zh"], FIVE_NAMES_ZH[label] + "占比 100.0%")
            self.assertIsNone(trend["apparent_valence"])
            self.assertIsNone(trend["apparent_arousal"])
        empty = a.update(None, detected=False, timestamp=21.)["trend"]
        self.assertEqual(empty["samples"], 0)
        self.assertIsNone(empty["apparent_valence"])
        old = a.update(scores("sad", SEVEN_CLASSES), timestamp=22.)["trend"]
        self.assertLess(old["apparent_valence"], 0)
        self.assertEqual(set(old["ratios"]), SEVEN_CLASSES)


class ActionMarkTests(unittest.TestCase):
    def test_four_class_models_still_allow_all_seven_manual_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            marks = ExpressionMarks(tmp)
            a = raw_analyzer(DEFAULT_CLASSES)
            track = SimpleNamespace(track_id=1, feat={}, analyzer=a)
            for i, label in enumerate(report.LABELS):
                track.temporal = a.update(scores("neutral", DEFAULT_CLASSES), timestamp=i)
                marks.remember(i, [track], engine="rules")
                for invalid in ("frown", "pout", "other", []):
                    self.assertFalse(marks.save(i, 1, invalid, selected=1, paused=True)["ok"])
                self.assertTrue(marks.save(i, 1, label, selected=1, paused=True)["ok"], label)
            groups, skipped = report.read_marks(marks.path, split_variants=True)
            self.assertEqual((len(groups), skipped), (1, 0))
            key, rows = next(iter(groups.items()))
            self.assertEqual(key[-2], 4)
            self.assertEqual([r["label"] for r in rows], list(report.LABELS))
            self.assertTrue(all(list(r["raw_probs"]) == list(DEFAULT_CLASSES) for r in rows))
            text = report.summarize(marks.path)
            for name in ("愤怒", "厌恶", "害怕"):
                self.assertRegex(text, name + r"\s+1\s+0\s+0\s+原始→自然 1")
            with marks.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(dict(rows[0], raw_label="anger")) + "\n")
            self.assertEqual(report.read_marks(marks.path)[1], 1)

    def test_snapshot_validates_its_own_classes_and_groups_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            marks = ExpressionMarks(tmp)
            a = raw_analyzer()
            track = SimpleNamespace(track_id=1, feat={}, analyzer=a)
            meta = dict(backend="mediapipe", model_tag="same", engine="ml")
            for i, mode in enumerate(("fusion", "landmarks", "cnn")):
                track.temporal = a.update(scores("frown"), timestamp=i)
                marks.remember(i, [track], fusion_mode=mode, **meta)
            track.temporal = a.update(scores("sad", SEVEN_CLASSES), timestamp=3.)
            marks.remember(3, [track], **meta)
            track.temporal = a.update(scores("smile", DEFAULT_CLASSES), timestamp=4.)
            marks.remember(4, [track], **meta)

            def save(i, label):
                return marks.save(i, 1, label, selected=1, paused=False)["ok"]

            for i, invalid in ((0, "sad"), (1, "anger"), (2, []), (3, "pout"), (4, "frown")):
                self.assertFalse(save(i, invalid))
            for i, label in enumerate(("frown", "pout", "frown", "sad", "smile")):
                self.assertTrue(save(i, label))
            rows = [json.loads(s) for s in marks.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["fusion_mode"] for r in rows[:3]], ["fusion", "landmarks", "cnn"])
            self.assertEqual(rows[1]["raw_probs"], scores("frown"))
            self.assertFalse(rows[1]["smooth_correct"])
            self.assertEqual(len(report.LABELS), 7)
            legacy, skipped = report.read_marks(marks.path)
            self.assertEqual(list(legacy), [("mediapipe", "same", "ml")])
            self.assertEqual(skipped, 0)
            groups, skipped = report.read_marks(marks.path, split_variants=True)
            self.assertEqual((len(groups), skipped), (5, 0))
            text = report.summarize(marks.path)
            self.assertEqual(text.count("共 1 条"), 5)
            self.assertRegex(text, r"嘟嘴\s+1\s+0\s+0\s+原始→皱眉 1，防抖→皱眉 1")
            self.assertIn("关键点 (landmarks)", text)
            with marks.path.open("a", encoding="utf-8") as out:
                for bad in (dict(rows[0], label="sad"), dict(rows[3], raw_label="pout")):
                    out.write(json.dumps(bad) + "\n")
            self.assertIn("跳过 2 条", report.summarize(marks.path))


if __name__ == "__main__":
    unittest.main()
