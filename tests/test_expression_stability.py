"""Synthetic time-series regression tests for the seven-class display filters."""
import unittest

from core.classifier import SEVEN_EXPRESSION_CLASSES as LABELS
from core.temporal_analyzer import TemporalExpressionAnalyzer


def scores(top):
    return {name: .76 if name == top else .04 for name in LABELS}


def sequence(analyzer, top, n=40, start=0., **features):
    return [analyzer.update(scores(top), timestamp=start+i/10., **features) for i in range(n)]


class StabilityTests(unittest.TestCase):
    def test_weight_only_affects_switch_margin_and_resets_on_clear_change(self):
        a = TemporalExpressionAnalyzer(classes=LABELS)
        rows = sequence(a, "smile")
        self.assertEqual(rows[9]["stability_bonus"], 0)
        self.assertTrue(0 < rows[20]["stability_bonus"] < .08)
        self.assertEqual(rows[-1]["stability_bonus"], .08)
        self.assertEqual(rows[-1]["stability_label"], "smile")
        for key in ("raw_probs", "calibrated_probs", "smoothed_probs"):
            self.assertAlmostEqual(rows[-1][key]["smile"], .76)
        changed = sequence(a, "surprise", 12, 4.)
        self.assertEqual(changed[0]["stability_bonus"], 0.)
        self.assertEqual(changed[0]["smooth_label"], "smile")
        self.assertEqual(changed[-1]["smooth_label"], "surprise")

    def test_weak_lead_eventually_wins_and_never_feeds_back(self):
        a = TemporalExpressionAnalyzer(classes=LABELS, ema_alpha=1.)
        sequence(a, "smile")
        weak = dict(scores("smile"), smile=.38, neutral=.42)
        rows = [a.update(weak, timestamp=4+i/30.) for i in range(35)]
        self.assertIn("blocked", rows[0]["switch_note"])
        self.assertEqual(rows[0]["smooth_label"], "smile")
        self.assertEqual(rows[-1]["smooth_label"], "neutral")
        self.assertEqual(rows[-1]["stability_bonus"], 0.)

    def test_loss_time_gap_and_toggle(self):
        a = TemporalExpressionAnalyzer(classes=LABELS)
        sequence(a, "anger")
        a.update(None, detected=False, timestamp=4.)
        self.assertEqual(a.update(scores("anger"), timestamp=4.1)["stability_bonus"], 0.)
        sequence(a, "anger", start=4.2)
        self.assertEqual(a.update(scores("anger"), timestamp=11.)["stability_bonus"], 0.)
        a.set_dynamic_weight(False)
        self.assertEqual(sequence(a, "anger", start=11.1)[-1]["stability_bonus"], 0.)

    def test_no_sad_bonus_without_mouth_evidence(self):
        a = TemporalExpressionAnalyzer(classes=LABELS)
        self.assertEqual(sequence(a, "sad")[-1]["stability_bonus"], 0.)
        frown = dict(mouthFrownLeft=.24, mouthFrownRight=.23)
        self.assertEqual(sequence(a, "sad", start=4., blendshapes=frown)[-1]["stability_bonus"], .08)
        self.assertEqual(a.update(scores("sad"), timestamp=8.)["stability_bonus"], 0.)

    def test_raw_and_four_class_bypass(self):
        a = TemporalExpressionAnalyzer(classes=LABELS, window_size=1, ema_alpha=None,
                                       hysteresis_margin=0., confirm_frames=1, neutral_guard=True)
        self.assertEqual(sequence(a, "smile")[-1]["stability_bonus"], 0.)
        out = self.relaxed(a, start=4.)
        self.assertEqual(out[-1]["smooth_label"], "sad")
        self.assertEqual(out[-1]["calibration_note"], "raw")
        a = TemporalExpressionAnalyzer()
        for i in range(50):
            result = a.update(dict(neutral=.85, smile=.05, surprise=.05, sad=.05), timestamp=i/10.)
        self.assertEqual(result["stability_bonus"], 0.)

    @staticmethod
    def relaxed(a, start=0., **overrides):
        params = dict(geo_metrics=dict(mar_inner=.012, ear=.27, smile_curvature=.08),
                      head_pose=dict(yaw=4., pitch=-1.),
                      blendshapes=dict(mouthFrownLeft=.001, mouthFrownRight=.002, mouthPucker=.1))
        params.update(overrides)
        probs = dict(scores("sad"), sad=.71, neutral=.19, smile=.04, surprise=.03,
                     anger=.01, disgust=.01, fear=.01)
        return [a.update(probs, timestamp=start+i/20., **params) for i in range(50)]

    def test_relaxed_guard_needs_time_and_preserves_raw_scores(self):
        a = TemporalExpressionAnalyzer(classes=LABELS, neutral_guard=True)
        rows = self.relaxed(a)
        self.assertEqual(rows[9]["calibration_note"], "none")
        self.assertEqual(rows[-1]["calibration_note"], "neutral_guard(relaxed)")
        self.assertEqual(rows[-1]["raw_label"], "sad")
        self.assertEqual(rows[-1]["raw_probs"]["sad"], .71)
        self.assertEqual(rows[-1]["smooth_label"], "neutral")
        self.assertAlmostEqual(sum(rows[-1]["calibrated_probs"].values()), 1.)
        self.assertAlmostEqual(rows[-1]["calibrated_probs"]["smile"], .04)
        a.update(None, detected=False, timestamp=2.5)
        self.assertEqual(self.relaxed(a, start=2.6)[0]["calibration_note"], "none")
        frown = dict(mouthFrownLeft=.2, mouthFrownRight=.2, mouthPucker=.1)
        out = self.relaxed(a, start=5.1, blendshapes=frown)
        self.assertEqual(out[0]["calibration_note"], "none")
        self.assertEqual(out[-1]["smooth_label"], "sad")

    def test_pose_and_missing_evidence_do_not_trigger_guard(self):
        for features in [dict(head_pose=dict(yaw=4., pitch=11.)), dict(blendshapes={}),
                         dict(head_pose={}), dict(head_pose=dict(yaw=32., pitch=-1.))]:
            a = TemporalExpressionAnalyzer(classes=LABELS, neutral_guard=True)
            self.assertEqual(self.relaxed(a, **features)[-1]["smooth_label"], "sad")
        a = TemporalExpressionAnalyzer(classes=LABELS, neutral_guard=False)
        self.assertEqual(self.relaxed(a)[-1]["smooth_label"], "sad")


if __name__ == "__main__":
    unittest.main()
