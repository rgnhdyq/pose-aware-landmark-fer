"""Synthetic checks for motion-only fitting and same-frame review, no camera or personal data."""
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Requires v8 dependencies")
class MotionTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from core import pout_trial
        from training import train_pout_trial
        cls.trial = pout_trial
        cls.training = train_pout_trial

    def features(self):
        t = self.trial
        return dict(norm_vector=np.zeros(136),
                    blendshapes={k: i/100 for i, k in enumerate(t.BLENDSHAPE_NAMES)})

    def test_motion_does_not_call_image_network_or_read_old_scores(self):
        t = self.trial
        c = t.PoutClassifier.__new__(t.PoutClassifier)
        c.model = Mock(side_effect=AssertionError("CNN must not run"))
        c.params = dict(mean=np.zeros(187), scale=np.ones(187), weights=np.zeros((5,187)),
                        bias=np.eye(5)[t.POUT])
        face = dict(self.features(), raw_probs={"smile":1}, label="smile", branch_probs={"cnn":{}},
                    motion_probs={}, baseline_probs={})
        pred = c.predict_many([face], None, mode="motion")[0]
        self.assertEqual(pred[0],"pout")
        self.assertTrue({"branch_probs","baseline_probs","motion_probs"}.isdisjoint(face))
        self.assertEqual(c.predict_many([], None, mode="motion"), [])
        self.assertFalse(c.model.mock_calls)

    def test_selected_ids_and_feature_schema(self):
        t, tr = self.trial, self.training
        rows = [dict(self.features(), frame_id=i, track_id=1, backend="mediapipe", label="pout",
                     fusion_mode="fusion", feature_schema=t.FEATURE_SCHEMA_VERSION,source="camera")
                for i in tr.FRAME_IDS]
        x = tr.check_marks(rows)
        self.assertEqual(x.shape, (18,187))
        np.testing.assert_allclose(x[0,136:],np.arange(51)/100)
        for key, value in (("frame_id",1),("source","image"),("label","neutral"),("blendshapes",{}),
                           ("norm_vector",[np.nan]*136)):
            with self.assertRaises(ValueError):
                tr.check_marks([dict(rows[0], **{key:value}), *rows[1:]])
        with self.assertRaises(ValueError):
            tr.check_marks(rows + [rows[0]])

    def test_bounded_pout_review_preserves_other_odds(self):
        t = self.trial
        raw = np.array([[.48,.12,.08,.02,.30],[.05,.03,.01,.01,.90]])
        motion = np.array([[0,0,0,0,1],[1,0,0,0,0]],float)
        out = t.combine(raw,motion,.35)
        np.testing.assert_allclose(out.sum(axis=1),1.)
        np.testing.assert_allclose(out[:,:4]/out[:,0:1],raw[:,:4]/raw[:,0:1])
        change = np.log((out[:,4]/out[:,0]) / (raw[:,4]/raw[:,0]))
        np.testing.assert_allclose(change,[t.LIMIT,-t.LIMIT])
        np.testing.assert_allclose(t.combine(raw, motion, 0.), raw)
