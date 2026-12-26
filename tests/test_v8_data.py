"""Offline checks for v8 data, action screening and the live crop path."""
import io
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

from training import train_v5 as v5
from training import prepare_v8 as prep
from training import v8_labels as labels
from core.action_labels import FIVE_CLASSES
from core.feature_extractor import DEFAULT_MEDIAPIPE_MODEL


class SourceSplitTests(unittest.TestCase):
    @unittest.skipUnless((v5.DATA/'vexpr_mediapipe_v5.parquet').is_file(), "local training data required")
    def test_splits_and_detection_denominator(self):
        for backend in v5.V4:
            sets = v5.load_sets(backend)
            for source in ("ck", "vexpr"):
                f = sets[source]
                self.assertTrue(f.groupby("subject_id").split.nunique().eq(1).all())
            ck = sets["ck"]
            self.assertTrue(ck[ck.split.ne("fit")].variant.eq("original").all())
            test = sets["vexpr"].query("split == 'test'")
            self.assertEqual(test.subject_id.nunique(), 32)
            self.assertEqual(len(test), 224)
            miss = v5.report(test, np.zeros((len(test), 7)))
            self.assertEqual(miss["accuracy"], 0)
            self.assertEqual(miss["no_face"], len(test))
            self.assertEqual(sum(row[-1] for row in miss["confusion_matrix"]), len(test))


def row(uid, label="neutral", brow=.02, down=.01):
    return dict(uid=uid, label=label, visible_ratio=1., yaw=0., pitch=0., roll=0.,
                geo_ear=.26, geo_brow_eye_dist=.32, geo_mar_inner=.04,
                geo_lower_lip_thick=.16, geo_upper_lip_thick=.08, geo_mouth_width_ratio=.75, bs_mouthPucker=.02,
                bs_mouthShrugLower=.04, bs_mouthRollUpper=.002,
                geo_smile_curvature=-.02, bs_browDownLeft=brow, bs_browDownRight=brow,
                bs_mouthFrownLeft=down, bs_mouthFrownRight=down,
                bs_mouthSmileLeft=.01, bs_mouthSmileRight=.01)


class Reviews(io.StringIO):
    """Read synthetic decisions without touching the project review CSV."""
    def is_file(self):
        return True


class ScreeningTests(unittest.TestCase):
    def test_neutral_is_protected_even_when_the_same_action_passes_elsewhere(self):
        df = pd.DataFrame([row("a", brow=.43), row("b", down=.18),
                           row("c", "anger", brow=.43), row("d", "sad", down=.18),
                           row("e", brow=.90), row("f", down=.80)])
        result = labels.propose(df)
        self.assertEqual(result.iloc[:4].tolist(), ["neutral", "neutral", "frown", ""])
        self.assertFalse(result[df.label.eq("neutral")].isin(["frown", "pout"]).any())

    def test_no_emotion_shortcut_or_conflicting_action(self):
        conflict = dict(row("c", "sad"), bs_browDownLeft=.24, bs_browDownRight=.50,
                        bs_mouthPucker=.93)
        df = pd.DataFrame([row("a", "anger"), row("b", "sad"), conflict])
        self.assertEqual(labels.propose(df).tolist(), ["", "", ""])

    def test_pucker_and_lower_lip_variants(self):
        df = pd.DataFrame([dict(row("a", "sad"), bs_mouthPucker=.92),
                           dict(row("b", "sad"), bs_mouthShrugLower=.85),
                           dict(row("c", "surprise"), bs_mouthPucker=.97, geo_mar_inner=.45),
                           row("d", "sad", down=.8)])
        self.assertEqual(labels.propose(df).tolist(), ["pout","pout","surprise",""])

    def test_visual_screen_cannot_change_test_or_validation(self):
        uid = pd.read_csv(labels.SCREEN).query("decision == 'lower_candidate'").uid.iloc[0]
        df = pd.DataFrame([dict(row(uid,"sad"),split=s) for s in ("fit","test","validation")])
        self.assertEqual(labels.screened(df).tolist(), ["pout", "", ""])

    def test_narrow_resting_mouth_is_not_automatically_pout(self):
        sample = dict(row("a"), bs_mouthPucker=.84, geo_mouth_width_ratio=.7)
        self.assertEqual(labels.propose(pd.DataFrame([sample])).iloc[0], "neutral")

    def test_last_review_only_changes_matching_uid_and_can_exclude(self):
        df = pd.DataFrame([row("ck_1"), row("ck_10"), row("vexpr_1")], index=[8, 3, 9])
        df["dhash"] = "identical"
        reviews = Reviews("uid,action\nck_1,pout\nvexpr_1,exclude\nck_1,frown\n")
        got = labels.assigned(df, reviews)
        self.assertEqual(got.action.tolist(), ["frown", "neutral", ""])
        self.assertEqual(got.provenance.tolist(), ["reviewed", "screened", "reviewed"])
        self.assertTrue(got[df.columns].equals(df))

    def test_bad_review_is_rejected_even_if_superseded(self):
        df = pd.DataFrame([row("ck_1")])
        for invalid in ("ck_1,sad", "ck_1,", "unknown,neutral", ",exclude"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                labels.assigned(df, Reviews(f"uid,action\n{invalid}\nck_1,smile\n"))


class PreparationTests(unittest.TestCase):
    def test_ids_include_source_and_original_partition_and_reject_duplicates(self):
        base = dict(backend="mediapipe", feature_schema=prep.FEATURE_SCHEMA_VERSION, sample_id=1)
        raf = pd.DataFrame([dict(base, dhash="a"), dict(base, dhash="b")])
        raw = raf.assign(split=["train", "test"])
        ck = pd.DataFrame([dict(base, variant="original"), dict(base, variant="compressed")])
        vex = pd.DataFrame([dict(base, detected=True), dict(base, detected=False)])
        sets = dict(raf=raf, ck=ck, vexpr=vex)
        with (patch.object(prep, "load_sets", return_value=sets),
              patch.object(pd, "read_parquet", return_value=raw)):
            self.assertEqual(prep.source_rows().uid.tolist(),
                             ["raf_train_1", "raf_test_1", "ck_1", "vexpr_1"])
            sets["ck"] = pd.concat([ck, ck], ignore_index=True)
            with self.assertRaises(ValueError):
                prep.source_rows()

    def test_padded_then_direct_returns_the_canvas_used_by_detector(self):
        raw = np.full((48, 48, 3), 150, np.uint8)
        ext = Mock()
        ext.process_frame.side_effect = [{"detected": False}, {"detected": True}]
        canvas, _, direct = prep.detect(ext, raw, full=False)
        padded, fallback = [call.args[0] for call in ext.process_frame.call_args_list]
        self.assertTrue(direct)
        self.assertEqual(padded.shape, (256, 256, 3))
        self.assertTrue((padded[0] == 0).all())
        self.assertIs(canvas, fallback)
        self.assertTrue((canvas == 150).all())


@unittest.skipUnless(labels.CACHE.is_file(), "local v8 cache required")
class CachedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_parquet(labels.CACHE)

    def test_unique_ids_and_no_hash_or_subject_crosses_splits(self):
        d = self.data
        self.assertTrue(d.columns.is_unique and d.uid.notna().all() and d.uid.is_unique)
        self.assertEqual(set(d.source), {"raf", "ck", "vexpr"})
        self.assertEqual(set(d.split), {"fit", "calibration", "validation", "test"})
        self.assertTrue(d.dhash.str.fullmatch("[0-9a-f]{16}", na=False).all())
        self.assertTrue(d.groupby("dhash").split.nunique().eq(1).all())
        posed = d[d.source.isin(["ck", "vexpr"])]
        self.assertTrue(posed.groupby(["source", "subject_id"]).split.nunique().eq(1).all())
        self.assertTrue(d.loc[d.source.eq("ck"), "variant"].eq("original").all())
        self.assertTrue(d.detected.all())
        self.assertTrue(d.aligned.str.len().eq(2304).all())
        self.assertTrue(np.isfinite(d[prep.COLS].to_numpy()).all())

    def test_no_cached_neutral_screened_as_new_action(self):
        neutral = self.data.loc[self.data.label.eq("neutral")]
        self.assertFalse(neutral.empty)
        self.assertFalse(labels.propose(neutral).isin(["frown", "pout"]).any())

    @unittest.skipUnless(find_spec("torch") and find_spec("mediapipe") and
                         DEFAULT_MEDIAPIPE_MODEL.is_file(), "local MediaPipe and PyTorch required")
    def test_live_fusion_receives_exact_cached_pixels_and_points(self):
        import torch
        from core.fusion_v8 import FusionClassifier

        for name in ("raf_db_train", "raf_db_test", "ck_raw"):
            if not (prep.DATA / f"{name}.parquet").is_file():
                self.skipTest("local raw training images required")
        # One of each source and resize path. No network, camera or trained weights.
        sample = self.data.drop_duplicates(["source", "direct_resize"])
        runtime = FusionClassifier.__new__(FusionClassifier)
        runtime.classes = FIVE_CLASSES
        runtime.model = Mock(return_value={m: torch.zeros((1, len(FIVE_CLASSES)))
                                           for m in ("fusion", "cnn", "landmarks")})
        for (_, record), (uid, expected, raw) in zip(sample.iterrows(), prep.image_inputs(sample), strict=True):
            with self.subTest(uid=uid):
                full = record.source == "vexpr"
                if full and not raw.is_file():
                    self.skipTest("local V_Expression images required")
                data = raw.read_bytes() if full else raw
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(f"{prep.compute_dhash64(frame):016x}", expected)
                ext = prep.FaceFeatureExtractor(static_mode=True, max_faces=4 if full else 1)
                try:
                    if full:
                        faces, _ = ext.process_faces(frame)
                        face = max(faces, key=lambda f: np.prod(np.diff(
                            np.asarray(f["head_bbox"]).reshape(2, 2), axis=0)))
                        canvas = frame
                    else:
                        face = ext.process_cropped_face(frame)
                        if not record.direct_resize:
                            pad = round(.20 * max(frame.shape[:2]))
                            frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
                        canvas = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_CUBIC)
                finally:
                    ext.close()
                runtime.predict_many([face], canvas)
                pixels, coords = runtime.model.call_args.args
                self.assertEqual(tuple(pixels.shape), (1, 1, 48, 48))
                self.assertEqual(pixels.numpy().tobytes(), record.aligned)
                np.testing.assert_allclose(coords.numpy()[0], record[prep.COLS[:136]].to_numpy(np.float32),
                                           atol=1e-5)


if __name__ == "__main__":
    unittest.main()
