"""Exercise the real preview and marking path with synthetic frames, no camera or user data."""
import base64
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core import expression_marks
import web_app
from core.classifier import SEVEN_EXPRESSION_CLASSES


class ExpressionMarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.object(web_app, "DEBUG_LOG_PATH", root / "debug.log"))
        self.clock = self.enterContext(patch.object(expression_marks, "time"))
        self.clock.monotonic.return_value = 100.
        # Make frame timing deterministic even on a slow CI host.
        self.wall = self.enterContext(patch.object(web_app, "time", wraps=time))
        self.wall.sleep.return_value = None
        self.wall.time.return_value = 1_700_000_000.
        self.service = web_app.InferenceEngineService(
            initial_backend="mediapipe", demo_image=np.zeros((120, 240, 3), np.uint8),
            annotation_dir=root / "annotations")
        self.service.show_mesh = self.service.show_bbox = False
        self.path = Path(self.service.get_state()["annotation_path"])
        self.assertEqual(self.path.parent, root / "annotations")
        self.enterContext(patch.object(self.service, "_open_capture", side_effect=AssertionError("camera")))
        self.ext = Mock()
        self.clf = Mock(model_path="mock_seven.pkl")
        self.enterContext(patch.object(self.service, "_get_backend_pair", return_value=(self.ext, self.clf)))

    def publish(self, shade, *labels):
        """Run exactly one inference iteration and leave the rendered state available."""
        s = self.service
        self.wall.time.return_value += .04
        self.clock.monotonic.return_value += .04
        s._demo_image.fill(shade)
        features, predictions = [], []
        for i, label in enumerate(labels):
            features.append(dict(
                detected=True, head_bbox=(10 + 110*i, 15, 90 + 110*i, 100),
                visible_ratio=.95, head_score=np.float32(np.nan),
                head_pose={"yaw": 0., "pitch": 0., "roll": 0.},
                norm_vector=np.array([shade, i], dtype=np.float32),
                geo_metrics={"ear": .24, "mar_inner": .01, "smile_curvature": .01*i},
                blendshapes={"mouthFrownLeft": np.float32(.25*i)},
                frame=s._demo_image, face_crop="should-not-be-saved",
            ))
            probs = {c: .82 if c == label else .03 for c in SEVEN_EXPRESSION_CLASSES}
            predictions.append((label, .82, probs))
        self.clf.predict_many.return_value = predictions

        def extract(frame):
            s._stop_event.set()  # Let this frame finish but do not read the next one.
            return features, 1.

        self.ext.process_faces.side_effect = extract
        previous = s.get_state()["frame_id"]
        s._stop_event.clear()
        s._loop()
        state = s.get_state(include_frame=True)
        self.assertEqual(state["frame_id"], previous + 1, state["status"])
        self.assertEqual(state["face_count"], len(labels), state["status"])
        return state

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_blink_flag_matches_calibration_of_saved_track(self):
        self.publish(20, "neutral", "neutral")
        tracks = self.service._visible_tracks
        tracks[0].analyzer.neutral_baseline = {"neutral": .8}
        marks = self.service._marks
        marks.remember(100, tracks, blink_guard=True)
        tracks[0].analyzer.neutral_baseline = None
        for track in tracks:
            self.assertTrue(marks.save(100, track.track_id, "neutral",
                                       selected=track.track_id, paused=True)["ok"])
        self.assertEqual([r["blink_guard"] for r in self.rows()], [False, True])

    def test_preview_and_selected_face_snapshot_outlive_next_frame(self):
        s = self.service
        self.publish(20, "anger", "smile")
        self.assertTrue(s.update_config({"selected_track_id": 2})["ok"])
        shown = self.publish(60, "anger", "sad")
        self.assertNotIn("frame_jpeg", s.get_state())
        jpg = base64.b64decode(shown["frame_jpeg"], validate=True)
        self.assertEqual(jpg, s.get_jpeg())
        preview = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(float(preview.mean()), 60., delta=1.)
        self.assertEqual(shown["smooth_label"], "smile")
        expected_cal = dict(s._latest_temporal["calibrated_probs"])
        # Simulate an extractor reusing the previous frame's buffers.
        s._latest_feat["norm_vector"][:] = -1
        s._latest_feat["geo_metrics"]["ear"] = .1
        current = self.publish(160, "neutral", "fear")
        self.assertNotEqual(shown["frame_jpeg"], current["frame_jpeg"])
        self.assertNotEqual(shown["raw_probs"], current["raw_probs"])
        result = s.mark_expression(2, "disgust", shown["frame_id"])
        self.assertTrue(result["ok"], result)
        row, = self.rows()
        self.assertEqual((row["frame_id"], row["track_id"]), (shown["frame_id"], 2))
        self.assertEqual((row["label"], row["raw_label"], row["smooth_label"]), ("disgust", "sad", "smile"))
        self.assertFalse(row["raw_correct"] or row["smooth_correct"])
        self.assertEqual(row["calibrated_probs"], expected_cal)
        for key in ("raw_probs", "smoothed_probs", "backend", "model_tag", "engine", "stability_bonus"):
            self.assertEqual(row[key], shown[key])
        self.assertEqual(row["norm_vector"], [60., 1.])
        self.assertEqual(row["geo_metrics"]["ear"], .24)
        self.assertEqual(row["blendshapes"], {"mouthFrownLeft": .25})
        self.assertIsNone(row["head_score"])
        self.assertTrue({"faces", "tracks", "frame", "frame_jpeg", "face_crop", "image"}.isdisjoint(row))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        after = s.get_state()
        self.assertEqual(after["annotation_count"], 1)
        self.assertFalse(after["neutral_calibrated"])
        self.assertEqual(after["calibrated_expressions"], [])
        self.assertEqual(after["smoothed_probs"], current["smoothed_probs"])

    def test_pause_only_allows_frozen_frame_once_per_face(self):
        s = self.service
        old = self.publish(10, "sad", "anger")["frame_id"]
        frozen = self.publish(20, "sad", "anger")["frame_id"]
        self.assertTrue(s.toggle_pause()["paused"])
        self.assertFalse(s.mark_expression(1, "sad", old)["ok"])
        self.clock.monotonic.return_value += 30.
        self.assertTrue(s.mark_expression(1, "sad", frozen)["ok"])
        self.assertFalse(s.mark_expression(1, "fear", frozen)["ok"])
        row, = self.rows()
        self.assertTrue(row["paused"] and row["raw_correct"] and row["smooth_correct"])
        self.assertTrue(s.update_config({"selected_track_id": 2})["ok"])
        self.assertTrue(s.mark_expression(2, "anger", frozen)["ok"])
        self.assertEqual([r["track_id"] for r in self.rows()], [1, 2])
        self.assertFalse(s.toggle_pause()["paused"])
        self.assertFalse(s.mark_expression(2, "anger", frozen)["ok"])

    def test_concurrent_submissions_save_exactly_one_row(self):
        frame = self.publish(30, "smile")["frame_id"]
        ready = threading.Barrier(4)

        def submit(label):
            ready.wait(timeout=3)
            return self.service.mark_expression(1, label, frame)["ok"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            accepted = list(pool.map(submit, ("sad", "neutral", "disgust", "fear")))
        self.assertEqual(sum(accepted), 1)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.service.get_state()["annotation_count"], 1)

    def test_invalid_arguments_expiry_disappearance_and_source_change(self):
        s = self.service
        frame = self.publish(20, "smile", "fear")["frame_id"]
        for args in ((2, "sad", frame), (1, "other", frame), (1, None, frame),
                     (True, "sad", frame), (1, "sad", True), (1, "sad", frame + 1)):
            with self.subTest(args=args):
                self.assertFalse(s.mark_expression(*args)["ok"])
        self.clock.monotonic.return_value += 2.1
        self.assertFalse(s.mark_expression(1, "sad", frame)["ok"])
        prior = self.publish(40, "anger")["frame_id"]
        missing = self.publish(50)["frame_id"]
        self.assertFalse(s.mark_expression(1, "anger", missing)["ok"])
        current = self.publish(60, "anger")
        self.assertEqual(current["selected_track_id"], 1)
        self.assertFalse(s.mark_expression(1, "anger", prior)["ok"])
        self.assertTrue(s.set_source("mock-input.mp4")["pending"])
        self.assertFalse(s.mark_expression(1, "anger", current["frame_id"])["ok"])
        self.assertEqual(s.get_state()["annotation_count"], 0)
        self.assertFalse(self.path.exists())

    def test_write_failure_keeps_frame_available_for_retry(self):
        s = self.service
        frame = self.publish(40, "neutral")["frame_id"]
        with patch.object(Path, "open", side_effect=PermissionError("mock write failure")):
            result = s.mark_expression(1, "neutral", frame)
        self.assertFalse(result["ok"])
        self.assertEqual(s.get_state()["annotation_count"], 0)
        self.assertTrue(s.mark_expression(1, "neutral", frame)["ok"])
        self.assertEqual(len(self.rows()), 1)


if __name__ == "__main__":
    unittest.main()
