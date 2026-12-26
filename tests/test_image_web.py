"""Offline checks for still-image transport. Synthetic input only, no network or camera."""
import base64
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import quote

import cv2
import numpy as np

import web_app
from core.action_labels import FIVE_CLASSES
from core.temporal_analyzer import TemporalExpressionAnalyzer


def frame(shade):
    return np.full((120, 160, 3), shade, np.uint8)


def png(shade):
    ok, data = cv2.imencode(".png", frame(shade))
    assert ok
    return data.tobytes()


def detect(image, **kwargs):
    if not image.any():
        return [], 1.
    return [dict(detected=True, head_bbox=(10, 10, 90, 110), visible_ratio=.96,
                 landmarks_68=np.full((68, 2), 45, np.float32),
                 norm_vector=np.zeros(136, np.float32))], 1.


def predict(faces, *, frame_bgr, mode):
    top = {"fusion": FIVE_CLASSES[3 if frame_bgr.mean() < 120 else 4],
           "landmarks": "smile", "cnn": "surprise"}[mode]
    return [(top, 1., {c: float(c == top) for c in FIVE_CLASSES}) for _ in faces]


class FourClassImageTests(unittest.TestCase):
    scores = {"neutral": .25, "smile": .02, "surprise": .70, "sad": .03}
    closed_mouth = {"mar_inner": .01}

    def test_image_constructor_bypasses_closed_mouth_rule_only_for_photos(self):
        # Exercise the service's actual analyzer factory without starting capture.
        with tempfile.TemporaryDirectory() as tmp:
            service = web_app.InferenceEngineService(four_class=True, annotation_dir=tmp)
            self.assertTrue(service.set_image(png(100), "sample.png")["ok"])
            photo = service._new_analyzer().update(self.scores, geo_metrics=self.closed_mouth)
            self.assertEqual(photo["smooth_label"], "surprise")
            self.assertEqual(photo["calibration_note"], "raw")
            self.assertEqual(photo["calibrated_probs"], self.scores)
            self.assertEqual(photo["smoothed_probs"], self.scores)
            self.assertTrue(service.set_source(0)["ok"])
            live = service._new_analyzer().update(self.scores, geo_metrics=self.closed_mouth)
            self.assertEqual(live["smooth_label"], "neutral")
            self.assertIn("surp*=", live["calibration_note"])

    def test_independent_images_ignore_history_and_missing_face_grace(self):
        analyzer = TemporalExpressionAnalyzer(single_frame=True)
        analyzer.update(self.scores, timestamp=0.)
        smile = dict(self.scores, smile=.70, surprise=.02)
        row = analyzer.update(smile, timestamp=.03)
        self.assertEqual(row["smoothed_probs"], smile)
        self.assertEqual(row["smooth_label"], "smile")
        self.assertEqual(row["trend"]["samples"], 1)
        missing = analyzer.update(None, detected=False, timestamp=.05)
        self.assertEqual(missing["smooth_label"], "No Face")
        self.assertEqual(missing["trend"]["samples"], 0)


class ImageWebTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weight = self.root / "mock.pt"
        weight.touch()
        self.enterContext(patch.multiple(web_app, CURRENT_DIR=self.root, V8_MODEL_PATH=weight,
                                         DEBUG_LOG_PATH=self.root / "debug.log"))
        self.extractor = Mock(process_faces=Mock(side_effect=detect))
        self.model = Mock(model_path=weight, predict_many=Mock(side_effect=predict))
        self.enterContext(patch.object(web_app, "create_feature_extractor", return_value=self.extractor))
        self.clip = str(self.root / "synthetic.avi")
        self.camera = Mock()

        def read_camera():
            time.sleep(.02)
            return True, frame(177)

        self.camera.read.side_effect = read_camera
        capture = cv2.VideoCapture

        def only_synthetic(source, *args):
            if source == self.clip:
                return capture(self.clip)
            if source == 0:
                return self.camera
            raise AssertionError("unexpected input source")

        self.capture = self.enterContext(patch.object(cv2, "VideoCapture", side_effect=only_synthetic))
        self.s = web_app.InferenceEngineService(
            use_v8=True, demo_image=frame(51), annotation_dir=self.root / "marks")
        self.enterContext(patch.object(self.s, "_get_backend_pair", return_value=(self.extractor, self.model)))
        self.s.show_bbox = self.s.show_mesh = False
        self.s.toggle_pause()  # Keep the demo fallback idle until the upload.
        self.addCleanup(self.s.stop)
        self.s.start()

    def wait(self, predicate, after=0):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            state = self.s.get_state(include_frame=True)
            if state["frame_id"] > after and predicate(state):
                return state
            if not self.s._thread.is_alive():
                break
            time.sleep(.008)
        self.fail(f"Preview stalled: {state['status']} image={state.get('image')} video={state['video']}")

    def ready(self, after=0):
        state = self.wait(lambda s: s["image"] and s["image"]["ready"], after)
        self.assertTrue(state["paused"])
        self.assertIsNone(state["video"])
        self.assertIs(type(state["image"]["source_id"]), int)
        return state

    def upload(self, shade, name="sample.png"):
        previous = self.s.get_state()["frame_id"]
        result = self.s.set_image(png(shade), name)
        self.assertTrue(result["ok"], result)
        return self.ready(previous)

    def assert_preview(self, state, shade):
        data = np.frombuffer(base64.b64decode(state["frame_jpeg"]), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        self.assertEqual(image.shape, (120, 160))
        self.assertAlmostEqual(float(image.mean()), shade, delta=2.)

    def post(self, data, name, *, declared=None):
        # Exercise the actual request handler without binding a port.
        with patch.object(web_app, "ThreadingHTTPServer") as server:
            web_app.create_server(self.s)
        handler_type = server.call_args.args[1]
        handler = handler_type.__new__(handler_type)
        handler.path = "/api/image"
        length = len(data) if declared is None else declared
        handler.headers = {"X-Image-Name": quote(name, safe=""), "Content-Length": str(length),
                           "Content-Type": "application/octet-stream"}
        handler.rfile = io.BytesIO(data)
        handler._send_json = Mock()
        handler.do_POST()
        handler._send_json.assert_called_once()
        return handler._send_json.call_args.args[0]

    def test_invalid_or_oversized_request_headers_do_not_reach_decoder(self):
        with patch.object(web_app, "decode_image", side_effect=AssertionError("must reject early")):
            for length in ("invalid", -1, 233, web_app.MAX_IMAGE_BYTES + 1):
                self.assertFalse(self.post(b"", "broken.png", declared=length)["ok"])
        self.assertIsNone(self.s.get_state()["image"])

    def test_image_launcher_starts_without_camera(self):
        self.assertIn("--v8-pout --images", Path(web_app.__file__).with_name("启动图片识别.bat").read_text("ascii"))
        idle = web_app.InferenceEngineService(use_v8=True, initial_source=None)
        self.addCleanup(idle.stop)
        self.enterContext(patch.object(idle, "_get_backend_pair", return_value=(self.extractor, self.model)))
        idle.start()
        deadline = time.monotonic() + 3
        while "Ctrl+V" not in idle.get_state()["status"] and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertIn("Ctrl+V", idle.get_state()["status"])
        self.assertTrue(idle.set_image(png(90), "图片.png")["ok"])
        while not idle.get_state()["image"]["ready"] and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(idle.get_state()["detected"])
        self.capture.assert_not_called()

    def test_raw_upload_fixed_frame_bad_image_and_mark(self):
        self.assertIsNone(self.s.get_state()["image"])
        name = "表情 + 01.png"
        self.assertTrue(self.post(png(80), name)["ok"])
        state = self.ready()
        image = state["image"]
        self.assertEqual((image["name"], image["width"], image["height"]), (name, 160, 120))
        self.assert_preview(state, 80)
        self.assertEqual(state["trend"]["samples"], 1)
        self.s.toggle_pause()  # A stale transport click cannot play a static upload.
        for bad in (self.post(b"not an image", "bad.png"), self.s.set_image(b"", "empty.png")):
            self.assertFalse(bad["ok"])
            self.assertTrue(bad["message"])
        time.sleep(.18)
        later = self.s.get_state(include_frame=True)
        for key in ("frame_id", "frame_jpeg", "image", "selected_track_id", "paused", "wave_series"):
            self.assertEqual(later[key], state[key])
        self.extractor.process_faces.assert_called_once()
        self.model.predict_many.assert_called_once()
        self.capture.assert_not_called()
        args = (state["selected_track_id"], FIVE_CLASSES[4], state["frame_id"])
        self.assertTrue(self.s.mark_expression(*args)["ok"])
        self.assertFalse(self.s.mark_expression(*args)["ok"])
        row = json.loads(Path(state["annotation_path"]).read_text(encoding="utf-8"))
        self.assertEqual((row["source"], row["label"], row["raw_label"]), ("image", FIVE_CLASSES[4], FIVE_CLASSES[3]))
        self.assertEqual(row["filter_preset"], "raw")
        self.assertTrue(row["paused"])
        self.assertTrue({"frame_jpeg", "image_bytes", "video_frame_index"}.isdisjoint(row))

    def test_replace_same_filename_and_clear_on_no_face(self):
        first = self.upload(70)
        second = self.upload(200)
        self.assertNotEqual(first["image"]["source_id"], second["image"]["source_id"])
        self.assert_preview(second, 200)
        self.assertEqual(second["smooth_label"], FIVE_CLASSES[4])
        self.assertEqual(second["trend"]["samples"], 1)
        self.assertEqual(second["hold_duration_sec"], 0.)
        self.assertFalse(self.s.mark_expression(first["selected_track_id"], "smile", first["frame_id"])["ok"])
        empty = self.upload(0)
        self.assert_preview(empty, 0)
        self.assertFalse(empty["detected"])
        self.assertEqual(empty["face_count"], 0)
        self.assertFalse(empty["wave_series"])
        self.assertIsNone(empty["selected_track_id"])
        self.assertFalse(self.s.mark_expression(second["selected_track_id"], "smile", empty["frame_id"])["ok"])
        self.assertTrue(self.upload(60)["detected"])

    def test_mode_switch_reclassifies_frozen_image(self):
        state = self.upload(75)
        for mode, expected in (("cnn", "surprise"), ("landmarks", "smile"), ("fusion", FIVE_CLASSES[3])):
            old = state
            self.assertTrue(self.s.update_config({"fusion_mode": mode})["ok"])
            state = self.ready(old["frame_id"])
            self.assertEqual(state["image"], old["image"])
            self.assertEqual(state["frame_jpeg"], old["frame_jpeg"])
            self.assertEqual(state["smooth_label"], expected)
            self.assertEqual(state["trend"]["samples"], 1)
            self.assertFalse(self.s.mark_expression(old["selected_track_id"], expected, old["frame_id"])["ok"])

    def test_overlays_redraw_without_inference_and_mode_retains_selected_face(self):
        faces = [dict(detected=True, head_bbox=(x, 10, x + 65, 110), visible_ratio=.96,
                      norm_vector=np.array([x], np.float32)) for x in (5, 85)]
        self.extractor.process_faces.side_effect = lambda image: (faces, 1.)
        original = self.upload(80)
        second = original["faces"][1]["track_id"]
        self.assertTrue(self.s.update_config({"selected_track_id": second, "show_bbox": True})["ok"])
        boxed = self.s.get_state(include_frame=True)
        self.assertEqual(boxed["frame_id"], original["frame_id"])
        self.assertGreater(boxed["image"]["revision"], original["image"]["revision"])
        self.assertNotEqual(boxed["frame_jpeg"], original["frame_jpeg"])
        self.assertTrue(self.s.update_config({"show_bbox": False})["ok"])
        self.assertEqual(self.s.get_state(include_frame=True)["frame_jpeg"], original["frame_jpeg"])
        self.extractor.process_faces.assert_called_once()
        self.model.predict_many.assert_called_once()
        self.assertTrue(self.s.update_config({"fusion_mode": "landmarks"})["ok"])
        state = self.ready(original["frame_id"])
        self.assertEqual(state["selected_track_id"], state["faces"][1]["track_id"])
        self.assertTrue(self.s.mark_expression(state["selected_track_id"], "smile", state["frame_id"])["ok"])
        row = json.loads(Path(state["annotation_path"]).read_text(encoding="utf-8"))
        self.assertEqual(row["norm_vector"], [85.])
        self.assertEqual(row["fusion_mode"], "landmarks")

    def test_superseded_inflight_image_is_never_published(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def delayed(image, **kwargs):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("inference still blocked")
            return detect(image)

        self.extractor.process_faces.side_effect = delayed
        self.assertTrue(self.s.set_image(png(70), "old.png")["ok"])
        self.assertTrue(entered.wait(2))
        self.assertFalse(self.s.get_state()["image"]["ready"])
        self.assertTrue(self.s.set_image(png(190), "new.png")["ok"])
        release.set()
        state = self.ready()
        self.assertEqual(state["frame_id"], 1)
        self.assertEqual(state["image"]["name"], "new.png")
        self.assert_preview(state, 190)

    def test_switch_to_video_then_image_then_mock_camera(self):
        writer = cv2.VideoWriter(self.clip, cv2.VideoWriter_fourcc(*"MJPG"), 12., (160, 120))
        try:
            self.assertTrue(writer.isOpened())
            for i in range(24):
                writer.write(frame(40 + i))
        finally:
            writer.release()
        first = self.upload(66)
        self.assertTrue(self.s.set_source(self.clip)["ok"])
        playing = self.wait(lambda s: s["video"] and s["video"]["frame_index"] > 0, first["frame_id"])
        self.assertIsNone(playing["image"])
        self.assertFalse(playing["paused"])
        source = playing["video"]["source_id"]
        self.assertTrue(self.s.toggle_pause(source)["ok"])
        second = self.upload(150)
        self.assertFalse(self.s.seek_video(source, 4)["ok"])
        self.assertFalse(self.s.toggle_pause(source)["ok"])
        self.assertTrue(self.s.set_source(0)["ok"])
        live = self.wait(lambda s: s["detected"] and not s["paused"], second["frame_id"])
        self.assertIsNone(live["image"])
        self.assertIsNone(live["video"])
        self.assert_preview(live, 177)
        self.assertFalse(self.s.mark_expression(second["selected_track_id"], "smile", second["frame_id"])["ok"])
        self.assertTrue(self.upload(85)["paused"])
        self.camera.release.assert_called()


if __name__ == "__main__":
    unittest.main()
