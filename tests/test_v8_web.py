"""v8 service and transport checks using only synthetic landmarks, frames and weights."""
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import web_app
from core.action_labels import FIVE_CLASSES


def synthetic_faces(frame):
    faces = []
    for x in (5, 125):
        pts = np.full((68, 2), 45, np.float32)
        pts[:, 0] += x
        pts[36:42] = (x + 30, 35)
        pts[42:48] = (x + 60, 35)
        faces.append(dict(detected=True, head_bbox=(x, 5, x + 90, 95), visible_ratio=.95,
                          backend="mediapipe", landmarks_68=pts, norm_vector=np.zeros(136, np.float32)))
    return faces, 1.


def prediction(label):
    return label, 1., {c: float(c == label) for c in FIVE_CLASSES}


class V8WebTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weight = self.root / web_app.V8_MODEL_PATH.name
        self.enterContext(patch.multiple(
            web_app, CURRENT_DIR=self.root, V8_MODEL_PATH=self.weight, DEBUG_LOG_PATH=self.root / "debug.log",
            V5_MODEL_PATHS={b: self.root / p.name for b, p in web_app.V5_MODEL_PATHS.items()}))
        self.enterContext(patch.object(web_app.cv2, "VideoCapture", side_effect=AssertionError("No capture")))
        self.extractor = Mock(process_faces=Mock(side_effect=synthetic_faces))
        self.factory = self.enterContext(patch.object(web_app, "create_feature_extractor", return_value=self.extractor))
        self.frame = np.full((120, 240, 3), 77, np.uint8)

    def service(self, **kwargs):
        if not self.weight.exists():
            self.weight.touch()
        s = web_app.InferenceEngineService(use_v8=True, annotation_dir=self.root, **kwargs)
        s.show_mesh = s.show_bbox = False
        self.addCleanup(s.stop)
        return s

    def wait_for_frame(self, service, after=0):
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            state = service.get_state(include_frame=True)
            if state["detected"] and state["frame_id"] > after:
                return state
            if not service._thread.is_alive():
                break
            time.sleep(.01)
        self.fail(f"Expected a new frame after {after}, status={state['status']}")

    def test_missing_weight_and_unsupported_combinations(self):
        with self.assertRaisesRegex(FileNotFoundError, self.weight.name):
            web_app.InferenceEngineService(use_v8=True)
        for flag in ("use_v4", "use_v6", "use_v7", "legacy_models", "four_class"):
            with self.assertRaisesRegex(ValueError, "v8"):
                web_app.InferenceEngineService(use_v8=True, **{flag: True})
        with self.assertRaisesRegex(ValueError, "MediaPipe"):
            web_app.InferenceEngineService(use_v8=True, initial_backend="hrffa")
        self.factory.assert_not_called()
        self.assertFalse(web_app.DEBUG_LOG_PATH.exists())

    def test_cli_uses_original_fusion_only_on_request(self):
        with (patch.object(web_app, "InferenceEngineService") as service, patch.object(web_app, "create_server"),
              patch.object(web_app, "_pick_free_port"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            for flags in ([], ["--v8"], ["--v8", "--backend", "mediapipe"]):
                with patch("sys.argv", ["web_app.py", "--no-browser", *flags]):
                    web_app.main()
                self.assertEqual(service.call_args.kwargs["use_v8"], "--v8" in flags)
                if flags:
                    self.assertEqual(service.call_args.kwargs["initial_backend"], "mediapipe")
            for flags in (["--legacy-models"], ["--four-class"], ["--v4"], ["--v6"], ["--v7"], ["--backend", "hrffa"]):
                with patch("sys.argv", ["web_app.py", "--no-browser", "--v8", *flags]):
                    with self.assertRaises(SystemExit) as err:
                        web_app.main()
                    self.assertEqual(err.exception.code, 2)

    def test_configuration_is_isolated(self):
        s = self.service()
        state = s.get_state()
        self.assertEqual(state["class_names"], FIVE_CLASSES)
        self.assertEqual(state["model_class_count"], 5)
        self.assertTrue(state["v8_active"])
        self.assertEqual((state["backend"], state["engine"], state["fusion_mode"]), ("mediapipe", "ml", "fusion"))
        for key in ("v6_active", "v7_active", "dynamic_weight", "neutral_guard", "guard_available", "blink_guard"):
            self.assertFalse(state[key], key)
        for invalid in (dict(backend="hrffa"), dict(engine="rules"), dict(fusion_mode="invalid"),
                        dict(fusion_mode=[]), dict(fusion_mode="cnn", dynamic_weight=True),
                        dict(neutral_guard=True), dict(surprise_preset="high")):
            self.assertFalse(s.update_config(invalid)["ok"])
        self.assertFalse(s.calibrate_neutral()["ok"])
        self.assertFalse(s.calibrate_expression(1, "frown")["ok"])
        self.assertTrue(s.update_config({"filter_preset": "raw", "fusion_mode": "fusion"})["ok"])
        self.assertEqual(s._generation, 0)
        self.assertFalse(web_app.InferenceEngineService(four_class=True).update_config({"fusion_mode": "cnn"})["ok"])
        self.factory.assert_not_called()

    def test_switch_rejects_inflight_predictions(self):
        s = self.service(demo_image=self.frame)
        s.toggle_logging()
        modes = []

        def predict(faces, *, frame_bgr, mode):
            modes.append(mode)
            if len(modes) == 1:
                s.update_config({"fusion_mode": "cnn"})
                return [prediction("frown") for _ in faces]
            s._stop_event.set()
            return [prediction("pout") for _ in faces]

        model = Mock(model_path=self.weight, predict_many=Mock(side_effect=predict))
        with patch.object(s, "_get_backend_pair", return_value=(self.extractor, model)):
            s._loop()
        state = s.get_state()
        self.assertEqual(modes, ["fusion", "cnn"])
        self.assertEqual(state["frame_id"], 1)
        self.assertEqual(state["smooth_label"], "pout")
        self.assertEqual([r["fusion_mode"] for r in s._log_records], ["cnn", "cnn"])

    @unittest.skipUnless(find_spec("torch"), "PyTorch needed for the v8 network")
    def test_actual_network_switches_on_frozen_input_and_logs_five_classes(self):
        import torch
        from core.fusion_v8 import ActionNet, MODEL_TYPE

        # Unique synthetic head outputs make incorrect routing directly visible.
        network = ActionNet()
        with torch.no_grad():
            for param in network.parameters():
                param.zero_()
            network.fused_head[-1].bias[FIVE_CLASSES.index("frown")] = 8.
            network.image_head.bias[FIVE_CLASSES.index("pout")] = 8.
            network.point_head.bias[FIVE_CLASSES.index("smile")] = 8.
        torch.save({"weights": network.state_dict(), "type": MODEL_TYPE, "classes": FIVE_CLASSES}, self.weight)
        s = self.service(demo_image=self.frame)
        s.toggle_logging()
        s.start()
        self.wait_for_frame(s)
        s.toggle_pause()
        state = s.get_state(include_frame=True)
        first_jpeg = state["frame_jpeg"]
        self.frame.fill(121)
        previous_id = None
        for mode, expected in (("fusion", "frown"), ("cnn", "pout"), ("landmarks", "smile")):
            if previous_id is not None:
                previous_frame = state["frame_id"]
                self.assertTrue(s.update_config({"fusion_mode": mode})["ok"])
                state = self.wait_for_frame(s, previous_frame)
                self.assertFalse(s.mark_expression(previous_id, "neutral", previous_frame)["ok"])
            self.assertEqual(state["frame_jpeg"], first_jpeg)
            self.assertEqual(state["fusion_mode"], mode)
            self.assertEqual(state["class_names"], state["wave_classes"])
            self.assertEqual(state["smooth_label"], expected)
            self.assertEqual(len(state["faces"]), 2)
            self.assertTrue(state["paused"])
            self.assertIsNone(state["trend"]["apparent_valence"])
            self.assertNotEqual(state["selected_track_id"], previous_id)
            previous_id = state["selected_track_id"]
            self.assertFalse(s.mark_expression(previous_id, "sad", state["frame_id"])["ok"])
            self.assertTrue(s.mark_expression(previous_id, expected, state["frame_id"])["ok"])
            mark = json.loads(Path(state["annotation_path"]).read_text(encoding="utf8").splitlines()[-1])
            self.assertEqual(mark["fusion_mode"], mode)
            self.assertEqual(list(mark["raw_probs"]), FIVE_CLASSES)
            self.assertNotIn("frame_jpeg", mark)
            self.assertEqual(mark["raw_label"], expected)
            if mode == "fusion":
                from tools.summarize_marks import summarize
                for name, label in (("cnn", "pout"), ("landmarks", "smile")):
                    scores = mark["branch_probs"][name]
                    self.assertEqual(max(scores, key=scores.get), label)
                self.assertIn("融合 1，CNN 0，关键点 0", summarize(Path(state["annotation_path"])))
            else:
                self.assertNotIn("branch_probs", mark)
            self.assertIn(self.weight.name, mark["model_tag"])
        self.factory.assert_called_once_with("mediapipe", static_mode=False, max_faces=4)
        records = json.loads(Path(s.toggle_logging()["path"]).read_text(encoding="utf8"))
        self.assertEqual(records["class_names"], FIVE_CLASSES)
        self.assertEqual({r["fusion_mode"] for r in records["frames"]}, set(web_app.FUSION_MODES))
        for row in records["frames"]:
            self.assertNotIn("valence", row)
            self.assertEqual(list(row["raw_probs"]), FIVE_CLASSES)
        lines = "\n".join(s.get_state()["debug_lines"])
        for label in FIVE_CLASSES:
            self.assertIn(label + ":", lines)
        self.assertNotIn("Sa:", lines)
        self.assertIn("fusion_mode=cnn", lines)

    def test_paused_video_reprocesses_same_position(self):
        s = self.service(initial_source="mock.avi")
        cap = Mock()
        cap.get.side_effect = lambda key: 70. if key == web_app.cv2.CAP_PROP_FRAME_COUNT else 10.
        cap.read.return_value = (True, self.frame)
        cap.set.return_value = True
        model = Mock(model_path=self.weight, predict_many=Mock(return_value=[prediction("neutral")] * 2))
        self.enterContext(patch.object(s, "_open_capture", return_value=cap))
        self.enterContext(patch.object(s, "_get_backend_pair", return_value=(self.extractor, model)))
        s.start()
        initial = self.wait_for_frame(s)
        source = initial["video"]["source_id"]
        self.assertTrue(s.toggle_pause(source)["ok"])
        self.assertTrue(s.seek_video(source, 17)["ok"])
        frozen = self.wait_for_frame(s, initial["frame_id"])
        self.assertEqual(frozen["video"]["frame_index"], 17)
        self.assertTrue(s.update_config({"fusion_mode": "landmarks"})["ok"])
        refreshed = self.wait_for_frame(s, frozen["frame_id"])
        self.assertTrue(refreshed["paused"])
        self.assertEqual(refreshed["fusion_mode"], "landmarks")
        self.assertEqual(refreshed["video"]["frame_index"], 17)
        self.assertEqual(refreshed["frame_jpeg"], frozen["frame_jpeg"])
        self.assertEqual(model.predict_many.call_args.kwargs["mode"], "landmarks")


if __name__ == "__main__":
    unittest.main()
