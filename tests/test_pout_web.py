"""Offline trial entry and same-frame tests with a temporary mock checkpoint."""
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import web_app
from core.action_labels import FIVE_CLASSES
from tests.test_v8_ui import MOCK, sample, sync_playwright
from tests.test_v8_web import prediction, synthetic_faces


class PoutTrialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "trial_v8_pout.pt"
        self.enterContext(patch.multiple(
            web_app, CURRENT_DIR=self.root, DEBUG_LOG_PATH=self.root / "debug.log",
            V8_MODEL_PATH=self.root / web_app.V8_MODEL_PATH.name,
            V5_MODEL_PATHS={b: self.root / p.name for b, p in web_app.V5_MODEL_PATHS.items()}))
        self.capture = self.enterContext(patch.object(web_app.cv2, "VideoCapture", side_effect=AssertionError("No camera")))
        self.extractor = Mock(process_faces=Mock(side_effect=synthetic_faces))
        self.enterContext(patch.object(web_app, "create_feature_extractor", return_value=self.extractor))
        self.net = Mock(model_path=self.path, classes=list(FIVE_CLASSES))
        self.factory = Mock(return_value=self.net)
        trial = SimpleNamespace(TRIAL_PATH=self.path, PoutClassifier=self.factory)
        self.enterContext(patch.dict(sys.modules, {"core.pout_trial": trial, "core.fusion_v8": None, "torch": None}))

    def service(self, **options):
        self.path.touch()
        s = web_app.InferenceEngineService(use_v8_pout=True, annotation_dir=self.root, **options)
        s.show_bbox = s.show_mesh = False
        self.addCleanup(s.stop)
        return s

    def wait_for_frame(self, s, previous=0):
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline:
            state = s.get_state(include_frame=True)
            if state["frame_id"] > previous and state["detected"]:
                return state
            if not s._thread.is_alive():
                break
            time.sleep(.01)
        self.fail(state["status"])

    def test_cli_uses_explicit_trial_and_optional_no_camera_start(self):
        launcher = Path(web_app.__file__).with_name("启动表情识别系统.bat").read_text(encoding="ascii")
        self.assertIn("python web_app.py --source 0 --backend mediapipe --v8-pout", launcher)
        with (patch.object(web_app, "InferenceEngineService") as service, patch.object(web_app, "_pick_free_port"),
              patch.object(web_app, "create_server"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            for flags in ([], ["--images"], ["--v8"], ["--v8-pout"], ["--v8-pout", "--images"]):
                with patch("sys.argv", ["web_app.py", "--no-browser", *flags]):
                    web_app.main()
                kw = service.call_args.kwargs
                self.assertEqual(kw["use_v8"], "--v8" in flags)
                self.assertEqual(kw["use_v8_pout"], "--v8" not in flags)
                if "--v8" not in flags:
                    self.assertEqual(kw["initial_backend"], "mediapipe")
                    self.assertEqual(kw["initial_source"], None if "--images" in flags else 0)
            for extra in (["--legacy-models"], ["--four-class"], ["--v4"], ["--v6"], ["--v7"],
                          ["--v8"], ["--backend", "hrffa"]):
                with patch("sys.argv", ["web_app.py", "--no-browser", "--v8-pout", *extra]):
                    with self.assertRaises(SystemExit) as err:
                        web_app.main()
                    self.assertEqual(err.exception.code, 2)

    def test_model_path_conflicts_and_legacy_isolation(self):
        with self.assertRaisesRegex(FileNotFoundError, self.path.name):
            web_app.InferenceEngineService(use_v8_pout=True)
        for option in ("legacy_models", "four_class", "use_v4", "use_v6", "use_v7", "use_v8"):
            with self.assertRaises(ValueError):
                web_app.InferenceEngineService(use_v8_pout=True, **{option: True})
        with self.assertRaisesRegex(ValueError, "MediaPipe"):
            web_app.InferenceEngineService(use_v8_pout=True, initial_backend="hrffa")
        web_app.V8_MODEL_PATH.touch()
        with patch.dict(sys.modules, {"core.pout_trial": None}):
            for flags in (dict(use_v8=True), dict(four_class=True)):
                original = web_app.InferenceEngineService(**flags)
                self.assertFalse(original.get_state()["v8_pout_active"])
                self.assertFalse(original.update_config({"fusion_mode": "baseline"})["ok"])
                self.assertFalse(original.update_config({"fusion_mode": "motion"})["ok"])
        s = self.service(initial_source=None)
        self.assertTrue(s.use_v8 and s.use_v8_pout)
        self.assertEqual(s.get_state()["fusion_mode"], "fusion")
        self.assertFalse(s.update_config({"fusion_mode": "bad"})["ok"])
        self.assertFalse(s.update_config({"engine": "rules"})["ok"])
        self.assertFalse(s.update_config({"backend": "hrffa"})["ok"])
        self.factory.assert_not_called()
        self.capture.assert_not_called()

    def test_paused_clean_view_redraws_without_reclassifying_or_overwriting_snapshot(self):
        frame = np.full((120, 240, 3), 83, np.uint8)
        s = self.service(demo_image=frame)
        self.net.predict_many.return_value = [prediction("pout"), prediction("neutral")]
        s.show_bbox = s.show_mesh = True
        s.start()
        self.wait_for_frame(s)
        s.toggle_pause()
        before = s.get_state(include_frame=True)
        self.assertEqual(before["face_count"], 2)
        self.assertFalse(np.array_equal(s._latest_frame_bgr, frame))
        hide = {"show_bbox": False, "show_mesh": False}
        with patch.object(web_app.time, "time", return_value=1700000000.):
            annotated = s.save_snapshot()
            self.assertTrue(s.update_config(hide)["ok"])
            unannotated = s.save_snapshot()
        self.assertTrue(annotated["ok"] and unannotated["ok"])
        self.assertNotEqual(annotated["path"], unannotated["path"])
        np.testing.assert_array_equal(s._latest_frame_bgr, frame)
        pixels = web_app.cv2.imdecode(np.fromfile(unannotated["path"], np.uint8), 1)
        np.testing.assert_array_equal(pixels, frame)
        clean = s.get_state(include_frame=True)
        self.assertNotEqual(before["frame_jpeg"], clean["frame_jpeg"])
        self.assertEqual(clean["overlay_revision"], before["overlay_revision"] + 1)
        for key in ("frame_id", "selected_track_id", "raw_probs", "smoothed_probs", "paused"):
            self.assertEqual(clean[key], before[key])
        with patch.object(s, "_render_locked", return_value=False):
            self.assertFalse(s.update_config({"show_bbox": True})["ok"])
        self.assertFalse(s.show_bbox)
        self.assertEqual(s.get_state()["overlay_revision"], clean["overlay_revision"])
        self.assertTrue(s.update_config({"show_mesh": True, "show_bbox": True})["ok"])
        self.assertEqual(s.get_state(include_frame=True)["frame_jpeg"], before["frame_jpeg"])
        self.assertEqual(s.get_state()["frame_id"], before["frame_id"])
        with s._lock:
            s._clear_frame_locked("reset")
        self.assertTrue(s.update_config(hide)["ok"])
        self.assertFalse(s.save_snapshot()["ok"])

    def test_frozen_frame_routes_all_modes_and_records_model(self):
        frame = np.full((120, 240, 3), 83, np.uint8)
        s = self.service(demo_image=frame)
        outputs = {"fusion": "pout", "baseline": "neutral", "cnn": "frown", "landmarks": "smile", "motion": "surprise"}
        self.net.predict_many.side_effect = lambda faces, *, frame_bgr, mode: [prediction(outputs[mode]) for _ in faces]
        s.toggle_logging()
        s.start()
        self.wait_for_frame(s)
        s.toggle_pause()
        state = s.get_state(include_frame=True)
        original = state["frame_jpeg"]
        frame.fill(219)
        for mode in ("fusion", "baseline", "motion", "cnn", "landmarks", "fusion"):
            if state["fusion_mode"] != mode:
                self.assertTrue(s.update_config({"fusion_mode": mode})["ok"])
                state = self.wait_for_frame(s, state["frame_id"])
            self.assertTrue(state["v8_active"] and state["v8_pout_active"] and state["paused"])
            self.assertEqual(state["smooth_label"], outputs[mode])
            self.assertEqual(state["frame_jpeg"], original)
            self.assertEqual(state["fusion_mode"], mode)
            self.assertIn(self.path.name, state["model_tag"])
            self.assertTrue(s.mark_expression(state["selected_track_id"], "pout", state["frame_id"])["ok"])
            mark = json.loads(Path(state["annotation_path"]).read_text(encoding="utf8").splitlines()[-1])
            self.assertEqual(mark["fusion_mode"], mode)
            self.assertEqual(mark["model_tag"], state["model_tag"])
            self.assertTrue(mark["v8_pout_active"])
        exported = json.loads(Path(s.toggle_logging()["path"]).read_text(encoding="utf8"))
        self.assertEqual({r["fusion_mode"] for r in exported["frames"]}, set(outputs))
        self.assertTrue(all(self.path.name in r["model_tag"] and r["v8_pout_active"] for r in exported["frames"]))
        self.factory.assert_called_once_with(self.path)
        self.capture.assert_not_called()

    def test_image_only_reuses_original_frame_without_opening_device(self):
        s = self.service(initial_source=None)
        self.net.predict_many.return_value = [prediction("pout"), prediction("neutral")]
        s.start()
        _, data = web_app.cv2.imencode(".png", np.full((120, 240, 3), 89, np.uint8))
        self.assertTrue(s.set_image(data.tobytes(), "test.png")["ok"])
        first = self.wait_for_frame(s)
        self.assertTrue(s.update_config({"fusion_mode": "baseline"})["ok"])
        second = self.wait_for_frame(s, first["frame_id"])
        self.assertEqual(second["frame_jpeg"], first["frame_jpeg"])
        self.assertTrue(second["image"]["ready"])
        self.assertEqual(second["fusion_mode"], "baseline")
        self.capture.assert_not_called()

    @unittest.skipIf(sync_playwright is None, "Playwright and Chromium needed for the UI check")
    def test_trial_buttons_and_ordinary_v8_recovery(self):
        runtime = self.enterContext(sync_playwright())
        if not Path(runtime.chromium.executable_path).exists():
            self.skipTest("Playwright Chromium is not installed")
        browser = runtime.chromium.launch(headless=True)
        self.addCleanup(browser.close)
        page = browser.new_page(offline=True, viewport={"width": 1380, "height": 900})
        page.set_default_timeout(3000)
        state = dict(sample(), v8_pout_active=True, model_tag=self.path.name)
        source = (Path(__file__).resolve().parents[1] / "web_ui" / "index.html").read_text(encoding="utf8")
        mock = MOCK.replace("STATE", json.dumps(state))
        page.set_content(source.replace('src="/video_feed"', '').replace("</head>", mock + "</head>"))
        page.evaluate("pollState()")
        buttons = page.locator("#fusionSeg button")
        self.assertEqual(buttons.all_inner_texts(), ["增强融合", "原版融合", "动作＋坐标", "仅图像 CNN"])
        self.assertIn("保留原版融合，使用 68 点坐标和 51 项面部动作系数复核嘟嘴", page.inner_text("#fusionHint"))
        self.assertIn("五类表情 · 分类模式对比", page.inner_text("#fusionLabel"))
        for mode in ("baseline", "cnn", "motion", "fusion"):
            page.click(f"#fusionSeg [data-val='{mode}']")
            page.wait_for_function("!switchingFusion")
            self.assertEqual(page.evaluate("calls.at(-1)"), ["/api/config", {"fusion_mode": mode}])
            self.assertIn(web_app.POUT_MODES[mode], page.inner_text("#overlayBackend"))
            self.assertIn("五类表情 · ", page.inner_text("#weightNote"))
            if mode == "motion":
                self.assertIn("不调用图像 CNN", page.inner_text("#fusionHint"))
        page.set_viewport_size({"width": 360, "height": 800})
        self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"))
        page.evaluate("state.v8_pout_active=false;pollState()")
        self.assertEqual(buttons.all_inner_texts(), ["双路融合", "仅关键点", "仅图像 CNN"])
        page.click("#fusionSeg [data-val='landmarks']")
        page.wait_for_function("!switchingFusion")
        self.assertEqual(page.evaluate("calls.at(-1)"), ["/api/config", {"fusion_mode": "landmarks"}])
        self.assertTrue(page.is_hidden("#poutCompareTip"))
        self.assertNotIn("嘟嘴试验版", page.inner_text("body"))


if __name__ == "__main__":
    unittest.main()
