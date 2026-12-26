"""Exercise video transport, inference and preview together using temporary MJPEG clips."""
import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import web_app


class VideoPlaybackTests(unittest.TestCase):
    FPS = 12.
    COUNT = 32

    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(tmp)
        self.first, self.second = str(root / "first.avi"), str(root / "second.avi")
        # Distinct luminance values let us verify the decoded image, not just the counter.
        for path in (self.first, self.second):
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), self.FPS, (96, 80))
            try:
                self.assertTrue(writer.isOpened(), "OpenCV MJPEG writer unavailable")
                for index in range(self.COUNT):
                    writer.write(np.full((80, 96, 3), self.shade(path, index), np.uint8))
            finally:
                writer.release()
        self.enterContext(patch.object(web_app, "DEBUG_LOG_PATH", root / "debug.log"))
        self.s = web_app.InferenceEngineService(
            initial_source=self.first, initial_backend="mediapipe",
            four_class=True, annotation_dir=root / "marks")
        self.s.show_bbox = self.s.show_mesh = False
        open_file = self.s._open_capture

        def only_test_files(source):
            self.assertIn(source, (self.first, self.second))
            return open_file(source)

        self.enterContext(patch.object(self.s, "_open_capture", side_effect=only_test_files))
        self.ext = Mock()
        self.face = {"detected": True, "head_bbox": (10, 10, 60, 70), "visible_ratio": .95}
        self.ext.process_faces.return_value = ([self.face], 1.)
        clf = Mock(model_path="mock.pkl")
        probs = {"neutral": .9, "smile": .04, "surprise": .03, "sad": .03}
        clf.predict_many.return_value = [("neutral", .9, probs)]
        self.enterContext(patch.object(self.s, "_get_backend_pair", return_value=(self.ext, clf)))
        self.addCleanup(self.s.stop)
        self.s.start()
        self.start_state = self.wait_for(lambda v: v["frame_index"] >= 1)
        self.source = self.start_state["video"]["source_id"]

    def shade(self, path, index):
        return 20 + 6 * index if path == self.first else 236 - 6 * index

    def wait_for(self, predicate, *, newer_than=0):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = self.s.get_state(include_frame=True)
            video = state["video"]
            if (video and not video["seeking"] and state["detected"]
                    and state["frame_id"] > newer_than and predicate(video)):
                return state
            if not self.s._thread.is_alive():
                break
            time.sleep(.008)
        self.fail(f"Playback stalled: {state['status']}, video={video}, paused={state['paused']}")

    def assert_preview(self, state, path):
        index = state["video"]["frame_index"]
        data = np.frombuffer(base64.b64decode(state["frame_jpeg"]), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        self.assertEqual(frame.shape, (80, 96))
        self.assertAlmostEqual(float(frame.mean()), self.shade(path, index), delta=2.)

    def pause(self):
        self.assertTrue(self.s.toggle_pause(self.source)["ok"])
        frozen = self.s.get_state(include_frame=True)
        self.assertTrue(frozen["paused"])
        return frozen

    def test_progress_pause_and_seek_while_paused_or_playing(self):
        v = self.start_state["video"]
        self.assertIs(type(v["source_id"]), int)
        self.assertEqual(v["frame_count"], self.COUNT)
        self.assertAlmostEqual(v["fps"], self.FPS)
        self.assert_preview(self.start_state, self.first)
        frozen = self.pause()
        time.sleep(2.5 / self.FPS)
        later = self.s.get_state(include_frame=True)
        for key in ("frame_id", "frame_jpeg", "video"):
            self.assertEqual(later[key], frozen[key])
        self.assertTrue(self.s.seek_video(self.source, 20)["ok"])
        self.assertFalse(self.s.mark_expression(frozen["selected_track_id"], "sad", frozen["frame_id"])["ok"])
        step = self.wait_for(lambda v: v["frame_index"] == 20, newer_than=frozen["frame_id"])
        self.assertTrue(step["paused"])
        self.assert_preview(step, self.first)
        self.assertTrue(self.s.mark_expression(step["selected_track_id"], "neutral", step["frame_id"])["ok"])
        self.assertEqual(Path(step["annotation_path"]).parent, Path(self.first).parent / "marks")
        record = json.loads(Path(step["annotation_path"]).read_text(encoding="utf-8"))
        self.assertEqual(record["frame_id"], step["frame_id"])
        self.assertEqual(record["video_frame_index"], 20)
        self.assertAlmostEqual(record["video_time_sec"], 20 / self.FPS, places=4)
        self.assertEqual(record["video_fps"], self.FPS)
        self.assertTrue(self.s.toggle_pause(self.source)["ok"])
        resumed = self.wait_for(lambda v: v["frame_index"] > 20)
        self.assertFalse(resumed["paused"])
        self.assertTrue(self.s.seek_video(self.source, 4)["ok"])
        state = self.wait_for(lambda v: 4 <= v["frame_index"] < 10, newer_than=resumed["frame_id"])
        for _ in range(4):
            self.assertFalse(state["paused"])
            self.assert_preview(state, self.first)
            nxt = self.wait_for(lambda v: True, newer_than=state["frame_id"])
            self.assertGreater(nxt["video"]["frame_index"], state["video"]["frame_index"])
            state = nxt

    def test_long_pause_preserves_track_and_excludes_paused_time(self):
        frozen = self.pause()
        time.sleep(self.s._tracker.max_gap_sec + .12)
        self.assertFalse(self.s.toggle_pause(self.source)["paused"])
        resumed = self.wait_for(lambda v: True, newer_than=frozen["frame_id"])
        self.assertEqual(frozen["selected_track_id"], resumed["selected_track_id"])
        elapsed = (resumed["video"]["frame_index"] - frozen["video"]["frame_index"]) / self.FPS
        self.assertAlmostEqual(resumed["hold_duration_sec"] - frozen["hold_duration_sec"], elapsed, delta=.011)

    def test_end_holds_last_frame_and_replay_starts_at_beginning(self):
        self.assertTrue(self.s.seek_video(self.source, self.COUNT - 1)["ok"])
        end = self.wait_for(lambda v: v["ended"])
        self.assertTrue(end["paused"])
        self.assertEqual(end["video"]["frame_index"], self.COUNT - 1)
        self.assert_preview(end, self.first)
        time.sleep(2.5 / self.FPS)
        self.assertEqual(self.s.get_state()["frame_id"], end["frame_id"])
        self.assertTrue(self.s.toggle_pause(self.source)["ok"])
        replay = self.wait_for(lambda v: not v["ended"] and v["frame_index"] < 4,
                               newer_than=end["frame_id"])
        self.assertFalse(replay["paused"])
        self.assert_preview(replay, self.first)
        self.assertFalse(self.s.mark_expression(end["selected_track_id"], "neutral", end["frame_id"])["ok"])

    def test_source_change_invalidates_old_transport_and_marks(self):
        frozen = self.pause()
        self.assertTrue(self.s.set_source(self.second)["ok"])
        self.assertFalse(self.s.seek_video(self.source, 19)["ok"])
        state = self.wait_for(lambda v: v["source_id"] != self.source, newer_than=frozen["frame_id"])
        self.assertFalse(state["paused"])
        self.assert_preview(state, self.second)
        self.assertFalse(self.s.toggle_pause(self.source)["ok"])
        self.assertFalse(self.s.seek_video(self.source, 20)["ok"])
        self.assertFalse(self.s.mark_expression(frozen["selected_track_id"], "neutral", frozen["frame_id"])["ok"])
        self.assertFalse(self.s.get_state()["paused"])

    def test_drag_started_while_playing_can_finish_after_eof(self):
        self.assertTrue(self.s.seek_video(self.source, self.COUNT - 2)["ok"])
        end = self.wait_for(lambda v: v["ended"])
        self.assertTrue(end["paused"])
        self.assertTrue(self.s.seek_video(self.source, 6, resume_if_ended=True)["ok"])
        back = self.wait_for(lambda v: 6 <= v["frame_index"] < 12, newer_than=end["frame_id"])
        self.assertFalse(back["paused"])
        self.assert_preview(back, self.first)

    def test_paused_scrub_to_end_then_back_to_zero(self):
        frozen = self.pause()
        self.assertTrue(self.s.seek_video(self.source, self.COUNT - 1)["ok"])
        end = self.wait_for(lambda v: v["ended"], newer_than=frozen["frame_id"])
        self.assertTrue(end["paused"])
        self.assert_preview(end, self.first)
        self.assertTrue(self.s.seek_video(self.source, 0)["ok"])
        start = self.wait_for(lambda v: v["frame_index"] == 0, newer_than=end["frame_id"])
        self.assertFalse(start["video"]["ended"])
        self.assertTrue(start["paused"])
        self.assert_preview(start, self.first)

    def test_invalid_seek_and_engine_change_leave_paused_position_intact(self):
        frozen = self.pause()
        for bad in (-1, self.COUNT, 1.5, True, None):
            with self.subTest(index=bad):
                self.assertFalse(self.s.seek_video(self.source, bad)["ok"])
        self.assertEqual(self.s.get_state()["video"], frozen["video"])
        self.assertTrue(self.s.update_config({"engine": "rules"})["ok"])
        rerun = self.wait_for(lambda v: True, newer_than=frozen["frame_id"])
        self.assertTrue(rerun["paused"])
        self.assertEqual(rerun["engine"], "rules")
        self.assertEqual(rerun["video"], frozen["video"])
        self.assert_preview(rerun, self.first)

    def test_latest_seek_wins_during_inference(self):
        frozen = self.pause()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_inference(frame):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test did not release inference")
            return [self.face], 1.

        self.ext.process_faces.side_effect = slow_inference
        self.assertTrue(self.s.seek_video(self.source, 16)["ok"])
        self.assertTrue(entered.wait(2))
        self.assertTrue(self.s.get_state()["video"]["seeking"])
        self.assertTrue(self.s.seek_video(self.source, 7)["ok"])
        release.set()
        result = self.wait_for(lambda v: v["frame_index"] == 7, newer_than=frozen["frame_id"])
        self.assertTrue(result["paused"])
        self.assertEqual(result["frame_id"], frozen["frame_id"] + 1)
        self.assert_preview(result, self.first)


if __name__ == "__main__":
    unittest.main()
