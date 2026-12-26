"""Tests use artificial JSONL files only, never the user's annotation folder."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import summarize_marks as marks


def sample(**changes):
    row = dict(backend="hrffa", model_tag="v5", engine="ml", label="neutral",
               raw_label="sad", smooth_label="neutral", frame_id=1,
               raw_probs={"sad": .8}, smoothed_probs={"sad": .51, "neutral": .49},
               geo_metrics={"ear": .210, "mar_inner": .020, "smile_curvature": -.010})
    return {**row, **changes}


class MarkSummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"LOCALAPPDATA": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.folder = Path(tmp.name) / "SSPU-Expression" / "annotations"
        self.folder.mkdir(parents=True)

    def write(self, name, rows):
        path = self.folder / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8-sig")
        return path

    def test_cli_latest_by_modification_time_and_explicit_path(self):
        with self.assertRaises(FileNotFoundError):
            marks.newest_file()
        old = self.write("marks_z.jsonl", [sample()])
        new = self.write("marks_a.jsonl", [sample(label="sad")])
        os.utime(old, (1_600_000_000,) * 2)
        self.write("other.jsonl", [])
        self.assertEqual(marks.newest_file(), new)
        with redirect_stdout(io.StringIO()) as out:
            marks.main([])
        self.assertIn("marks_a.jsonl", out.getvalue())
        with redirect_stdout(io.StringIO()) as out:
            marks.main([str(old)])
        self.assertIn("marks_z.jsonl", out.getvalue())

    def test_group_by_backend_model_and_engine_without_recomputing_stable_label(self):
        path = self.write("marks_groups.jsonl", [
            sample(), sample(frame_id=2, raw_label="neutral", smooth_label="neutral"),
            sample(backend="mediapipe"), sample(model_tag="v4"),
            sample(engine="rules", label="fear", smooth_label="Unknown"),
        ])
        groups, skipped = marks.read_marks(path)
        self.assertEqual((len(groups), skipped), (4, 0))
        result = marks.summarize(path)
        self.assertIn("不能代表模型准确率", result)
        self.assertRegex(result, r"自然\s+2\s+1\s+2\s+原始→难过 1")
        self.assertIn("防抖→不确定 1", result)
        self.assertNotIn("防抖将自然误报", result)

    def test_neutral_to_sad_medians_ignore_missing_and_nonfinite_values(self):
        path = self.write("marks_metrics.jsonl", [
            sample(smooth_label="sad"),
            sample(frame_id=2, smooth_label="sad", geo_metrics={"ear": .170, "mar_inner": None}),
            sample(frame_id=3, smooth_label="sad", geo_metrics={"ear": float("nan")}),
            sample(frame_id=4, raw_label="neutral", geo_metrics={"ear": .260}),
            sample(frame_id=5, label="sad", smooth_label="sad", geo_metrics={"ear": .330}),
        ])
        result = marks.summarize(path)
        self.assertIn("防抖将自然误报为难过 3 条", result)
        self.assertIn("误报组  眼睛开合 EAR 0.190（2 条）", result)
        self.assertIn("内唇开合 0.020（1 条）", result)
        self.assertIn("嘴角曲率 -0.010（1 条）", result)
        self.assertIn("自然命中组  眼睛开合 EAR 0.260（1 条）", result)

    def test_corrupt_partial_and_empty_records(self):
        path = self.write("marks_broken.jsonl", [[], sample(label="other"), sample(raw_label={})])
        with path.open("a", encoding="utf-8") as stream:
            stream.write('\n{"label":')
        result = marks.summarize(path)
        self.assertIn("跳过 4 条", result)
        self.assertIn("没有有效标记", result)


if __name__ == "__main__":
    unittest.main()
