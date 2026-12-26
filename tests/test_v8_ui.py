"""Browser regressions with an in-memory API. Never launch the app or open a camera."""
import json
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


FIVE = ["neutral", "smile", "surprise", "frown", "pout"]
LEGACY = ["neutral", "smile", "surprise", "sad", "anger", "disgust", "fear"]


def sample():
    return dict(
        v8_active=True, class_names=FIVE, model_class_count=5, model_tag="test-v8",
        backend="mediapipe", engine="ml", status="运行中", filter_preset="ema_hyst",
        detected=True, fps=25, infer_ms=12, visible_ratio=1, pose=dict(yaw=18, pitch=0, roll=0),
        raw_probs=dict(frown=.8, pout=.2), smoothed_probs=dict(pout=.7, frown=.3),
        smooth_label="pout", smooth_conf=.7, hold_duration_sec=.5, switch_note="confirming frown (1/3)",
        frame_id=71, selected_track_id=4, annotation_count=0, paused=True,
        faces=[dict(track_id=4, label="pout", confidence=.7), dict(track_id=6, label="frown", confidence=.8)],
        video=dict(source_id=3, frame_index=39, frame_count=300, fps=25, seeking=False, ended=False),
        wave_classes=FIVE, wave_series=[[1, 0, 0, 0, 0], [0, 0, 0, .3, .7]],
        trend=dict(window_sec=15, observed_sec=9, transitions_per_min=6,
                   ratios=dict(pout=.67, frown=.33), trend_label_zh="旧版趋势", apparent_valence=-.5),
        debug_lines=["v8 test frown=.8 pout=.2"], logging=False, log_frames=0)


MOCK = """
<script>
window.state = STATE;
window.calls = [];
window.setInterval = () => 0;
const image = document.createElement("canvas");
image.width = image.height = 4;
state.frame_jpeg = image.toDataURL("image/jpeg").split(",")[1];
window.fetch = async (url, options) => {
  if (url.startsWith("/api/state")) return {ok:true, json:async () => structuredClone(state)};
  const body = JSON.parse(options.body);
  calls.push([url, body]);
  if (url === "/api/config") {
    if (window.rejectChange) return {ok:true, json:async () => ({ok:false, message:"切换失败"})};
    Object.assign(state, body);
  }
  if (url === "/api/seek") state.video.frame_index = body.frame_index;
  if (url === "/api/toggle_pause") state.paused = !state.paused;
  if (url === "/api/mark_expression") state.annotation_count++;
  if (url === "/api/toggle_logging") state.logging = !state.logging;
  return {ok:true, json:async () => ({ok:true, count:state.annotation_count, logging:state.logging})};
};
</script>
"""


@unittest.skipIf(sync_playwright is None, "Install Playwright and Chromium to run browser tests")
class V8UITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = cls.enterClassContext(sync_playwright())
        if not Path(runtime.chromium.executable_path).exists():
            raise unittest.SkipTest("Playwright Chromium is not installed")
        cls.browser = runtime.chromium.launch(headless=True)
        cls.addClassCleanup(cls.browser.close)
        source = (Path(__file__).resolve().parents[1] / "web_ui" / "index.html").read_text(encoding="utf8")
        mock = MOCK.replace("STATE", json.dumps(sample()))
        cls.html = source.replace('src="/video_feed"', '').replace("</head>", mock + "</head>")

    def setUp(self):
        self.page = self.browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(3000)
        self.errors = []
        self.page.on("pageerror", lambda exc: self.errors.append(str(exc)))
        self.page.on("console", lambda msg: self.errors.append(msg.text) if msg.type in ("error", "warning") else None)
        self.page.set_content(self.html)
        self.refresh()

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def refresh(self, **changes):
        self.page.evaluate("changes => { Object.assign(state, changes); return pollState(); }", changes)

    def test_roster_scores_and_trends(self):
        page = self.page
        labels = ["自然", "微笑", "惊讶", "皱眉", "嘟嘴"]
        self.assertEqual(page.locator(".prob-label").all_inner_texts(), labels)
        self.assertEqual(page.locator(".wave-legend span:not(#obsSpan)").all_inner_texts(), labels)
        self.assertEqual(page.inner_text("#exprZh"), "嘟嘴")
        self.assertEqual(page.inner_text("#pct_pout"), "70%")
        self.assertEqual(page.inner_text("#pct_frown"), "30%")
        self.assertEqual(page.inner_text("#rPout"), "67%")
        self.assertEqual(page.inner_text("#rFrown"), "33%")
        self.assertIn("嘟嘴", page.inner_text("#trendPill"))
        self.assertIn("皱眉", page.inner_text("#rawLeader"))
        self.assertIn("皱眉", page.inner_text("#scoreReason"))
        for selector in ("#engineSeg", "#backendSeg", "#surpriseSeg", "#btnCalNeutral", "#personalCalibration",
                         "#chkDynamicWeight", "#chkNeutralGuard", ".valence-box"):
            self.assertTrue(page.is_hidden(selector), selector)
        page.get_by_text("调试日志", exact=True).click()
        visible = page.inner_text("body")
        for word in ("难过", "愤怒", "厌恶", "害怕", "sad", "HRFFA", "七类", "四类", "平视", "校准", "旧版趋势", "效价"):
            self.assertNotIn(word, visible)
        self.assertIn("frown=.8 pout=.2", visible)
        page.locator("[data-track='6']").click()
        self.refresh()
        self.assertIn("ID 6", page.inner_text("#waveTrack"))

    def test_fusion_modes_and_failed_switch(self):
        page = self.page
        self.assertEqual(page.inner_text("#fusionSeg .active"), "双路融合")
        for mode, text in (("landmarks", "仅关键点"), ("cnn", "仅图像 CNN"), ("fusion", "双路融合")):
            page.locator(f"#fusionSeg [data-val='{mode}']").click()
            page.wait_for_function("!switchingFusion")
            self.assertEqual(page.evaluate("calls.at(-1)"), ["/api/config", {"fusion_mode": mode}])
            self.assertEqual(page.inner_text("#fusionSeg .active"), text)
            self.assertIn(text, page.inner_text("#overlayBackend"))
            self.assertIn(text, page.inner_text("#weightNote"))
        page.evaluate("window.rejectChange=true")
        page.locator("#fusionSeg [data-val='cnn']").click()
        page.wait_for_function("!switchingFusion")
        self.assertEqual(page.inner_text("#fusionSeg .active"), "双路融合")
        self.assertEqual(page.locator("#fusionSeg button:enabled").count(), 3)

    def test_mark_video_filter_and_export(self):
        page = self.page
        page.locator("#markPanel summary").click()
        page.wait_for_selector("#markActions button:enabled")
        self.assertEqual(page.inner_text("#markKeys"), "1–5")
        self.assertEqual(page.locator("#markActions button").count(), 5)
        for i, label in enumerate(FIVE, 1):
            self.refresh(frame_id=70 + i)
            page.keyboard.press(str(i))
            page.wait_for_function("!marking")
            self.assertEqual(page.evaluate("calls.at(-1)"),
                             ["/api/mark_expression", {"label": label, "track_id": 4, "frame_id": 70 + i}])
        page.keyboard.press("6")
        page.keyboard.press("7")
        self.assertEqual(page.evaluate("calls.length"), 5)
        self.assertIn("第 40 帧", page.inner_text("#markResult"))
        page.locator("#videoSeek").press("ArrowRight")
        page.wait_for_function("!playbackBusy")
        self.assertEqual(page.evaluate("calls.at(-1)[1].frame_index"), 40)
        page.click("#btnPause")
        self.assertEqual(page.evaluate("calls.at(-1)"), ["/api/toggle_pause", {"source_id": 3}])
        page.select_option("#filterSelect", "raw")
        self.assertEqual(page.evaluate("calls.at(-1)"), ["/api/config", {"filter_preset": "raw"}])
        page.get_by_text("保存截图", exact=True).click()
        self.assertEqual(page.evaluate("calls.at(-1)[0]"), "/api/snapshot")
        page.click("#btnLog")
        self.refresh(log_frames=8)
        self.assertIn("导出", page.inner_text("#btnLog"))
        page.click("#btnLog")
        self.assertFalse(page.evaluate("state.logging"))

    def test_legacy_four_and_seven_classes(self):
        for count in (7, 4):
            classes = LEGACY[:count]
            self.refresh(v8_active=False, class_names=classes, wave_classes=classes, model_class_count=count,
                         smooth_label="sad", smoothed_probs={"sad": .6}, raw_probs={"sad": .7}, video=None,
                         faces=[dict(track_id=4, label="sad", confidence=.6)], dynamic_weight=True)
            self.assertEqual(self.page.locator(".prob-item").count(), count)
            self.assertEqual(self.page.inner_text("#pct_sad"), "60%")
            self.assertEqual(self.page.locator("#markActions button").count(), 7)
            self.assertEqual(self.page.is_visible("#personalCalibration"), count == 7)
            self.assertTrue(self.page.is_hidden("#fusionSeg"))
            for selector in ("#backendSeg", "#engineSeg", "#btnCalNeutral", ".valence-box", "#btnPause"):
                self.assertTrue(self.page.is_visible(selector), selector)
        self.refresh(**sample())
        self.assertEqual(self.page.locator("#bar_sad").count(), 0)
        self.assertEqual(self.page.locator("#markActions button").count(), 5)


if __name__ == "__main__":
    unittest.main()
