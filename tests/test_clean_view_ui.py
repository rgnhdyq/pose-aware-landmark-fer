"""Test annotation visibility in the offline browser with a simulated overlay renderer."""
import json
import unittest
from pathlib import Path

from tests.test_image_ui import MOCK
from tests.test_v8_ui import sample, sync_playwright


OVERLAYS = """
<script>
const baseFetch = window.fetch;
state.overlay_revision = 0;
window.fetch = async (url, opts) => {
  if (url !== "/api/config" || !opts.body.includes("show_mesh")) return baseFetch(url, opts);
  if (window.delayDisplay) await new Promise(resolve => window.finishDisplay = resolve);
  if (window.failDisplay) return {ok: true, json: async () => ({ok: false, message: "显示设置失败"})};
  const flags = JSON.parse(opts.body);
  calls.push([url, flags]);
  Object.assign(state, flags);
  if (state.image) state.image.revision++;
  state.overlay_revision++;
  const ctx = sampleCanvas.getContext("2d");
  ctx.fillStyle = state.show_mesh || state.show_bbox ? "red" : "blue";
  ctx.fillRect(0, 0, sampleCanvas.width, sampleCanvas.height);
  state.frame_jpeg = sampleCanvas.toDataURL("image/jpeg").split(",")[1];
  return {ok:true, json:async () => ({ok:true})};
};
</script>
"""


@unittest.skipIf(sync_playwright is None, "Playwright and Chromium needed for browser checks")
class CleanViewUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = cls.enterClassContext(sync_playwright())
        if not Path(runtime.chromium.executable_path).exists():
            raise unittest.SkipTest("Playwright Chromium is not installed")
        cls.browser = runtime.chromium.launch(headless=True)
        cls.addClassCleanup(cls.browser.close)
        source = (Path(__file__).resolve().parents[1] / "web_ui" / "index.html").read_text(encoding="utf8")
        mock = MOCK.replace("STATE", json.dumps(sample())) + OVERLAYS
        cls.html = source.replace('src="/video_feed"', '').replace("</head>", mock + "</head>")

    def setUp(self):
        self.p = self.browser.new_page(offline=True, viewport={"width": 1380, "height": 900})
        self.addCleanup(self.p.close)
        self.p.set_default_timeout(3000)
        self.errors = []
        self.p.on("pageerror", lambda error: self.errors.append(str(error)))
        self.p.on("console", lambda msg: self.errors.append(msg.text) if msg.type in ("warning", "error") else None)
        self.p.set_content(self.html)
        self.p.evaluate("pollState()")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def click_display(self, selector="#btnCleanView"):
        self.p.click(selector)
        self.p.wait_for_function("!savingDisplay && !activePoll")

    def check_flags(self, mesh, bbox):
        p = self.p
        self.assertEqual(p.is_checked("#chkMesh"), mesh)
        self.assertEqual(p.is_checked("#chkBbox"), bbox)
        self.assertEqual(p.is_visible("#previewBadges"), mesh or bbox)
        self.assertEqual(p.is_visible(".vis-legend"), mesh)
        self.assertEqual(p.inner_text("#btnCleanView"), "隐藏标注" if mesh or bbox else "显示标注")
        self.assertEqual(p.get_attribute("#btnCleanView", "aria-pressed"), str(not (mesh or bbox)).lower())
        for word in ("关键点", "人脸框", "预测文字"):
            self.assertIn(word, p.get_attribute("#btnCleanView", "title"))

    def test_paused_video_keeps_frame_scores_and_marking(self):
        p = self.p
        p.click("#markPanel summary")
        p.wait_for_selector("#markActions button:enabled")
        self.check_flags(True, True)
        old_jpeg = p.get_attribute("#videoStream", "src")
        old_score = p.inner_text("#exprConf")
        self.click_display()
        self.check_flags(False, False)
        self.assertEqual(p.evaluate("calls"), [["/api/config", {"show_mesh": False, "show_bbox": False}]])
        self.assertNotEqual(p.get_attribute("#videoStream", "src"), old_jpeg)
        self.assertEqual(p.inner_text("#exprConf"), old_score)
        self.assertEqual(p.input_value("#videoSeek"), "39")
        self.assertTrue(p.evaluate("state.paused"))
        p.click("#markActions [data-label=pout]")
        self.assertEqual(p.evaluate("calls.at(-1)"),
                         ["/api/mark_expression", {"track_id": 4, "label": "pout", "frame_id": 71}])
        self.click_display()
        self.check_flags(True, True)
        self.assertEqual(p.evaluate("calls.at(-1)"), ["/api/config", {"show_mesh": True, "show_bbox": True}])

    def test_restore_individual_settings_across_polls_and_source_changes(self):
        p = self.p
        for selector, combination in (("#chkMesh", (False, True)), ("#chkBbox", (True, False))):
            p.evaluate("state.show_mesh=state.show_bbox=true;pollState()")
            self.click_display(selector)
            self.check_flags(*combination)
            self.click_display()
            p.evaluate("state.video=null;state.paused=false;pollState()")
            p.evaluate("pollState()")
            self.check_flags(False, False)
            self.click_display()
            self.check_flags(*combination)
            self.assertEqual(p.evaluate("calls.at(-1)[1]"), dict(show_mesh=combination[0], show_bbox=combination[1]))
        self.click_display("#chkMesh")
        self.check_flags(False, False)
        self.click_display("#chkBbox")
        self.check_flags(False, True)

    def test_image_refreshes_on_overlay_revision_without_new_frame(self):
        p = self.p
        p.evaluate("transferImage('paste')")
        p.wait_for_function("!imageUploading && !activePoll")
        old_jpeg = p.get_attribute("#videoStream", "src")
        self.click_display()
        self.check_flags(False, False)
        self.assertEqual(p.evaluate("frameRequests"), 2)
        self.assertNotEqual(p.get_attribute("#videoStream", "src"), old_jpeg)
        self.assertEqual(p.get_attribute("#videoStream", "data-frame-id"), "72")
        p.evaluate("pollState()")
        self.assertEqual(p.evaluate("frameRequests"), 2)
        p.evaluate("state.overlay_revision++;pollState()")
        self.assertEqual(p.evaluate("frameRequests"), 3)
        p.click("#btnSnapshot")
        self.assertEqual(p.evaluate("calls.at(-1)[0]"), "/api/snapshot")
        self.click_display()
        self.check_flags(True, True)
        self.assertEqual(p.evaluate("uploads.length"), 1)

    def test_pending_failure_and_layout(self):
        p = self.p
        p.evaluate("state.paused=false;window.delayDisplay=true;window.failDisplay=true;pollState()")
        p.click("#btnCleanView")
        p.wait_for_function("!!window.finishDisplay")
        for selector in ("#btnCleanView", "#chkMesh", "#chkBbox", "#btnSnapshot"):
            self.assertTrue(p.is_disabled(selector))
        p.evaluate("window.finishDisplay()")
        p.wait_for_function("!savingDisplay")
        self.check_flags(True, True)
        self.assertIn("显示设置失败", p.inner_text("#toast"))
        p.evaluate("window.failDisplay=window.delayDisplay=false")
        self.click_display()
        self.assertFalse(p.evaluate("state.paused"))
        self.check_flags(False, False)
        p.evaluate("state.video=null;pollState()")
        self.click_display()
        self.check_flags(True, True)
        for width in (1380, 1080, 480, 360):
            p.set_viewport_size({"width": width, "height": 900})
            self.assertTrue(p.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
            for selector in ("#btnPause", "#btnCleanView", "#btnOpenImage", "#btnSnapshot", "#btnLog"):
                self.assertTrue(p.is_visible(selector), selector)


if __name__ == "__main__":
    unittest.main()
