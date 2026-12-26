"""Offline browser tests of image upload and static preview. No HTTP server or camera."""
import base64
import json
import unittest
from pathlib import Path
from urllib.parse import quote

from tests.test_v8_ui import LEGACY, sample, sync_playwright


MOCK = """
<script>
window.state = STATE;
window.calls = [];
window.uploads = [];
window.frameRequests = 0;
window.setInterval = () => 0;
const sampleCanvas = document.createElement("canvas");
sampleCanvas.width = 32;
sampleCanvas.height = 24;
window.samplePng = sampleCanvas.toDataURL("image/png").split(",")[1];
window.sampleFile = new File([Uint8Array.from(atob(samplePng), c=>c.charCodeAt(0))],
                             "示例 照片.png", {type:"image/png"});
state.frame_jpeg = sampleCanvas.toDataURL("image/jpeg").split(",")[1];
state.show_mesh = state.show_bbox = true;
window.fetch = async (url, opts) => {
  if (url.startsWith("/api/state")) {
    const data = structuredClone(state);
    if (url === "/api/state?frame=1") frameRequests++;
    else delete data.frame_jpeg;
    return {ok:true, json: async () => data};
  }
  if (url === "/api/image") {
    uploads.push({headers:opts.headers, size:opts.body.size, file:opts.body instanceof Blob, method:opts.method});
    if (window.hold) await new Promise(resolve => window.releaseUpload=resolve);
    if (window.reject) return {ok:false, json:async()=>({ok:false, message:"文件无效"})};
    state.video = null;
    state.image = {source_id:10+uploads.length, width:32, height:24, revision:1,
                   name:decodeURIComponent(opts.headers["X-Image-Name"]), ready:!window.processing};
    state.paused = true;
    state.frame_id++;
    return {ok:true, json:async()=>({ok:true})};
  }
  const body = JSON.parse(opts.body);
  calls.push([url, body]);
  if (url === "/api/config") {
    Object.assign(state, body);
    if ("show_mesh" in body) state.image.revision++;
    if ("fusion_mode" in body) state.frame_id++;
  }
  if (url === "/api/source") {state.image=null;state.paused=false}
  if (url === "/api/mark_expression") state.annotation_count++;
  return {ok:true, json:async()=>({ok:true, count:state.annotation_count, raw_label:"frown", smooth_label:"pout"})};
};
window.transferImage = (kind, file=sampleFile) => {
  const dt = new DataTransfer();
  if (typeof file === "string") dt.setData("text/plain",file);
  else dt.items.add(file);
  const ev = kind === "drop" ? new DragEvent("drop", {dataTransfer:dt, cancelable:true})
                           : new ClipboardEvent("paste", {clipboardData:dt, cancelable:true});
  document.dispatchEvent(ev);
  return ev.defaultPrevented;
};
</script>
"""


@unittest.skipIf(sync_playwright is None, "Playwright and Chromium are required for browser tests")
class ImageUITests(unittest.TestCase):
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
        self.p = self.browser.new_page(offline=True, viewport={"width": 1380, "height": 900})
        self.addCleanup(self.p.close)
        self.p.set_default_timeout(3000)
        self.errors = []
        self.p.on("pageerror", lambda exc: self.errors.append(str(exc)))
        self.p.on("console", lambda msg: self.errors.append(msg.text) if msg.type in ("error", "warning") else None)
        self.p.set_content(self.html)
        self.p.evaluate("pollState()")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def wait_upload(self):
        self.p.wait_for_function("!imageUploading && !activePoll")

    def test_picker_single_frame_and_return_to_camera(self):
        p = self.p
        self.assertTrue(p.is_visible("#videoControls"))
        png = base64.b64decode(p.evaluate("samplePng"))
        name = "中文 #1.png"
        with p.expect_file_chooser() as chooser:
            p.click("#btnOpenImage")
        chooser.value.set_files({"name": name, "mimeType": "image/png", "buffer": png})
        self.wait_upload()
        self.assertEqual(p.evaluate("uploads"), [dict(method="POST", file=True, size=len(png),
                         headers={"X-Image-Name": quote(name), "Content-Type": "image/png"})])
        self.assertIn(name, p.inner_text("#imageInfo"))
        self.assertIn("32 × 24", p.inner_text("#imageInfo"))
        self.assertEqual(p.inner_text("#exprZh"), "皱眉")
        self.assertEqual(p.inner_text("#pct_frown"), "80%")
        for selector in ("#btnPause", "#videoControls", "#btnLog", "#filterSelect", "#exprHold",
                         "#waveCanvas", "#stableResult", "#personalCalibration", "#fpsText"):
            self.assertTrue(p.is_hidden(selector), selector)
        for selector in ("#fusionSeg", "#btnSnapshot", "#chkMesh", "#chkBbox", "#btnOpenVideo"):
            self.assertTrue(p.is_visible(selector), selector)
        self.assertTrue(p.get_attribute("#videoStream", "src").startswith("data:image/jpeg;base64,"))
        for width in (1380, 480, 360):
            p.set_viewport_size({"width": width, "height": 900})
            self.assertTrue(p.evaluate("document.documentElement.scrollWidth<=window.innerWidth"))
        p.click("#btnSnapshot")
        self.assertEqual(p.evaluate("calls.at(-1)[0]"), "/api/snapshot")
        p.click("#btnCamera")
        p.wait_for_function("!playbackBusy")
        self.assertEqual(p.get_attribute("#videoStream", "src"), "/video_feed")
        self.assertTrue(p.is_visible("#btnPause") and p.is_hidden("#imageInfo"))
        self.assertTrue(p.is_visible("#waveCanvas") and p.is_visible("#btnLog"))

    def test_paste_cache_revision_multiface_and_mark(self):
        p = self.p
        self.assertTrue(p.evaluate("transferImage('paste')"))
        self.wait_upload()
        p.click("#markPanel summary")
        p.wait_for_selector("#markActions button:enabled")
        p.evaluate("pollState()")
        self.assertEqual(p.evaluate("frameRequests"), 1)
        key = p.get_attribute("#videoStream", "data-image-key")
        p.click("#chkMesh")
        p.wait_for_function("!savingDisplay && !activePoll")
        self.assertNotEqual(p.get_attribute("#videoStream", "data-image-key"), key)
        self.assertEqual(p.evaluate("frameRequests"), 2)
        p.click("#fusionSeg [data-val=cnn]")
        p.wait_for_function("!switchingFusion")
        self.assertEqual(p.evaluate("frameRequests"), 3)
        p.click("[data-track='6']")
        p.wait_for_function("selectedTrack===6")
        p.keyboard.press("5")
        p.wait_for_function("!marking")
        self.assertEqual(p.evaluate("calls.at(-1)"),
                         ["/api/mark_expression", dict(track_id=6, frame_id=73, label="pout")])
        self.assertIn("嘟嘴", p.inner_text("#markResult"))
        self.assertNotIn("稳定", p.inner_text("#markResult"))
        self.assertEqual(p.evaluate("uploads.length"), 1)
        p.click("#markPanel summary")
        self.assertEqual(p.evaluate("frameRequests"), 3)
        self.assertTrue(p.get_attribute("#videoStream", "src").startswith("data:image/"))

    def test_drop_pending_no_face_and_repeated_input(self):
        p = self.p
        p.evaluate("window.hold=true;window.processing=true;transferImage('drop')")
        p.wait_for_function("!!window.releaseUpload")
        self.assertTrue(p.is_disabled("#btnOpenImage"))
        p.evaluate("transferImage('paste');window.releaseUpload()")
        self.wait_upload()
        self.assertEqual(p.evaluate("uploads.length"), 1)
        self.assertTrue(p.is_hidden("#videoStream"))
        self.assertEqual(p.inner_text("#exprZh"), "识别中…")
        self.assertTrue(p.is_disabled("#btnSnapshot"))
        p.evaluate("state.image.ready=true;state.detected=false;state.faces=[];state.selected_track_id=null;pollState()")
        self.assertTrue(p.is_visible("#videoStream"))
        self.assertEqual(p.inner_text("#imageStatus"), "未检测到人脸")
        self.assertEqual(p.inner_text("#exprZh"), "未检测到人脸")
        self.assertEqual(p.inner_text("#pct_frown"), "0%")
        p.click("#markPanel summary")
        self.assertEqual(p.locator("#markActions button:enabled").count(), 0)

    def test_refuses_urls_and_invalid_files_and_recovers_from_server_error(self):
        p = self.p
        for kind in ("drop", "paste"):
            self.assertTrue(p.evaluate(f"transferImage('{kind}', 'https://example.invalid/image.jpg')"))
            self.assertIn("复制图片", p.inner_text("#toast"))
        for body, text in (("new File(['bad'],'a.txt',{type:'text/plain'})", "JPG"),
                           ("new File([new Uint8Array(20*1024*1024+1)],'a.png',{type:'image/png'})", "20 MiB"),
                           ("new File(['bad'],'a.png',{type:'image/png'})", "无法读取")):
            p.evaluate(f"transferImage('drop', {body})")
            self.wait_upload()
            self.assertIn(text, p.inner_text("#toast"))
        p.evaluate("Object.defineProperty(HTMLImageElement.prototype, 'naturalWidth', {configurable:true, value:2000000})")
        p.evaluate("transferImage('drop')")
        self.wait_upload()
        self.assertIn("3200 万像素", p.inner_text("#toast"))
        self.assertEqual(p.evaluate("uploads.length"), 0)
        p.evaluate("delete HTMLImageElement.prototype.naturalWidth;window.reject=true;transferImage('paste')")
        self.wait_upload()
        self.assertIn("文件无效", p.inner_text("#toast"))
        self.assertTrue(p.is_enabled("#btnOpenImage") and p.is_visible("#videoControls"))

    def test_legacy_controls(self):
        p = self.p
        p.evaluate("transferImage('drop')")
        self.wait_upload()
        for n in (4, 7):
            p.evaluate("""names=>{
              Object.assign(state,{v8_active:false,class_names:names,model_class_count:names.length,
              raw_probs:{sad:.77,neutral:.23},smooth_label:"neutral"});
              return pollState();
            }""", LEGACY[:n])
            self.assertEqual(p.inner_text("#exprZh"), "难过")
            self.assertEqual(p.inner_text("#pct_sad"), "77%")
            for selector in ("#surpriseSeg", "#chkDynamicWeight", "#btnCalNeutral", "#personalCalibration"):
                self.assertTrue(p.is_hidden(selector), selector)
            self.assertTrue(p.is_visible("#backendSeg") and p.is_visible("#engineSeg"))


if __name__ == "__main__":
    unittest.main()
