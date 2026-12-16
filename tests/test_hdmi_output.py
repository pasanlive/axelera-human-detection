"""
Unit tests for direct HDMI Display Output (Option 1):
1. Backend auto-selection (headless -> kms, desktop DISPLAY -> window+kms, explicit overrides).
2. Frame letterboxing & format normalization (fit_frame_to_canvas).
3. PreviewHub zero-JPEG raw frame subscription for HDMI (no JPEG overhead when web idle).
4. HdmiDisplayOutput end-to-end streaming, view switching, hot-plug retry, and clean shutdown.
5. Web API /api/hdmi and /api/preview/aspect_ratio endpoints.
"""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from src.render.hdmi_output import (
    HdmiDisplayOutput,
    _BaseSink,
    fit_frame_to_canvas,
    resolve_hdmi_backends,
)
from src.render.preview import GRID, PreviewHub


class _FakeSink(_BaseSink):
    def __init__(self, name: str = "kms", fail_opens: int = 0):
        self.name = name
        self._fail_opens = fail_opens
        self.open_calls = 0
        self.frames = []
        self.closed = False

    def open(self, width: int, height: int, fps: float):
        self.open_calls += 1
        if self.open_calls <= self._fail_opens:
            return False, "No HDMI connector plugged"
        return True, f"fake {self.name} {width}x{height}@{fps}"

    def push(self, frame_bgr: np.ndarray):
        self.frames.append(frame_bgr.shape)
        return True, ""

    def close(self):
        self.closed = True


class TestHdmiOutput(unittest.TestCase):

    def test_resolve_hdmi_backends(self):
        """Verifies auto backend picks kms in headless mode and window first when DISPLAY is set."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_hdmi_backends("auto"), ["kms"])
            self.assertEqual(resolve_hdmi_backends("kms"), ["kms"])
            self.assertEqual(resolve_hdmi_backends("window"), ["window"])

        with patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True):
            self.assertEqual(resolve_hdmi_backends("auto"), ["window", "kms"])
            self.assertEqual(resolve_hdmi_backends("kms"), ["kms"])

    def test_fit_frame_to_canvas(self):
        """Verifies letterboxing, grayscale/BGRA handling, and exact contiguous uint8 dimensions."""
        # 16:9 onto 1920x1080 -> exact fit
        f169 = np.full((720, 1280, 3), 100, dtype=np.uint8)
        out = fit_frame_to_canvas(f169, 1920, 1080)
        self.assertEqual(out.shape, (1080, 1920, 3))
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertEqual(int(out[540, 960, 0]), 100)

        # 4:3 onto 1920x1080 -> centered with black pillarboxes on left/right
        f43 = np.full((480, 640, 3), 200, dtype=np.uint8)
        out43 = fit_frame_to_canvas(f43, 1920, 1080)
        self.assertEqual(out43.shape, (1080, 1920, 3))
        self.assertEqual(int(out43[540, 10, 0]), 0)      # left pillarbox
        self.assertEqual(int(out43[540, 960, 0]), 200)   # center content

        # Grayscale input converted to 3-channel BGR
        fgray = np.full((360, 640), 77, dtype=np.uint8)
        outg = fit_frame_to_canvas(fgray, 1280, 720)
        self.assertEqual(outg.shape, (720, 1280, 3))
        self.assertEqual(int(outg[360, 640, 2]), 77)

    def test_preview_hub_raw_subscription_skips_jpeg_when_no_http_viewers(self):
        """Verifies HDMI raw subscription receives frames without triggering JPEG encoding."""
        hub = PreviewHub(lambda f, p: f, preview_fps=20.0, grid_fps=10.0)
        try:
            hub.set_camera_order(["cam_01"])
            hub.acquire_raw(GRID, fps=20.0, grid_size=(1280, 720))

            with patch.object(hub, "_encode", wraps=hub._encode) as mock_enc:
                self.assertTrue(hub.wants_frame("cam_01", now=100.0))
                hub.submit("cam_01", np.full((360, 640, 3), 50, dtype=np.uint8), {})
                item = hub.wait_next_frame(GRID, last_seq=-1, timeout=1.5)
                self.assertIsNotNone(item)
                seq, frame = item
                self.assertGreater(seq, 0)
                self.assertEqual(frame.shape, (720, 1280, 3))
                # Zero JPEG encodes because no HTTP browser viewer is attached!
                self.assertEqual(mock_enc.call_count, 0)

            hub.release_raw(GRID)
            self.assertEqual(hub.viewer_count(), 0)
        finally:
            hub.stop()

    def test_hdmi_display_output_streams_frames_switches_view_and_stops_cleanly(self):
        """Verifies HdmiDisplayOutput streams PreviewHub frames, supports live view switch, and shuts down cleanly."""
        hub = PreviewHub(lambda f, p: f, preview_fps=20.0, grid_fps=10.0)
        fake_sink = _FakeSink("kms")
        hdmi = HdmiDisplayOutput(
            hub,
            config={
                "enabled": True,
                "backend": "kms",
                "resolution": [1280, 720],
                "fps": 20.0,
                "view": GRID,
                "retry_interval_s": 0.1,
            },
            sink_factory=lambda backend: fake_sink,
        )
        try:
            hub.set_camera_order(["cam_01", "cam_02"])
            hdmi.start()
            # Submit frames to trigger raw grid composition
            for i in range(4):
                hub.submit("cam_01", np.full((360, 640, 3), 80 + i, dtype=np.uint8), {})
                hub.submit("cam_02", np.full((360, 640, 3), 140 + i, dtype=np.uint8), {})
                time.sleep(0.06)

            deadline = time.time() + 2.0
            while hdmi.frames_displayed < 1 and time.time() < deadline:
                time.sleep(0.05)

            st = hdmi.status()
            self.assertTrue(st["enabled"])
            self.assertTrue(st["active"])
            self.assertEqual(st["backend"], "kms")
            self.assertEqual(st["resolution"], [1280, 720])
            self.assertGreaterEqual(st["frames_displayed"], 1)
            self.assertIn((720, 1280, 3), fake_sink.frames)

            # Live view switch to single camera
            hdmi.set_view("cam_01")
            self.assertEqual(hdmi.status()["view"], "cam_01")
        finally:
            hdmi.stop()
            hub.stop()

        self.assertTrue(fake_sink.closed)
        self.assertFalse(hdmi.status()["active"])
        self.assertEqual(hub.viewer_count(), 0)

    def test_hdmi_retries_gracefully_when_display_initially_unplugged(self):
        """Verifies HdmiDisplayOutput recovers automatically when HDMI becomes available after initial failure."""
        hub = PreviewHub(lambda f, p: f, preview_fps=15.0, grid_fps=10.0)
        sinks = []

        def factory(backend):
            # First sink fails to open (cable unplugged); second succeeds (hot-plugged)
            s = _FakeSink(backend, fail_opens=1 if len(sinks) == 0 else 0)
            sinks.append(s)
            return s

        hdmi = HdmiDisplayOutput(
            hub,
            config={
                "enabled": True,
                "backend": "kms",
                "resolution": [1280, 720],
                "fps": 15.0,
                "retry_interval_s": 0.1,
            },
            sink_factory=factory,
        )
        try:
            hdmi.start()
            deadline = time.time() + 2.5
            while not hdmi.status()["active"] and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(hdmi.status()["active"])
            self.assertGreaterEqual(len(sinks), 2)
        finally:
            hdmi.stop()
            hub.stop()

    def test_web_api_hdmi_and_aspect_ratio_endpoints(self):
        """Verifies GET/POST /api/hdmi and POST /api/preview/aspect_ratio."""
        from src.pipeline import MultiCameraPipeline
        from src.web.server import WebServer

        cfg = {
            "cameras": [{"id": "cam_01", "name": "Cam 1", "source": "rtsp://test/1", "enabled": True}],
            "models": {"human_detector": {"enabled": True}},
            "hdmi": {"enabled": False, "backend": "kms", "resolution": [1280, 720]},
        }
        pipe = MultiCameraPipeline(cfg, simulate=True)
        srv = WebServer(pipe)
        try:
            code, st = srv.handle_api("GET", "/api/hdmi", {}, {})
            self.assertEqual(code, 200)
            self.assertFalse(st["enabled"])
            self.assertEqual(st["view"], "grid")

            code, resp = srv.handle_api("POST", "/api/hdmi", {}, {"view": "cam_01"})
            self.assertEqual(code, 200)
            self.assertEqual(resp["hdmi"]["view"], "cam_01")

            code, resp_ar = srv.handle_api("POST", "/api/preview/aspect_ratio", {}, {"aspect_ratio": "16:9"})
            self.assertEqual(code, 200)
            self.assertEqual(resp_ar["aspect_ratio"], "16:9")
            self.assertEqual(pipe.preview.default_aspect_ratio, "16:9")
        finally:
            pipe.stop()

    def test_hdmi_dashboard_url_overlay(self):
        """Verifies Web Dashboard URL badge renders cleanly on HDMI frames without mutating source buffer."""
        from src.render.hdmi_output import draw_dashboard_url_overlay

        base = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = draw_dashboard_url_overlay(base, "http://192.168.1.93:8000")
        self.assertEqual(out.shape, base.shape)
        # Source array was not mutated
        self.assertEqual(int(base.sum()), 0)
        # Bottom-right badge region contains rendered overlay pixels
        self.assertGreater(int(out[660:715, 800:1275].sum()), 0)

        # HdmiDisplayOutput.set_dashboard_url updates status and splash frame
        hub = PreviewHub(lambda f, p: f)
        try:
            hdmi = HdmiDisplayOutput(hub, config={"enabled": False, "resolution": [1280, 720]})
            hdmi.set_dashboard_url("http://192.168.1.93:8000")
            st = hdmi.status()
            self.assertTrue(st["show_dashboard_url"])
            self.assertEqual(st["dashboard_url"], "http://192.168.1.93:8000")
            splash = hdmi._make_splash_frame()
            self.assertEqual(splash.shape, (720, 1280, 3))
            self.assertGreater(int(splash[660:715, 800:1275].sum()), 0)
        finally:
            hub.stop()

    def test_hdmi_kiosk_backend_and_zero_raw_overhead(self):
        """Verifies interactive HDMI kiosk backend resolves cleanly, builds kiosk args, and skips raw BGR subscription."""
        from src.render.hdmi_output import _BrowserKioskSink

        self.assertEqual(resolve_hdmi_backends("kiosk"), ["kiosk"])

        cmd = _BrowserKioskSink.build_browser_cmd(
            "chromium", "/usr/bin/chromium-browser", "http://127.0.0.1:8000/?kiosk=1", "/tmp/prof"
        )
        self.assertIn("--kiosk", cmd)
        self.assertIn("--app=http://127.0.0.1:8000/?kiosk=1", cmd)
        self.assertIn("--user-data-dir=/tmp/prof", cmd)

        class _FakeKioskSink:
            name = "kiosk"
            pushes_frames = False

            def __init__(self):
                self.opened = False
                self.closed = False

            def open(self, w, h, fps):
                self.opened = True
                return True, "fake kiosk active"

            def is_alive(self):
                return self.opened and not self.closed

            def push(self, frame):
                raise AssertionError("kiosk backend must not push raw BGR frames")

            def close(self):
                self.closed = True

        hub = PreviewHub(lambda f, p: f)
        sink = _FakeKioskSink()
        hdmi = HdmiDisplayOutput(
            hub,
            config={"enabled": True, "backend": "kiosk", "retry_interval_s": 0.1},
            sink_factory=lambda b: sink,
        )
        hdmi.set_dashboard_url("http://192.168.1.121:8000", local_url="http://127.0.0.1:8000")
        try:
            hdmi.start()
            deadline = time.time() + 2.0
            while not sink.opened and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(sink.opened)
            st = hdmi.status()
            self.assertTrue(st["active"])
            self.assertEqual(st["backend"], "kiosk")
            # Zero raw BGR frame viewers registered on PreviewHub
            self.assertEqual(hub.viewer_count(), 0)
        finally:
            hdmi.stop()
            hub.stop()
            self.assertTrue(sink.closed)


if __name__ == "__main__":
    unittest.main()
