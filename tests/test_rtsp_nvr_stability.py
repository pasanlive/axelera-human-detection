"""
Unit tests for multi-channel NVR RTSP stability, Metis AIPU leak prevention,
ProcessSupervisor crash diagnostics, and PlateDatabase pruning:
1. Pure-Python RTSP pre-flight prober (200 OK, RFC 2617 Digest Auth with socket close, 404, non-RTSP).
2. Multi-channel NVR batch staggering (_split_nvr_stagger_batch).
3. Offline camera isolation without mutating self.plan (preserving _schedule_reconnect).
4. Iterative, leak-free _rebuild() cleanup on GStreamer preroll failure.
5. ProcessSupervisor crash classification (axr_device_connect vs RTSP) & conditional firmware reload.
6. PlateDatabase max_unique_plates cap and pruning on load/log.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.utils.plate_db import PlateDatabase
from src.utils.supervisor import ProcessSupervisor
from src.voyager.capacity_planner import CapacityPlan, NetworkSpec, PipelineGroup, TIERS
from src.voyager.rtsp_probe import probe_rtsp_sources, probe_rtsp_url
from src.voyager.stream_runtime import VoyagerRuntime


class _MockRTSPServer:
    """Minimal local TCP RTSP server supporting 200, 404, and Dahua-style Digest Auth."""

    def __init__(self, routes: dict, close_after_401: bool = True):
        self.routes = routes  # path_query -> ("200" | "404" | "digest", user, pwd)
        self.close_after_401 = close_after_401
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket):
        realm = "Login to DahuaNVR"
        nonce = "deadbeef12345678"
        conn.settimeout(2.0)
        try:
            for _ in range(3):
                data = conn.recv(4096)
                if not data:
                    break
                text = data.decode("latin-1", errors="replace")
                lines = text.splitlines()
                if not lines:
                    break
                parts = lines[0].split()
                method = parts[0]
                uri = parts[1] if len(parts) > 1 else ""
                path_q = "/" + uri.split("/", 3)[-1] if uri.count("/") >= 3 else "/"

                cseq = "1"
                auth_hdr = ""
                for ln in lines[1:]:
                    if ln.lower().startswith("cseq:"):
                        cseq = ln.split(":", 1)[1].strip()
                    elif ln.lower().startswith("authorization:"):
                        auth_hdr = ln.split(":", 1)[1].strip()

                mode, expected_user, expected_pwd = self.routes.get(path_q, ("404", "", ""))
                if mode == "200":
                    conn.sendall(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Type: application/sdp\r\n\r\n".encode())
                    break
                elif mode == "404":
                    conn.sendall(f"RTSP/1.0 404 Not Found\r\nCSeq: {cseq}\r\n\r\n".encode())
                    break
                elif mode == "digest":
                    ha1 = hashlib.md5(f"{expected_user}:{realm}:{expected_pwd}".encode()).hexdigest()
                    ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
                    expected_resp = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
                    if f'response="{expected_resp}"' in auth_hdr:
                        conn.sendall(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Type: application/sdp\r\n\r\n".encode())
                        break
                    else:
                        conn.sendall(
                            f'RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\n'
                            f'WWW-Authenticate: Digest realm="{realm}", nonce="{nonce}"\r\n\r\n'.encode()
                        )
                        if self.close_after_401:
                            break
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def close(self):
        self._stop.set()
        try:
            self._sock.close()
        except Exception:
            pass
        self._thread.join(timeout=1.0)


class TestRtspNvrStability(unittest.TestCase):

    def test_rtsp_probe_direct_digest_and_404(self):
        """Verifies pure-Python RTSP DESCRIBE probe for 200 OK, Digest Auth (with 401 disconnect), and 404."""
        srv = _MockRTSPServer(
            routes={
                "/cam/realmonitor?channel=1&subtype=1": ("200", "", ""),
                "/cam/realmonitor?channel=2&subtype=1": ("digest", "admin", "secret123"),
                "/cam/realmonitor?channel=4&subtype=1": ("404", "", ""),
            },
            close_after_401=True,
        )
        try:
            ok1, det1, _ = probe_rtsp_url(f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=1&subtype=1", timeout_s=2.0)
            self.assertTrue(ok1)
            self.assertIn("200", det1)

            ok2, det2, _ = probe_rtsp_url(
                f"rtsp://admin:secret123@127.0.0.1:{srv.port}/cam/realmonitor?channel=2&subtype=1",
                timeout_s=2.0,
            )
            self.assertTrue(ok2, f"Expected Digest auth to succeed, got: {det2}")
            self.assertIn("200", det2)

            # Wrong password must fail with 401
            ok2_bad, det2_bad, _ = probe_rtsp_url(
                f"rtsp://admin:wrongpass@127.0.0.1:{srv.port}/cam/realmonitor?channel=2&subtype=1",
                timeout_s=2.0,
            )
            self.assertFalse(ok2_bad)
            self.assertIn("401", det2_bad)

            # Offline channel returns 404
            ok4, det4, _ = probe_rtsp_url(
                f"rtsp://admin:secret123@127.0.0.1:{srv.port}/cam/realmonitor?channel=4&subtype=1",
                timeout_s=2.0,
            )
            self.assertFalse(ok4)
            self.assertIn("404", det4)

            # Non-RTSP bypass
            ok_file, det_file, _ = probe_rtsp_url("/tmp/sample.mp4")
            self.assertTrue(ok_file)
            self.assertEqual(det_file, "non-rtsp")

            # Batch probe separates reachable vs unreachable
            reachable, unreachable = probe_rtsp_sources(
                [
                    ("cam_01", f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=1&subtype=1"),
                    ("cam_02", f"rtsp://admin:secret123@127.0.0.1:{srv.port}/cam/realmonitor?channel=2&subtype=1"),
                    ("cam_03", f"rtsp://admin:secret123@127.0.0.1:{srv.port}/cam/realmonitor?channel=4&subtype=1"),
                ],
                timeout_s=2.0,
                same_host_stagger_s=0.05,
                transient_retries=0,
            )
            self.assertEqual([c for c, _ in reachable], ["cam_01", "cam_02"])
            self.assertEqual([c for c, _, _ in unreachable], ["cam_03"])
        finally:
            srv.close()

    def test_split_nvr_stagger_batch(self):
        """Verifies same-host NVR channels are staggered while independent IP cameras start together."""
        nvr_pairs = [
            ("cam_01", "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=1&subtype=1"),
            ("cam_02", "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=2&subtype=1"),
            ("cam_03", "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=4&subtype=1"),
            ("cam_04", "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=5&subtype=1"),
        ]
        init, stag = VoyagerRuntime._split_nvr_stagger_batch(nvr_pairs, stagger_enabled=True)
        self.assertEqual([c for c, _ in init], ["cam_01"])
        self.assertEqual([c for c, _ in stag], ["cam_02", "cam_03", "cam_04"])

        # Independent cameras on distinct hosts all start in the initial batch
        indep_pairs = [
            ("cam_a", "rtsp://u:p@192.168.1.10:554/stream1"),
            ("cam_b", "rtsp://u:p@192.168.1.11:554/stream1"),
        ]
        init2, stag2 = VoyagerRuntime._split_nvr_stagger_batch(indep_pairs, stagger_enabled=True)
        self.assertEqual([c for c, _ in init2], ["cam_a", "cam_b"])
        self.assertEqual(stag2, [])

    def test_rebuild_staggers_nvr_and_preserves_plan_for_offline_camera(self):
        """Verifies _rebuild probes before AIPU alloc, staggers NVR channels, and keeps self.plan intact."""
        srv = _MockRTSPServer(
            routes={
                "/cam/realmonitor?channel=1&subtype=1": ("200", "", ""),
                "/cam/realmonitor?channel=2&subtype=1": ("200", "", ""),
                "/cam/realmonitor?channel=4&subtype=1": ("404", "", ""),  # Offline!
                "/cam/realmonitor?channel=5&subtype=1": ("200", "", ""),
            }
        )
        try:
            added_sources = []
            created_initial_sources = []
            stop_evt = threading.Event()

            class FakeStream:
                def __init__(self, initial_srcs):
                    self._next_sid = len(initial_srcs)
                    self.pipelines = [SimpleNamespace(sources={i: s for i, s in enumerate(initial_srcs)})]

                def add_source(self, src, pipeline=None):
                    sid = self._next_sid
                    self._next_sid += 1
                    added_sources.append(src)
                    return sid

                def with_events(self):
                    while not stop_evt.is_set():
                        time.sleep(0.05)
                    return iter([])

                def stop(self):
                    stop_evt.set()

            def fake_create_stream(**kwargs):
                created_initial_sources.append(list(kwargs["sources"]))
                return FakeStream(kwargs["sources"])

            fake_sdk = SimpleNamespace(
                create_inference_stream=fake_create_stream,
                FrameEventType=SimpleNamespace(source_error="err", end_of_source="eos"),
            )

            with patch("src.voyager.sdk.sdk_modules", return_value=fake_sdk), \
                 patch.object(VoyagerRuntime, "network_yaml", return_value="/tmp/net.yaml"):
                runtime = VoyagerRuntime(
                    {
                        "disable_tracers": True,
                        "patch_voyager_input": False,
                        "rtsp_preflight_probe": True,
                        "rtsp_probe_timeout_s": 2.0,
                        "reconnect_interval_s": 10.0,
                    },
                    on_result=lambda *a: None,
                    on_event=lambda *a: None,
                )

                spec = NetworkSpec("yolov8spose", face=True, lpr=True)
                group = PipelineGroup(
                    spec=spec,
                    camera_ids=["cam_01", "cam_02", "cam_03", "cam_04"],
                    sources=[
                        f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=1&subtype=1",
                        f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=2&subtype=1",
                        f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=4&subtype=1",
                        f"rtsp://127.0.0.1:{srv.port}/cam/realmonitor?channel=5&subtype=1",
                    ],
                )
                plan = CapacityPlan(
                    tier=TIERS[1],
                    fps=15,
                    groups=[group],
                    aipu_utilization=0.3,
                    decode_mpx_per_s=20.0,
                    decode_utilization=0.02,
                    host_results_per_s=60.0,
                    overloaded=False,
                    profile="auto",
                )

                try:
                    runtime._rebuild(plan)

                    # 1. All 3 reachable NVR channels (ch1, ch2, ch5) passed together to create_inference_stream
                    self.assertEqual(len(created_initial_sources), 1)
                    self.assertEqual(len(created_initial_sources[0]), 3)
                    self.assertTrue(any("channel=1" in s for s in created_initial_sources[0]))
                    self.assertTrue(any("channel=2" in s for s in created_initial_sources[0]))
                    self.assertTrue(any("channel=5" in s for s in created_initial_sources[0]))
                    self.assertEqual(len(runtime._sid_to_cam), 3)

                    # 2. Offline channel (cam_03 / ch4) was isolated WITHOUT mutating self.plan!
                    self.assertIsNotNone(runtime.plan.group_for("cam_03"))
                    self.assertEqual(runtime.camera_state.get("cam_03"), "error")
                    self.assertIn("cam_03", runtime._reconnecting)
                finally:
                    runtime.stop()
        finally:
            srv.close()

    def test_rebuild_cleans_up_leaked_pipeline_and_isolates_after_retry(self):
        """Verifies iterative _rebuild calls _cleanup_failed_pipeline_elements, retries all channels once, then isolates failing channel."""
        attempts = []
        stop_evt = threading.Event()

        class FakeStream:
            def __init__(self, srcs):
                self.pipelines = [SimpleNamespace(sources={i: s for i, s in enumerate(srcs)})]

            def add_source(self, src, pipeline=None):
                return len(self.pipelines[0].sources)

            def with_events(self):
                while not stop_evt.is_set():
                    time.sleep(0.05)
                return iter([])

            def stop(self):
                stop_evt.set()

        def fake_create_stream(**kwargs):
            srcs = list(kwargs["sources"])
            attempts.append(srcs)
            # Fail both initial attempt and first full retry on channel=1 (rtspsrc0)
            if len(attempts) <= 2:
                raise RuntimeError(
                    "Error in GStreamer pipeline from an unlinked source : rtspsrc0 "
                    "(location:rtsp://192.168.1.103:554/cam/realmonitor?channel=1&subtype=1): "
                    "gst_rtspsrc_retrieve_sdp (): Failed to connect."
                )
            return FakeStream(srcs)

        fake_sdk = SimpleNamespace(
            create_inference_stream=fake_create_stream,
            FrameEventType=SimpleNamespace(source_error="err", end_of_source="eos"),
        )

        with patch("src.voyager.sdk.sdk_modules", return_value=fake_sdk), \
             patch.object(VoyagerRuntime, "network_yaml", return_value="/tmp/net.yaml"), \
             patch("src.voyager.stream_runtime._cleanup_failed_pipeline_elements", return_value=1) as mock_cleanup, \
             patch.object(VoyagerRuntime, "_interruptible_sleep", return_value=True):
            runtime = VoyagerRuntime(
                {
                    "disable_tracers": True,
                    "patch_voyager_input": False,
                    "rtsp_preflight_probe": False,
                    "stagger_nvr_sources": False,
                    "reconnect_interval_s": 10.0,
                },
                on_result=lambda *a: None,
                on_event=lambda *a: None,
            )
            spec = NetworkSpec("yolov8spose", face=True, lpr=True)
            group = PipelineGroup(
                spec=spec,
                camera_ids=["cam_01", "cam_02"],
                sources=[
                    "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=1&subtype=1",
                    "rtsp://u:p@192.168.1.103:554/cam/realmonitor?channel=2&subtype=1",
                ],
            )
            plan = CapacityPlan(
                tier=TIERS[1],
                fps=15,
                groups=[group],
                aipu_utilization=0.2,
                decode_mpx_per_s=10.0,
                decode_utilization=0.01,
                host_results_per_s=30.0,
                overloaded=False,
                profile="auto",
            )
            try:
                runtime._rebuild(plan)
                # Attempt 1 & 2 failed on cam_01 -> cleanup ran twice -> Attempt 3 isolated cam_01 and started cam_02
                self.assertEqual(mock_cleanup.call_count, 2)
                self.assertEqual(len(attempts), 3)
                self.assertEqual(len(attempts[0]), 2)
                self.assertEqual(len(attempts[1]), 2)
                self.assertEqual(len(attempts[2]), 1)
                self.assertIn("channel=2", attempts[2][0])
                # cam_01 remains in self.plan and is scheduled for reconnect (or immediately reconnected in mock)
                self.assertIsNotNone(runtime.plan.group_for("cam_01"))
                self.assertTrue("cam_01" in runtime._reconnecting or "cam_01" in runtime._cam_to_sid)
            finally:
                runtime.stop()

    def test_preview_compose_grid_renders_2x2_for_four_configured_cameras(self):
        """Verifies Multi-Grid displays a full 2x2 grid for 4 configured cameras even while 3 are connecting."""
        import numpy as np
        from src.render.preview import PreviewHub

        hub = PreviewHub(lambda f, p: f, grid_size=(1280, 720))
        try:
            hub.set_camera_order(["cam_01", "cam_02", "cam_03", "cam_04"])
            # Only cam_01 has delivered a 16:9 frame so far
            hub._tiles["cam_01"] = np.full((360, 640, 3), 120, dtype=np.uint8)
            grid = hub.compose_grid()
            # 2x2 grid of 640x360 tiles -> 1280x720 (NOT collapsed to 1x1 1280x720 single frame)
            self.assertEqual(grid.shape, (720, 1280, 3))
            # Top-left quadrant (cam_01) has live pixel value ~120
            self.assertGreater(float(grid[100, 100].mean()), 100.0)
            # Top-right quadrant (cam_02 placeholder) is dark placeholder (~24)
            self.assertLess(float(grid[100, 900].mean()), 60.0)
        finally:
            hub.stop()

    def test_supervisor_crash_classification_and_conditional_firmware_reload(self):
        """Verifies supervisor classifies axr_device_connect & RTSP errors and avoids unnecessary firmware reload."""
        sup = ProcessSupervisor(["echo", "ok"])

        # Case 1: axr_device_connect C++ abort -> HW crash -> reload firmware
        sup.output_buffer.clear()
        sup.output_buffer.append("what():  axr_device_connect failed : requested num_sub_devices(1) > available (4)")
        reason_hw = sup._extract_crash_reason()
        self.assertIn("axr_device_connect", reason_hw)
        self.assertTrue(sup._needs_firmware_reload(-6, "SIGABRT", reason_hw))

        # Case 2: RTSP preroll error with exit code 1 -> network error -> skip firmware reload
        sup.output_buffer.clear()
        sup.output_buffer.append("ERROR : gst_rtspsrc_retrieve_sdp (): Failed to connect. (Generic error)")
        sup.output_buffer.append("[FATAL] Voyager stream failed to start (see above).")
        reason_rtsp = sup._extract_crash_reason()
        self.assertIn("RTSP", reason_rtsp)
        self.assertFalse(sup._needs_firmware_reload(1, "NONE", reason_rtsp))

    def test_plate_db_prunes_excess_unique_plates(self):
        """Verifies PlateDatabase enforces max_unique_plates cap and keeps most recent plates."""
        with tempfile.TemporaryDirectory() as td:
            db_path = os.path.join(td, "plate_db.json")
            # Seed a bloated DB with 250 unique plates
            bloated = {
                "unique_plates": {
                    f"CAB-{1000 + i}": {
                        "first_seen": float(i),
                        "last_seen": float(i),
                        "count": 1,
                        "cameras": ["cam_01"],
                    }
                    for i in range(250)
                },
                "events": [],
            }
            with open(db_path, "w") as f:
                json.dump(bloated, f)

            db = PlateDatabase(db_path=db_path, max_events=500, max_unique_plates=100)
            self.assertEqual(len(db.unique_plates), 100)
            # Most recent entry (i=249 -> CAB-1249) kept; oldest (i=0 -> CAB-1000) pruned
            self.assertIn("CAB-1249", db.unique_plates)
            self.assertNotIn("CAB-1000", db.unique_plates)

            # Logging a new plate keeps count <= 100
            db.log_plate("WP-9999", "cam_01", confidence=0.95, now=1000.0)
            self.assertEqual(len(db.unique_plates), 100)
            self.assertIn("WP-9999", db.unique_plates)
            db.close()

    def test_anamorphic_dar_correction_for_nvr_streams(self):
        """Verifies PAL/NTSC D1/CIF NVR frames auto-correct to 16:9 with crisp overlay coordinate scaling."""
        import numpy as np
        from src.render.preview import apply_dar_correction, resolve_display_aspect_ratio

        # Half-horizontal "Lite / N" formats (8:9 = 0.889): 720N, 1080N, 4M-N, 5M-N -> auto 16:9
        self.assertAlmostEqual(resolve_display_aspect_ratio(640, 720, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(960, 1080, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(1280, 1440, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(320, 360, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(1296, 1944, "auto"), 16.0 / 9.0, places=4)

        # PAL D1 (704x576), PAL CIF (352x288), NTSC D1 (704x480) -> auto 16:9
        self.assertAlmostEqual(resolve_display_aspect_ratio(704, 576, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(352, 288, "auto"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(704, 480, "auto"), 16.0 / 9.0, places=4)

        # Native square-pixel streams untouched in auto mode
        self.assertIsNone(resolve_display_aspect_ratio(1920, 1080, "auto"))
        self.assertIsNone(resolve_display_aspect_ratio(1280, 720, "auto"))
        self.assertIsNone(resolve_display_aspect_ratio(640, 360, "auto"))
        self.assertIsNone(resolve_display_aspect_ratio(640, 480, "auto"))

        # Verify 720N (640x720) unsquishes to exact 1280x720 (2.0x horizontal)
        n720_frame = np.zeros((720, 640, 3), dtype=np.uint8)
        out_720, _ = apply_dar_correction(n720_frame, {}, mode="auto")
        self.assertEqual(out_720.shape, (720, 1280, 3))

        # Explicit overrides
        self.assertIsNone(resolve_display_aspect_ratio(704, 576, "native"))
        self.assertAlmostEqual(resolve_display_aspect_ratio(640, 480, "16:9"), 16.0 / 9.0, places=4)
        self.assertAlmostEqual(resolve_display_aspect_ratio(704, 576, "4:3"), 4.0 / 3.0, places=4)

        # Apply DAR correction to a 704x576 PAL D1 frame + pixel-space and normalized overlays
        pal_frame = np.zeros((576, 704, 3), dtype=np.uint8)
        pkt = {
            "detections": [{"bbox": [100.0, 100.0, 200.0, 300.0], "confidence": 0.9, "track_id": 1}],
            "faces": [{"bbox": [0.2, 0.2, 0.3, 0.4], "name": "Alice", "similarity": 0.85}],  # normalized!
            "plates": [{"bbox": [300.0, 400.0, 400.0, 440.0], "plate_text": "CAB-1234"}],
            "poses": [{"keypoints": np.array([[150.0, 200.0, 0.95]], dtype=np.float32)}],
            "zones": [{"id": "z1", "points": [[352, 100], [352, 500]]}],
        }
        out_frame, out_pkt = apply_dar_correction(pal_frame, pkt, mode="auto")
        # 576 * 16/9 = 1024 -> 1024x576 widescreen!
        self.assertEqual(out_frame.shape, (576, 1024, 3))
        sx = 1024.0 / 704.0
        # Pixel boxes scaled horizontally, Y untouched
        self.assertAlmostEqual(out_pkt["detections"][0]["bbox"][0], 100.0 * sx, places=2)
        self.assertAlmostEqual(out_pkt["detections"][0]["bbox"][1], 100.0, places=2)
        self.assertAlmostEqual(out_pkt["detections"][0]["bbox"][2], 200.0 * sx, places=2)
        # Normalized face box untouched
        self.assertEqual(out_pkt["faces"][0]["bbox"], [0.2, 0.2, 0.3, 0.4])
        # Pose keypoints and zone points scaled horizontally
        self.assertAlmostEqual(float(out_pkt["poses"][0]["keypoints"][0, 0]), 150.0 * sx, places=1)
        self.assertEqual(out_pkt["zones"][0]["points"][0][0], int(round(352 * sx)))

    def test_voyager_rtsp_patch_uses_videorate_max_rate_and_unquotes_password(self):
        """Verifies RTSP input patch uses videorate max-rate (no rigid capsfilter) and unquotes %23 passwords."""
        import sys
        import types
        import src.voyager.stream_runtime as sr

        fake_axelera = types.ModuleType("axelera")
        fake_app = types.ModuleType("axelera.app")
        fake_pipe = types.ModuleType("axelera.app.pipe")
        fake_io = types.ModuleType("axelera.app.pipe.io")
        fake_config = types.ModuleType("axelera.app.config")
        fake_gst_helper = types.ModuleType("axelera.app.pipe.gst_helper")
        fake_gst_builder = types.ModuleType("axelera.app.gst_builder")

        class FakeSourceType:
            USB = "usb"
            RTSP = "rtsp"
            HLS = "hls"
            FAKE_VIDEO = "fake"
            IMAGE_FILES = "img"
            DATA_SOURCE = "data"
            VIDEO_FILE = "video"

        class FakeSinglePipeInput:
            _global_fps_limit = 15

        fake_config.SourceType = FakeSourceType
        fake_io.SinglePipeInput = FakeSinglePipeInput
        fake_io._parse_livestream_location = lambda loc: (
            "pasan",
            "Test123%23",
            "rtsp://192.168.1.184:554/cam/realmonitor?channel=1&subtype=1",
        )
        fake_io.build_decodebin = lambda gst, allow_hw, stream_idx: "decode_link_0"
        fake_gst_helper._create_element = lambda el: el
        fake_gst_helper._on_pad_added = lambda *a, **kw: None
        fake_gst_builder._OldBuilder = type("_OldBuilder", (), {})

        fake_modules = {
            "axelera": fake_axelera,
            "axelera.app": fake_app,
            "axelera.app.pipe": fake_pipe,
            "axelera.app.pipe.io": fake_io,
            "axelera.app.config": fake_config,
            "axelera.app.pipe.gst_helper": fake_gst_helper,
            "axelera.app.gst_builder": fake_gst_builder,
        }

        recorded = []

        class FakeGst:
            def rtspsrc(self, props):
                recorded.append(("rtspsrc", dict(props)))

            def capsfilter(self, **kwargs):
                recorded.append(("capsfilter", dict(kwargs)))

            def videorate(self, **kwargs):
                recorded.append(("videorate", dict(kwargs)))

            def axinplace(self, **kwargs):
                recorded.append(("axinplace", dict(kwargs)))

        prev_patched = sr._VOYAGER_INPUT_PATCHED
        sr._VOYAGER_INPUT_PATCHED = False
        try:
            with patch.dict(sys.modules, fake_modules):
                sr._patch_voyager_stream_input()
                inp = FakeSinglePipeInput()
                inp._src = SimpleNamespace(
                    type=FakeSourceType.RTSP,
                    location="rtsp://pasan:Test123%23@192.168.1.184:554/cam/realmonitor?channel=1&subtype=1",
                )
                inp._rtsp_latency = 500
                inp._allow_hardware_codec = True
                inp._requested_fps = 15

                fake_io.SinglePipeInput.build_input_gst(inp, FakeGst(), "0")
        finally:
            sr._VOYAGER_INPUT_PATCHED = prev_patched

        # 1. rtspsrc received decoded '#' password (not literal '%23')
        rtsp_calls = [p for name, p in recorded if name == "rtspsrc"]
        self.assertEqual(len(rtsp_calls), 1)
        self.assertEqual(rtsp_calls[0]["user-id"], "pasan")
        self.assertEqual(rtsp_calls[0]["user-pw"], "Test123#")

        # 2. No videorate or rigid video/x-raw capsfilter emitted (prevents GStreamer 1.20
        #    videorate SIGABRT on VFR H.265 and not-negotiated on 10 FPS streams)
        vr_calls = [p for name, p in recorded if name == "videorate"]
        self.assertEqual(vr_calls, [])
        raw_fps_filters = [
            p for name, p in recorded
            if name == "capsfilter" and "video/x-raw" in str(p.get("caps", ""))
        ]
        self.assertEqual(raw_fps_filters, [])

        # 3. decodebin links directly to axinplace and _RTSP_FPS_CAP is configured
        ax_calls = [p for name, p in recorded if name == "axinplace"]
        self.assertEqual(len(ax_calls), 1)
        self.assertEqual(ax_calls[0]["name"], "decode_link_0")
        self.assertEqual(sr._RTSP_FPS_CAP, 15)

        # 4. Verify _make_fps_cap_probe behavior on 10 FPS (pass all) and 30 FPS (drop ~half)
        now = [100.0]
        probe_10fps = sr._make_fps_cap_probe(15, ok_val="OK", drop_val="DROP", clock_fn=lambda: now[0])
        results_10 = []
        for i in range(10):
            now[0] = 100.0 + i * 0.100  # 10 FPS
            results_10.append(probe_10fps(None, None))
        self.assertEqual(results_10.count("OK"), 10)
        self.assertEqual(results_10.count("DROP"), 0)

        probe_30fps = sr._make_fps_cap_probe(15, ok_val="OK", drop_val="DROP", clock_fn=lambda: now[0])
        results_30 = []
        for i in range(30):
            now[0] = 200.0 + i * (1.0 / 30.0)  # 30 FPS
            results_30.append(probe_30fps(None, None))
        self.assertEqual(results_30[0], "OK")  # first frame always passes for preroll
        self.assertEqual(results_30.count("OK"), 15)
        self.assertEqual(results_30.count("DROP"), 15)


if __name__ == "__main__":
    unittest.main()
