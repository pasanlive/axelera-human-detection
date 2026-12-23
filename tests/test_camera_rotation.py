"""
Unit tests for per-camera image rotation (0, 90, 180, 270 degrees clockwise)
across CameraSpec, GStreamer videoflip injection, SimulatedRuntime, Pipeline, and Web API.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from src.pipeline import MultiCameraPipeline
from src.voyager import stream_runtime as sr
from src.voyager.capacity_planner import CameraSpec, normalize_rotation
from src.web.server import WebServer


class TestCameraRotation(unittest.TestCase):

    def test_normalize_rotation_and_videoflip_mapping(self):
        self.assertEqual(normalize_rotation(None), 0)
        self.assertEqual(normalize_rotation(0), 0)
        self.assertEqual(normalize_rotation(90), 90)
        self.assertEqual(normalize_rotation("180"), 180)
        self.assertEqual(normalize_rotation(270), 270)
        self.assertEqual(normalize_rotation(-90), 270)
        self.assertEqual(normalize_rotation(360), 0)

        with self.assertRaises(ValueError):
            normalize_rotation(45)
        with self.assertRaises(ValueError):
            normalize_rotation("sideways")

        self.assertIsNone(sr.rotation_to_videoflip_method(0))
        self.assertEqual(sr.rotation_to_videoflip_method(90), "clockwise")
        self.assertEqual(sr.rotation_to_videoflip_method(180), "rotate-180")
        self.assertEqual(sr.rotation_to_videoflip_method(270), "counterclockwise")

    def test_gst_input_patch_injects_videoflip_for_rotated_camera(self):
        """Verifies patched_build_input_gst inserts videoflip before axinplace when rotation != 0."""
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
        fake_io._parse_livestream_location = lambda loc: ("u", "p", "rtsp://10.0.0.5:554/stream")
        fake_io.build_decodebin = lambda gst, allow_hw, stream_idx: f"dec_{stream_idx}"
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

        url = "rtsp://u:p@10.0.0.5:554/stream"
        prev_patched = sr._VOYAGER_INPUT_PATCHED
        sr._VOYAGER_INPUT_PATCHED = False
        try:
            with patch.dict(sys.modules, fake_modules):
                sr._patch_voyager_stream_input()

                for rot, expected_method in [(0, None), (90, "clockwise"), (180, "rotate-180"), (270, "counterclockwise")]:
                    sr.register_camera_rotation(url, rot)
                    recorded = []

                    class FakeGst:
                        def rtspsrc(self, props):
                            recorded.append(("rtspsrc", dict(props)))

                        def capsfilter(self, **kwargs):
                            recorded.append(("capsfilter", dict(kwargs)))

                        def videoflip(self, **kwargs):
                            recorded.append(("videoflip", dict(kwargs)))

                        def axinplace(self, **kwargs):
                            recorded.append(("axinplace", dict(kwargs)))

                    inp = FakeSinglePipeInput()
                    inp._src = SimpleNamespace(type=FakeSourceType.RTSP, location=url)
                    inp._rtsp_latency = 500
                    inp._allow_hardware_codec = False
                    inp._requested_fps = 15

                    fake_io.SinglePipeInput.build_input_gst(inp, FakeGst(), "0")
                    flips = [p for name, p in recorded if name == "videoflip"]
                    ax = [p for name, p in recorded if name == "axinplace"]

                    if expected_method is None:
                        self.assertEqual(flips, [])
                        self.assertEqual(ax[0]["name"], "dec_0")
                    else:
                        self.assertEqual(len(flips), 1)
                        self.assertEqual(flips[0]["method"], expected_method)
                        self.assertEqual(flips[0]["name"], "dec_0")
                        self.assertEqual(ax[0]["name"], "")
        finally:
            sr._VOYAGER_INPUT_PATCHED = prev_patched
            sr.register_camera_rotation(url, 0)

    def test_simulated_runtime_and_web_api_rotation_persistence(self):
        """Verifies POST /api/cameras/<id>/rotation, config persistence, and SimulatedRuntime frame rotation."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg = {
                "cameras": [
                    {
                        "id": "cam_rot",
                        "name": "Corridor Cam",
                        "enabled": True,
                        "source": "rtsp://example/corridor",
                        "rotation": 0,
                    }
                ],
                "models": {
                    "human_detector": {"enabled": True},
                    "pose_estimator": {"enabled": False},
                    "face_recognizer": {"enabled": False},
                    "license_plate_recognizer": {"enabled": False},
                    "zone_crossing": {"enabled": False},
                },
                "face_db": {"path": str(Path(tmp) / "face.json"), "history_db_path": str(Path(tmp) / "face.db")},
                "plate_db": {"path": str(Path(tmp) / "plate.json")},
                "activity_db": {"path": str(Path(tmp) / "act.db")},
            }
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            pipeline = MultiCameraPipeline(cfg, simulate=True, config_path=str(cfg_path))
            server = WebServer(pipeline, config_path=str(cfg_path))
            try:
                # 1. GET /api/cameras returns rotation=0
                code, body = server.handle_api("GET", "/api/cameras", {}, {})
                self.assertEqual(code, 200)
                self.assertEqual(body["cameras"][0]["rotation"], 0)

                # 2. Invalid angle rejected with 400
                code, body = server.handle_api("POST", "/api/cameras/cam_rot/rotation", {}, {"rotation": 45})
                self.assertEqual(code, 400)
                self.assertFalse(body["success"])

                # 3. Valid 90° rotation persisted to config.yaml and reflected in CameraSpec
                code, body = server.handle_api("POST", "/api/cameras/cam_rot/rotation", {}, {"rotation": 90})
                self.assertEqual(code, 200)
                self.assertEqual(body["rotation"], 90)

                reloaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(reloaded["cameras"][0]["rotation"], 90)
                self.assertEqual(pipeline.camera_specs()[0].rotation, 90)

                # 4. SimulatedRuntime rotates (h, w) -> (w, h) when rotation=90
                fw, fh = pipeline.runtime.frame_size
                pipeline.runtime.cameras = {"cam_rot": CameraSpec(id="cam_rot", name="Corridor", source="rtsp://x", rotation=90)}
                img90 = pipeline.runtime._render("cam_rot", pipeline.runtime._person_boxes("cam_rot", 0.0), 0.0)
                self.assertEqual(img90.shape[:2], (fw, fh))

                # 5. Adding a new camera with rotation=180 works cleanly
                code, body = server.handle_api(
                    "POST",
                    "/api/cameras",
                    {},
                    {"id": "cam_up", "name": "Ceiling Cam", "source": "rtsp://example/ceil", "rotation": 180},
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["camera"]["rotation"], 180)
            finally:
                pipeline.stop()


if __name__ == "__main__":
    unittest.main()
