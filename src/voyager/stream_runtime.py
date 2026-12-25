"""
Inference runtimes.

``VoyagerRuntime`` (production)
    Voyager SDK owns the whole video pipeline (Option A):
    RTSP -> decodebin (RK3588 MPP hardware decode when ``allow_hardware_codec``)
    -> GStreamer preprocessing (letterbox/normalise, OpenCL where available)
    -> INT8 models on the Metis AIPU (all 4 cores) -> C++ decoders/NMS -> OC-SORT.
    Python only receives the decoded metadata. One ``InferenceStream`` hosts one
    pipeline per *feature group* (pose / pose+face / pose+lpr / ...), so cameras
    with face recognition disabled don't pay for it.

``SimulatedRuntime`` (development / CI)
    Produces synthetic frames and results with the same callback contract so the
    dashboard, analytics and tests run on machines without a Metis board. It never
    runs a real model - there is intentionally no CPU inference fallback.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import random
import re as _re
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote as _url_unquote

import numpy as np

from src.voyager.capacity_planner import CameraSpec, CapacityPlan, PipelineGroup
from src.voyager.network_builder import (
    BuildOptions,
    NetworkSpec,
    face_enroll_spec_yaml,
    write_face_enroll_network,
    write_network,
)
from src.voyager.result_parser import FrameAnalysis, parse_frame_result
from src.voyager.rtsp_probe import (
    is_rtsp_source,
    mask_rtsp_url,
    probe_rtsp_sources,
    probe_rtsp_url,
    rtsp_host_port,
)

# on_result(cam_id, analysis, get_image) - get_image() returns a BGR ndarray copy and is
# only valid during the callback (Voyager recycles the underlying buffer afterwards).
ResultCallback = Callable[[str, FrameAnalysis, Callable[[], Optional[np.ndarray]]], None]
# on_event(cam_id | None, kind, message)
EventCallback = Callable[[Optional[str], str, str], None]


def build_options_from_config(vcfg: Dict[str, Any]) -> BuildOptions:
    th = vcfg.get("thresholds", {}) or {}
    tr = vcfg.get("tracker", {}) or {}
    opts = BuildOptions()
    for k in ("person_conf", "person_nms_iou", "face_conf", "plate_conf"):
        if k in th:
            setattr(opts, k, float(th[k]))
    for k in ("max_faces_per_frame", "min_face_px", "max_plates_per_frame"):
        if k in th:
            setattr(opts, k, int(th[k]))
    if "max_age" in tr:
        opts.tracker_max_age = int(tr["max_age"])
    if "min_hits" in tr:
        opts.tracker_min_hits = int(tr["min_hits"])
    if "iou_threshold" in tr:
        opts.tracker_iou = float(tr["iou_threshold"])
    cal = vcfg.get("calibration_dir")
    if cal and os.path.isdir(cal) and any(Path(cal).iterdir()):
        opts.calibration_dir = cal
    opts.model_overrides = dict(vcfg.get("model_overrides", {}) or {})
    return opts
class NetworkNotCompiledError(RuntimeError):
    """Raised when one or more required networks have not been compiled for the Metis AIPU."""

    def __init__(self, networks: Any, build_root: Optional[Path] = None):
        self.networks = list(networks)
        self.build_root = build_root
        cmd = f"python tools/deploy_networks.py {' '.join(f'--network {n}' for n in self.networks)}"
        msg = (
            f"\n\n{'='*70}\n"
            f"[METIS SETUP ERROR] Required network(s) not compiled for Metis AIPU!\n"
            f"Missing: {', '.join(self.networks)}\n"
            f"Expected directory: {build_root or '$AXELERA_FRAMEWORK/build'}\n\n"
            f"Please run the deployment tool on your board (or build host):\n"
            f"  {cmd}\n\n"
            f"To deploy all model combinations + face enrollment in one go:\n"
            f"  python tools/deploy_networks.py --all\n"
            f"{'='*70}\n"
        )
        super().__init__(msg)


class BaseRuntime:
    backend = "none"

    def __init__(self, on_result: ResultCallback, on_event: Optional[EventCallback] = None):
        self.on_result = on_result
        self.on_event = on_event or (lambda cam, kind, msg: None)
        self.plan: Optional[CapacityPlan] = None
        self.cameras: Dict[str, CameraSpec] = {}
        self.camera_fps: Dict[str, float] = {}
        self.camera_state: Dict[str, str] = {}  # cam_id -> "connecting" | "live" | "error"
        self.last_error: Optional[str] = None
        self._fps_window: Dict[str, List[float]] = {}

    @property
    def is_running(self) -> bool:
        raise NotImplementedError

    def apply_plan(self, plan: CapacityPlan, cameras: Dict[str, CameraSpec]) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def metrics(self) -> Dict[str, Any]:
        return {}

    def embed_face_image(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns a FaceNet embedding for the largest face in a still image (or None)."""
        raise NotImplementedError

    def _tick_fps(self, cam_id: str, now: float) -> None:
        w = self._fps_window.setdefault(cam_id, [])
        w.append(now)
        while w and now - w[0] > 2.0:
            w.pop(0)
        self.camera_fps[cam_id] = (len(w) - 1) / (w[-1] - w[0]) if len(w) > 1 and w[-1] > w[0] else 0.0


_VOYAGER_INPUT_PATCHED = False
_CAMERA_TRANSPORTS: dict[str, str] = {}
_CAMERA_ROTATIONS: dict[str, int] = {}

_ROTATION_TO_VIDEOFLIP: dict[int, str] = {
    90: "clockwise",
    180: "rotate-180",
    270: "counterclockwise",
}
_TRACKING_BUILD_ELEMENTS = False
_ACTIVE_BUILD_ELEMENTS: List[Any] = []
_BUILD_ELEMENTS_LOCK = threading.Lock()


def _cleanup_failed_pipeline_elements() -> int:
    """Deterministically stops (Gst.State.NULL) any GStreamer pipelines/elements created
    during a failed create_inference_stream() call.

    Prevents leaked axinferencenet C++ elements from retaining Metis AIPU sub-device
    handles across retries (which otherwise aborts with:
    'axr_device_connect failed : requested num_sub_devices(1) > available (4)').
    """
    with _BUILD_ELEMENTS_LOCK:
        elems = list(_ACTIVE_BUILD_ELEMENTS)
        _ACTIVE_BUILD_ELEMENTS.clear()

    if not elems:
        gc.collect()
        return 0

    cleaned_pipes = 0
    seen_pipes: set[int] = set()
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        for elem in elems:
            try:
                cur = elem
                top_pipe = None
                while cur is not None:
                    if isinstance(cur, Gst.Pipeline):
                        top_pipe = cur
                    cur = cur.get_parent() if hasattr(cur, "get_parent") else None

                if top_pipe is not None and id(top_pipe) not in seen_pipes:
                    seen_pipes.add(id(top_pipe))
                    top_pipe.set_state(Gst.State.NULL)
                    try:
                        top_pipe.get_state(5 * Gst.SECOND)
                    except Exception:
                        pass
                    cleaned_pipes += 1
                elif top_pipe is None and hasattr(elem, "set_state"):
                    elem.set_state(Gst.State.NULL)
            except Exception:
                pass
    except Exception:
        pass
    finally:
        elems.clear()
        gc.collect()

    return cleaned_pipes


def register_camera_transport(url: str, transport: str) -> None:
    """Registers camera-specific RTSP transport preference (auto, tcp, udp)."""
    if url and transport:
        _CAMERA_TRANSPORTS[url] = transport.lower()
        import re
        clean = re.sub(r"://[^@]+@", "://", url)
        _CAMERA_TRANSPORTS[clean] = transport.lower()


def get_camera_transport(url: str) -> str:
    """Returns preferred transport for a given camera stream URL (auto, tcp, udp)."""
    if not url:
        return "auto"
    if url in _CAMERA_TRANSPORTS:
        return _CAMERA_TRANSPORTS[url]
    import re
    clean = re.sub(r"://[^@]+@", "://", url)
    return _CAMERA_TRANSPORTS.get(clean, "auto")


def register_camera_rotation(url: str, rotation: int) -> None:
    """Registers camera-specific image rotation (0, 90, 180, 270 degrees clockwise)."""
    if not url:
        return
    rot = int(rotation or 0) % 360
    if rot not in (0, 90, 180, 270):
        rot = 0
    _CAMERA_ROTATIONS[url] = rot
    import re
    clean = re.sub(r"://[^@]+@", "://", url)
    _CAMERA_ROTATIONS[clean] = rot


def get_camera_rotation(url: str) -> int:
    """Returns configured clockwise rotation (0, 90, 180, 270) for a camera stream URL."""
    if not url:
        return 0
    if url in _CAMERA_ROTATIONS:
        return _CAMERA_ROTATIONS[url]
    import re
    clean = re.sub(r"://[^@]+@", "://", url)
    return _CAMERA_ROTATIONS.get(clean, 0)


def rotation_to_videoflip_method(rotation: int) -> Optional[str]:
    """Maps clockwise degrees (0, 90, 180, 270) to GStreamer videoflip method name."""
    return _ROTATION_TO_VIDEOFLIP.get(int(rotation or 0) % 360)


_RTSP_FPS_CAP: int = 0


def _make_fps_cap_probe(fps_cap: int, ok_val: Any, drop_val: Any, clock_fn: Any = time.monotonic):
    """Returns a GStreamer BUFFER pad probe callback that drops excess frames > fps_cap.

    Replaces GStreamer's `videorate` element for live RTSP streams, avoiding both:
      - `not-negotiated (-4)` when camera FPS < budget_fps with fixed capsfilter, and
      - `gstvideorate.c:714: assertion failed: (GST_BUFFER_DURATION_IS_VALID (outbuf))`
        SIGABRT in GStreamer 1.20.7 on variable-framerate (0/1) H.265 mppvideodec streams.
    The first buffer always passes immediately so GStreamer preroll never stalls.
    """
    min_interval = 0.92 / float(max(1, fps_cap))
    last_ts = [0.0]

    def _probe(pad: Any, info: Any) -> Any:
        now = clock_fn()
        if last_ts[0] > 0.0 and (now - last_ts[0]) < min_interval:
            return drop_val
        last_ts[0] = now
        return ok_val

    return _probe


def resolve_aipu_tuning(
    vcfg: Optional[Dict[str, Any]] = None,
    sdk_ver: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """Resolves SDK-version-aware AIPU & GStreamer tuning defaults for Metis on RK3588.

    - ``double_buffer``: defaults to ``False`` (synchronous single-buffer mode avoids
      GStreamer preroll stalls and frame-1 aborts when paired with ``num_children=1``
      and ``mppvideodec``). Can be opted into explicitly via ``voyager.double_buffer: true``.
    - ``num_children``: defaults to ``1`` on RK3588 to serialize multi-camera submissions.
    - ``queue_max_buffers``: ``3`` when ``double_buffer=True`` (so preroll never deadlocks),
      otherwise ``1`` (leaky downstream queue prevents AIPU backlog).
    - ``use_dmabuf``: defaults to ``False`` (standard host heap transfers).
    - ``disable_opencl``: defaults to ``True`` to avoid Mali GPU unified memory contention.
    """
    cfg = vcfg or {}
    if sdk_ver is None:
        from src.voyager.sdk import detect_sdk_version
        sdk_ver = detect_sdk_version()

    raw_db = cfg.get("double_buffer", "auto")
    if raw_db is None or (isinstance(raw_db, str) and raw_db.strip().lower() == "auto"):
        double_buffer = False
    else:
        double_buffer = bool(raw_db)

    raw_nc = cfg.get("num_children", "auto")
    if raw_nc is None or (isinstance(raw_nc, str) and raw_nc.strip().lower() == "auto"):
        num_children = 1
    else:
        try:
            num_children = max(1, int(raw_nc))
        except (TypeError, ValueError):
            num_children = 1

    use_dmabuf = bool(cfg.get("use_dmabuf", False))
    disable_opencl = bool(cfg.get("disable_opencl", True))
    queue_max_buffers = 3 if double_buffer else 1
    return {
        "sdk_version": sdk_ver,
        "double_buffer": double_buffer,
        "num_children": num_children,
        "queue_max_buffers": queue_max_buffers,
        "use_dmabuf": use_dmabuf,
        "disable_opencl": disable_opencl,
    }


def _has_compiled_model_artifacts(model_dir: Path) -> bool:
    """Returns True if ``model_dir`` contains valid compiled Voyager model artifacts.

    Supports SDK 1.6–1.9 (``manifest.json``, ``*.axmodel``) and SDK 1.10+ AxModel 6.0
    (``execution_plan.json``, ``*.axm``).
    """
    if not model_dir.is_dir():
        return False
    if (model_dir / "execution_plan.json").is_file() or (model_dir / "manifest.json").is_file():
        return True
    return any(model_dir.glob("*.axm")) or any(model_dir.glob("*.axmodel"))


def _patch_voyager_stream_input(vcfg: Optional[Dict[str, Any]] = None) -> None:
    """Monkey-patch Axelera Voyager SDK's SinglePipeInput, gst_builder, and _build_gst_rtsp.

    Resolves critical issues for RTSP cameras on embedded Metis platforms (SDK 1.6–1.10+):
    1. Prevents unthrottled RTSP bursts from overflowing the Metis command queue by
       attaching a lightweight `Gst.PadProbeType.BUFFER` FPS cap probe on each
       `decodebin` src pad when it links to `axinplace` (instead of `gst.videorate`,
       which crashes on VFR H.265 `mppvideodec` buffers and fails caps negotiation on
       low-FPS sub-streams).
    2. Patches `gst_builder.Builder.queue` to set `max-size-buffers: 1, leaky: 2`
       (GST_QUEUE_LEAK_DOWNSTREAM) and `appsink` to `max-buffers: 1, drop: True`.
    3. Configures `axinferencenet` using SDK-version-aware tuning (`resolve_aipu_tuning`):
       on SDK >= 1.10.0, `double_buffer` defaults to True for improved throughput while
       `num_children=1` keeps multi-camera scheduling deterministic on RK3588.
    4. Configures `rtspsrc` for lossless TCP streaming with keep-alives and safe timeouts.
    """
    global _VOYAGER_INPUT_PATCHED
    if _VOYAGER_INPUT_PATCHED:
        return

    tuning = resolve_aipu_tuning(vcfg)
    double_buffer = tuning["double_buffer"]
    num_children = tuning["num_children"]
    queue_max_buffers = tuning["queue_max_buffers"]
    use_dmabuf = tuning["use_dmabuf"]
    disable_opencl = tuning["disable_opencl"]
    sdk_ver = tuning["sdk_version"]
    ver_label = ".".join(str(x) for x in sdk_ver) if sdk_ver else "unknown"
    print(
        f"[VOYAGER SDK] Detected SDK v{ver_label} | tuning: "
        f"double_buffer={double_buffer}, num_children={num_children}, "
        f"queue_max_buffers={queue_max_buffers}, dmabuf={use_dmabuf}, disable_opencl={disable_opencl}"
    )

    # Optimize Voyager runtime environment for embedded Rockchip RK3588 + Metis PCIe:
    if disable_opencl:
        os.environ["AX_DISABLE_OPENCL"] = "1"
        os.environ["AX_OPENCL_PREFERENCE"] = "NONE"
    else:
        os.environ.pop("AX_DISABLE_OPENCL", None)
    os.environ["AXELERA_USE_DOUBLE_BUFFER"] = "1" if double_buffer else "0"
    os.environ["AXELERA_USE_DMABUF"] = "1" if use_dmabuf else "0"
    os.environ["AXELERA_USE_CL_DOUBLE_BUFFER"] = "0"
    os.environ.setdefault("AXELERA_RTSP_PROTOCOL", "auto")
    os.environ.setdefault("AX_WAIT_TIMEOUT_MS", "60000")
    os.environ.setdefault("ZE_COMMAND_QUEUE_TIMEOUT", "60000")
    os.environ.setdefault("AXELERA_CMD_QUEUE_TIMEOUT_MS", "60000")

    try:
        from axelera.app.pipe import io
        from axelera.app import config as ax_config
        from axelera.app.pipe import gst_helper
        from axelera.app import gst_builder
    except ImportError:
        return

    # Patch gst_builder._OldBuilder.queue / Builder.queue so any queue defaults to max-size-buffers=1, leaky=downstream
    try:
        target_cls = getattr(gst_builder, "_OldBuilder", None) or getattr(gst_builder, "Builder", None)
        _orig_builder_queue = getattr(target_cls, "queue", None) if target_cls is not None else None
        if _orig_builder_queue is not None:
            def patched_builder_queue(self: Any, props: Any = None, **kwargs: Any) -> None:
                p = dict(props or {})
                p.setdefault("max-size-buffers", queue_max_buffers)
                p.setdefault("max-size-time", 0)
                p.setdefault("max-size-bytes", 0)
                p.setdefault("leaky", 2)
                kwargs.setdefault("max-size-buffers", queue_max_buffers)
                kwargs.setdefault("max-size-time", 0)
                kwargs.setdefault("max-size-bytes", 0)
                kwargs.setdefault("leaky", 2)
                return _orig_builder_queue(self, props=p, **kwargs)

            if hasattr(gst_builder, "_OldBuilder"):
                gst_builder._OldBuilder.queue = patched_builder_queue
            if hasattr(gst_builder, "Builder"):
                gst_builder.Builder.queue = patched_builder_queue
    except Exception as e:
        print(f"[VOYAGER HW] Could not patch gst_builder.queue: {e}")

    # Patch gst_helper._create_element to intercept rtspsrc, decodebin, queue, and axinferencenet
    _orig_create_element = getattr(gst_helper, "_create_element", None)
    if _orig_create_element is not None:
        def patched_create_element(element: dict[str, Any]) -> Any:
            # Strip any accidental "props" key so GStreamer element construction never fails
            element.pop("props", None)
            inst = element.get("instance", "")
            if inst == "axinferencenet":
                element["double_buffer"] = double_buffer
                element["num_children"] = num_children
                element["dmabuf_inputs"] = use_dmabuf
                element["dmabuf_outputs"] = use_dmabuf

            elif inst == "videorate":
                element.pop("props", None)
                element.setdefault("drop-only", True)
                element.setdefault("skip-to-first", True)

            elif inst == "queue":
                # Leaky downstream queue:
                # max-size-buffers=1 (or 3 when double_buffer=True) prevents backlog buildup
                # before Metis AIPU without deadlocking GStreamer preroll.
                element["max-size-buffers"] = queue_max_buffers
                element["max-size-bytes"] = 0
                element["max-size-time"] = 0
                element["leaky"] = 2

            elif inst == "appsink":
                # Ensure appsink never accumulates backpressure or buffers multiple frames
                # before Python ingestion, which could delay Level-Zero completions.
                element["max-buffers"] = 1
                element["drop"] = True
                element["sync"] = False

            elif inst == "rtspsrc":
                element.setdefault("buffer-mode", 1)
                element.setdefault("ntp-sync", False)
                element.setdefault("drop-on-latency", False)
                element.setdefault("do-rtsp-keep-alive", True)
                element.setdefault("tcp-timeout", 30000000)
                element.setdefault("latency", 500)

            elem = _orig_create_element(element)

            if _TRACKING_BUILD_ELEMENTS and inst in ("axinferencenet", "rtspsrc", "appsink"):
                with _BUILD_ELEMENTS_LOCK:
                    _ACTIVE_BUILD_ELEMENTS.append(elem)

            if inst == "axinferencenet":
                for prop_name, prop_val in [
                    ("double_buffer", double_buffer),
                    ("num_children", num_children),
                    ("dmabuf_inputs", use_dmabuf),
                    ("dmabuf_outputs", use_dmabuf),
                ]:
                    try:
                        elem.set_property(prop_name, prop_val)
                    except Exception:
                        pass
                db_val = elem.get_property("double_buffer") if hasattr(elem, "get_property") else double_buffer
                nc = elem.get_property("num_children") if hasattr(elem, "get_property") else num_children
                dmabuf_in = elem.get_property("dmabuf_inputs") if hasattr(elem, "get_property") else use_dmabuf
                print(f"[VOYAGER HW] axinferencenet '{element.get('name', '')}' configured: "
                      f"double_buffer={db_val} dmabuf_inputs={dmabuf_in} num_children={nc}")

            elif inst == "appsink":
                for prop_name, prop_val in [
                    ("max-buffers", 1),
                    ("drop", True),
                    ("sync", False),
                ]:
                    try:
                        elem.set_property(prop_name, prop_val)
                    except Exception:
                        pass

            elif inst == "rtspsrc":
                # Critical RTSP stability parameters for continuous IP camera streaming:
                # 1. buffer-mode=1 ("slave"): Slaves receiver to sender clock without watermark stalling.
                # 2. ntp-sync=False: Prevents RTP timestamp warping against wall clock.
                # 3. do-rtsp-keep-alive=True: Periodically sends keep-alives to prevent camera session timeout.
                # 4. tcp-timeout=30000000: 30s timeout prevents false reconnect loops during camera GOP intervals.
                # 5. drop-on-latency=False: Over TCP, never discard RTP packets; dropping packets corrupts H.265 GOP reference frames (POC errors).
                # 6. protocols=4 (GST_RTSP_LOWER_TRANS_TCP): Force interleaved TCP to eliminate UDP packet loss/firewalls.
                for prop_name, prop_val in [
                    ("buffer-mode", 1),
                    ("ntp-sync", False),
                    ("do-rtsp-keep-alive", True),
                    ("tcp-timeout", 30000000),
                    ("timeout", 15000000),
                    ("retry", 20),
                    ("drop-on-latency", False),
                    ("latency", 500),
                ]:
                    try:
                        elem.set_property(prop_name, prop_val)
                    except Exception:
                        pass

                # Configure protocols on rtspsrc:
                # 4 = TCP only, 1 = UDP only, 5 = TCP with UDP fallback (GST_RTSP_LOWER_TRANS_TCP | GST_RTSP_LOWER_TRANS_UDP)
                # Defaulting to 4 (TCP) ensures multi-stream NVRs (Dahua, Hikvision, Uniview) and
                # IP cameras do not exhaust UDP port pairs or drop SDP negotiation during pipeline preroll.
                loc = element.get("location", "")
                cam_transport = get_camera_transport(loc)
                if cam_transport == "udp":
                    desired_proto = 1
                elif cam_transport == "tcp":
                    desired_proto = 4
                else:
                    raw_proto = element.get("protocols")
                    if raw_proto in (1, "udp"):
                        desired_proto = 1
                    elif raw_proto in (4, "tcp"):
                        desired_proto = 4
                    else:
                        env_proto = (os.environ.get("AXELERA_RTSP_PROTOCOL") or "tcp").lower()
                        if env_proto == "udp":
                            desired_proto = 1
                        elif env_proto == "tcp":
                            desired_proto = 4
                        else:
                            # NVR channels (/cam/realmonitor, channel=) or multi-camera setups
                            # require interleaved TCP (4) to prevent UDP port exhaustion.
                            if "/cam/realmonitor" in loc or "channel=" in loc or "Streaming/Channels" in loc:
                                desired_proto = 4
                            else:
                                desired_proto = 4  # Default to TCP for reliability

                proto_options = [desired_proto]
                if desired_proto == 5:
                    proto_options.extend([7, "tcp+udp", "all"])
                elif desired_proto == 1:
                    proto_options.append("udp")
                elif desired_proto == 4:
                    proto_options.extend([4, "tcp"])

                for p_val in proto_options:
                    try:
                        elem.set_property("protocols", p_val)
                        print(f"[RTSP PROTOCOL] rtspsrc '{elem.get_name()}' configured transport: {elem.get_property('protocols')}")
                        break
                    except Exception:
                        pass

                def _on_rtspsrc_new_manager(rtspsrc_elem: Any, manager: Any) -> None:
                    def _on_element_added(bin_elem: Any, child: Any) -> None:
                        c_factory = child.get_factory() if hasattr(child, "get_factory") else None
                        c_name = c_factory.get_name() if c_factory else (child.get_name() if hasattr(child, "get_name") else "")
                        elem_name = child.get_name() if hasattr(child, "get_name") else ""
                        if "jitterbuffer" in c_name or "rtpjitterbuffer" in elem_name:
                            # Mode 1 (GST_RTP_JITTER_BUFFER_MODE_SLAVE) syncs to sender clock without watermark stalling
                            for p_name, p_val in [
                                ("mode", 1),
                                ("do-lost", False),
                                ("drop-on-latency", False),
                            ]:
                                try:
                                    child.set_property(p_name, p_val)
                                except Exception:
                                    pass
                            try:
                                print(f"[VOYAGER HW] rtpjitterbuffer configured: mode={child.get_property('mode')} "
                                      f"drop-on-latency={child.get_property('drop-on-latency')}")
                            except Exception:
                                pass

                    try:
                        manager.connect("element-added", _on_element_added)
                        if hasattr(manager, "iterate_elements"):
                            try:
                                import gi
                                from gi.repository import Gst
                                it = manager.iterate_elements()
                                while True:
                                    ok, child = it.next()
                                    if ok != Gst.IteratorResult.OK:
                                        break
                                    _on_element_added(manager, child)
                            except Exception:
                                pass
                    except Exception as e:
                        print(f"[VOYAGER HW] Failed to hook rtpmanager: {e}")

                try:
                    elem.connect("new-manager", _on_rtspsrc_new_manager)
                except Exception as e:
                    print(f"[VOYAGER HW] Failed to hook rtspsrc new-manager: {e}")

                def _on_rtspsrc_pad_added(src_elem: Any, new_pad: Any) -> None:
                    pad_name = new_pad.get_name() if new_pad else ""
                    caps = new_pad.get_current_caps() or new_pad.query_caps()
                    caps_str = caps.to_string() if caps else ""
                    is_video = "media=(string)video" in caps_str or "video/" in caps_str
                    # If this pad is not video (e.g. media=audio, application/x-rtp with audio, or secondary track 1):
                    if not is_video and ("audio" in caps_str or "application/x-rtp" in caps_str or "_1_" in pad_name):
                        try:
                            import gi
                            from gi.repository import Gst
                            pipe = src_elem.get_parent()
                            while pipe and not isinstance(pipe, Gst.Pipeline):
                                pipe = pipe.get_parent()
                            if pipe and isinstance(pipe, Gst.Pipeline):
                                fsink = Gst.ElementFactory.make("fakesink", None)
                                if fsink:
                                    fsink.set_property("sync", False)
                                    fsink.set_property("async", False)
                                    pipe.add(fsink)
                                    fsink.sync_state_with_parent()
                                    fsink_pad = fsink.get_static_pad("sink")
                                    if fsink_pad and not fsink_pad.is_linked():
                                        res = new_pad.link(fsink_pad)
                                        print(f"[RTSP PAD LINK] Diverted secondary pad {src_elem.get_name()}.{pad_name} ({caps_str[:50]}) to fakesink (result={res})")
                        except Exception as e:
                            print(f"[RTSP PAD LINK] Failed to divert secondary pad: {e}")

                try:
                    elem.connect("pad-added", _on_rtspsrc_pad_added)
                except Exception as e:
                    print(f"[VOYAGER HW] Could not connect rtspsrc pad-added: {e}")

                # Note: Do NOT hook 'select-stream' to reject audio/secondary tracks.
                # Dahua/Hikvision/EZVIZ NVRs and cameras can stall on aggregate PLAY if offered
                # SDP tracks are excluded from RTSP SETUP. Extra tracks (audio, metadata, or
                # secondary streams) are cleanly absorbed by patched_on_pad_added into fakesink(async=False).

            elif inst == "queue":
                # Leaky downstream queue: allows at most 1 buffer between decoder and AIPU.
                # If a catch-up burst arrives from the network/decoder or latency temporarily spikes,
                # older decoded frames are dropped gracefully upstream without corrupting video or
                # overwhelming Metis command queues (-1402) or triggering wait kernel timeouts (-1301).
                for prop_name, prop_val in [
                    ("max-size-buffers", queue_max_buffers),
                    ("max-size-bytes", 0),
                    ("max-size-time", 0),
                ]:
                    try:
                        elem.set_property(prop_name, prop_val)
                    except Exception:
                        pass
                try:
                    import gi
                    from gi.repository import Gst
                    elem.set_property("leaky", Gst.QueueLeaky.DOWNSTREAM)
                except Exception:
                    for l_val in (2, "downstream"):
                        try:
                            elem.set_property("leaky", l_val)
                            break
                        except Exception:
                            pass
                try:
                    print(f"[VOYAGER HW] queue '{elem.get_name()}' configured: "
                          f"max-size-buffers={elem.get_property('max-size-buffers')} leaky={elem.get_property('leaky')}")
                except Exception:
                    pass

            elif inst.startswith("avdec_"):
                # Multi-threaded software decoding across Cortex-A76 performance cores:
                # Accelerates 2.5K (2304x1296) H.265 decoding so the CPU never falls behind camera rate.
                for prop_name, prop_val in [
                    ("max-threads", 4),
                ]:
                    try:
                        elem.set_property(prop_name, prop_val)
                    except Exception:
                        pass

            elif inst == "decodebin":
                force_sw = str(element.get('force-sw-decoders', False)).lower() == 'true'

                def _prefer_software_decoder(bin_elem: Any, pad: Any, caps: Any, factories: Any) -> Any:
                    if not factories:
                        return factories
                    sw_decoders = []
                    hw_decoders = []
                    for factory in factories:
                        fname = factory.get_name()
                        if fname.startswith("avdec_") or fname.startswith("openh264") or "sw" in fname:
                            sw_decoders.append(factory)
                        elif fname.startswith("mpp") or fname.startswith("rga"):
                            hw_decoders.append(factory)
                        else:
                            sw_decoders.append(factory)
                    caps_str = caps.to_string() if caps else ""
                    sorted_factories = (sw_decoders + hw_decoders) if force_sw else (hw_decoders + sw_decoders)
                    order = [f.get_name() for f in sorted_factories]
                    print(f"[DECODEBIN AUTOPLUG] caps='{caps_str}' force_sw={force_sw} -> candidate decoders: {order}")
                    return sorted_factories

                try:
                    elem.connect("autoplug-sort", _prefer_software_decoder)
                except Exception:
                    pass
            return elem

        gst_helper._create_element = patched_create_element

    # Patch gst_helper._on_pad_added so any unhandled secondary pads sink safely to fakesink
    _orig_on_pad_added = getattr(gst_helper, "_on_pad_added", None)
    if _orig_on_pad_added is not None:
        def patched_on_pad_added(element: Any, newPad: Any, sinkPad: Any, prop: Any, key: Any) -> None:
            if newPad and newPad.is_linked():
                # Pad is already linked (e.g. secondary audio pad diverted to fakesink)
                return
            elem_name = element.get_name() if element else ""
            pad_name = newPad.get_name() if newPad else ""
            sink_name = sinkPad.get_name() if sinkPad else ""
            sink_linked = sinkPad.is_linked() if sinkPad else False
            if sink_linked and not newPad.is_linked():
                # Secondary pad arrived while primary video sink pad is already linked:
                # Divert immediately to fakesink with sync=False and async=False.
                # async=False is MANDATORY: without it, fakesink defaults to async=True and blocks
                # pipeline preroll indefinitely waiting for non-existent or delayed audio buffers.
                try:
                    import gi
                    gi.require_version("Gst", "1.0")
                    from gi.repository import Gst
                    pipeline = element.get_parent()
                    while pipeline and not isinstance(pipeline, Gst.Pipeline):
                        pipeline = pipeline.get_parent()
                    if pipeline and isinstance(pipeline, Gst.Pipeline):
                        fakesink = Gst.ElementFactory.make("fakesink", None)
                        if fakesink:
                            fakesink.set_property("sync", False)
                            fakesink.set_property("async", False)
                            pipeline.add(fakesink)
                            fakesink.sync_state_with_parent()
                            fsink_pad = fakesink.get_static_pad("sink")
                            if fsink_pad and not fsink_pad.is_linked():
                                ret = newPad.link(fsink_pad)
                                print(f"[GST PAD LINK] Diverted secondary pad {elem_name}.{pad_name} to fakesink (result={ret})")
                                return
                except Exception as e:
                    print(f"[GST PAD LINK] Failed to divert {elem_name}.{pad_name} to fakesink: {e}")
            ret = _orig_on_pad_added(element, newPad, sinkPad, prop, key)
            linked = sinkPad.is_linked() if sinkPad else False
            print(f"[GST PAD LINK] {elem_name}.{pad_name} -> {sink_name} (linked={linked})")
            if linked and elem_name.startswith("decodebin") and _RTSP_FPS_CAP > 0:
                try:
                    import gi
                    gi.require_version("Gst", "1.0")
                    from gi.repository import Gst
                    probe_cb = _make_fps_cap_probe(
                        _RTSP_FPS_CAP,
                        ok_val=Gst.PadProbeReturn.OK,
                        drop_val=Gst.PadProbeReturn.DROP,
                    )
                    newPad.add_probe(Gst.PadProbeType.BUFFER, probe_cb)
                    print(f"[GST FPS CAP] {elem_name}.{pad_name} capped at <= {_RTSP_FPS_CAP} fps (buffer pad probe)")
                except Exception as e:
                    print(f"[GST FPS CAP] Failed to attach FPS probe on {elem_name}.{pad_name}: {e}")
            return ret

        gst_helper._on_pad_added = patched_on_pad_added

    def patched_build_gst_rtsp(gst: Any, location: str, stream_idx: str, latency: int = 500):
        username, password, loc = io._parse_livestream_location(location)
        username = _url_unquote(str(username)) if username else ""
        password = _url_unquote(str(password)) if password else ""
        rtsp_props = {
            'location': f"{loc}",
            'user-id': f"{username}",
            'user-pw': f"{password}",
            'latency': max(latency, 500),
            'drop-on-latency': False,
            'do-rtsp-keep-alive': True,
            'tcp-timeout': 30000000,
            'timeout': 15000000,
            'retry': 20,
            'buffer-mode': 1,
            'ntp-sync': False,
            'connections': {'stream_%u': f'rtspcapsfilter{stream_idx}.sink'},
        }
        cam_transport = get_camera_transport(location)
        if cam_transport == "udp":
            rtsp_props['protocols'] = 1
        elif cam_transport == "tcp":
            rtsp_props['protocols'] = 4
        else:
            env_proto = (os.environ.get("AXELERA_RTSP_PROTOCOL") or "tcp").lower()
            if env_proto == "udp":
                rtsp_props['protocols'] = 1
            elif env_proto == "tcp":
                rtsp_props['protocols'] = 4
            else:
                if "/cam/realmonitor" in loc or "channel=" in loc or "Streaming/Channels" in loc:
                    rtsp_props['protocols'] = 4
                else:
                    rtsp_props['protocols'] = 4

        gst.rtspsrc(rtsp_props)
        gst.capsfilter(caps='application/x-rtp,media=video', name=f'rtspcapsfilter{stream_idx}')

    def patched_build_input_gst(self: Any, gst: Any, stream_idx: str):
        requires_decodebin = False
        fps_limit = ''

        target_fps = int(
            getattr(self, "_requested_fps", 0)
            or getattr(self, "_specified_frame_rate", 0)
            or getattr(io.SinglePipeInput, "_global_fps_limit", 25)
            or 25
        )

        if self._src.type == ax_config.SourceType.USB:
            requires_decodebin = io._build_gst_usb(gst, self._src)
            fps_limit = f';fps_limit:{target_fps}' if target_fps else ''
        elif self._src.type == ax_config.SourceType.RTSP:
            io._build_gst_rtsp(gst, self._src.location, stream_idx, latency=self._rtsp_latency)
            requires_decodebin = True
            # Live RTSP streams must NOT sleep the GStreamer streaming thread in axinplace.
            # The camera clock dictates arrival rate; sleeping creates socket backlog and latency bursts.
            fps_limit = ''
        elif self._src.type == ax_config.SourceType.HLS:
            gst.playbin(uri=self._src.location)
            fps_limit = f';fps_limit:{target_fps}' if target_fps else ''
        elif self._src.type == ax_config.SourceType.FAKE_VIDEO:
            gst.videotestsrc(is_live=True, pattern=0)
            dims = f"width={self._src.width},height={self._src.height}"
            gst.capsfilter(caps=f'video/x-raw,{dims},format=NV12,framerate={self._src.fps or target_fps}/1')
            requires_decodebin = True
        elif self._src.type in (ax_config.SourceType.IMAGE_FILES, ax_config.SourceType.DATA_SOURCE):
            io._build_data_loader(gst, stream_idx)
            gst.images = [os.path.relpath(str(i), os.getcwd()) for i in self._src.images]
            fps_limit = f';fps_limit:{target_fps}' if target_fps else ''
        elif self._src.type == ax_config.SourceType.VIDEO_FILE:
            gst.filesrc(location=self._src.location)
            requires_decodebin = True
            fps_limit = f';fps_limit:{target_fps}' if target_fps else ''
        else:
            raise NotImplementedError(f"{self._src.type} format not supported in gst pipe")

        decodebin_link = ''
        if requires_decodebin:
            decodebin_link = io.build_decodebin(gst, self._allow_hardware_codec, stream_idx)

        # Cap maximum camera FPS on RTSP streams using a GStreamer BUFFER pad probe attached
        # in patched_on_pad_added when decodebin links to axinplace (instead of gst.videorate).
        # Avoids GStreamer 1.20.7 videorate SIGABRT on VFR (0/1) H.265 mppvideodec buffers
        # and avoids capsfilter not-negotiated (-4) on lower-FPS (e.g. 10 FPS) NVR streams.
        if self._src.type == ax_config.SourceType.RTSP:
            global _RTSP_FPS_CAP
            _RTSP_FPS_CAP = max(0, int(target_fps))

        # Apply per-camera image rotation BEFORE axinplace / axinferencenet so all Metis
        # AI models (pose, face, ANPR) and previews receive upright frames automatically.
        src_loc = getattr(self._src, "location", "") or ""
        cam_rot = get_camera_rotation(str(src_loc))
        flip_method = rotation_to_videoflip_method(cam_rot)
        if flip_method and hasattr(gst, "videoflip"):
            if decodebin_link:
                gst.videoflip(name=decodebin_link, method=flip_method)
                decodebin_link = ''
            else:
                gst.videoflip(method=flip_method)
            print(f"[GST ROTATION] stream {stream_idx}: applying videoflip method={flip_method} ({cam_rot}°)")

        gst.axinplace(
            name=decodebin_link,
            lib='libinplace_addstreamid.so',
            mode='meta',
            options=f'stream_id:{stream_idx or 0}{fps_limit}',
        )

    io._build_gst_rtsp = patched_build_gst_rtsp
    io.SinglePipeInput.build_input_gst = patched_build_input_gst

    _VOYAGER_INPUT_PATCHED = True


# ═════════════════════════════════════════════════════════════════════════════
# Production runtime
# ═════════════════════════════════════════════════════════════════════════════

class VoyagerRuntime(BaseRuntime):
    backend = "axelera_voyager"

    def __init__(self, vcfg: Dict[str, Any], on_result: ResultCallback,
                 on_event: Optional[EventCallback] = None):
        super().__init__(on_result, on_event)
        from src.voyager.sdk import sdk_modules

        self.sdk = sdk_modules()
        if vcfg.get("patch_voyager_input", True):
            _patch_voyager_stream_input(vcfg)
        self.vcfg = vcfg
        from src.voyager.sdk import resolve_networks_dir

        self.networks_dir = resolve_networks_dir(vcfg.get("networks_dir"), vcfg.get("sdk_path"))
        build_root = vcfg.get("build_root")
        self.build_root = Path(build_root).expanduser().resolve() if build_root else None
        self.rtsp_latency = int(vcfg.get("rtsp_latency_ms", 500))
        # Must match deploy.py (which has no low-latency flag): in SDK 1.6.0 low_latency=True
        # forces 1-core builds (build/<net>/<model>/1/), so a mismatch triggers a full
        # recompile inside create_inference_stream at startup / on every tier change.
        self.low_latency = bool(vcfg.get("low_latency", False))
        self.allow_hw_codec = bool(vcfg.get("hardware_decode", True))
        self.aipu_cores = int(vcfg.get("aipu_cores", 4))
        self.reconnect_s = float(vcfg.get("reconnect_interval_s", 5.0))
        self.disable_tracers = bool(vcfg.get("disable_tracers", False))
        self.rtsp_preflight_probe = bool(vcfg.get("rtsp_preflight_probe", True))
        self.rtsp_probe_timeout_s = float(vcfg.get("rtsp_probe_timeout_s", 4.0))
        # Default False: Voyager SDK 1.6.0 requires passing all active sources to
        # create_inference_stream() at initialization so multi-stream GStreamer inputs
        # and stream_id routing are built for every camera (dynamic add_source on a
        # 1-source SinglePipeInput pipeline leaves additional channels unrendered).
        self.stagger_nvr_sources = bool(vcfg.get("stagger_nvr_sources", False))
        self.nvr_stagger_delay_s = float(vcfg.get("nvr_stagger_delay_s", 0.75))
        self.build_opts = build_options_from_config(vcfg)
        rtsp_proto = str(vcfg.get("rtsp_transport", "tcp")).lower()
        os.environ["AXELERA_RTSP_PROTOCOL"] = rtsp_proto
        clock = vcfg.get("aipu_clock_mhz")
        mvm = vcfg.get("mvm_utilization")
        if clock or mvm is not None:
            cfg_str = f"{clock or ''},{mvm or ''}" if mvm is not None else str(clock or '')
            os.environ["AXELERA_CONFIGURE_BOARD"] = cfg_str
            print(f"[VOYAGER HW] Metis board configuration active: AXELERA_CONFIGURE_BOARD={cfg_str}")
        else:
            os.environ.pop("AXELERA_CONFIGURE_BOARD", None)

        from src.utils.hw_diag import get_watchdog
        self.watchdog = get_watchdog()
        self.watchdog.start()

        self._lock = threading.RLock()
        self._stream = None
        self._thread: Optional[threading.Thread] = None
        self._pipes: Dict[str, Any] = {}  # network name -> PipeManager
        self._sid_to_cam: Dict[int, str] = {}
        self._cam_to_sid: Dict[str, int] = {}
        self._reconnecting: set = set()
        self._stopping = False
        self._tiling_disabled = False

    @staticmethod
    def _strip_tiling(plan: CapacityPlan) -> None:
        for g in plan.groups:
            g.sources = [s.split("]:", 1)[1] if s.startswith("tile[") else s for s in g.sources]

    # ── network files ───────────────────────────────────────────────────────
    def resolved_build_root(self) -> Optional[Path]:
        if self.build_root:
            return self.build_root
        from src.voyager.sdk import framework_path

        fw = framework_path(self.vcfg.get("sdk_path"))
        return Path(fw) / "build" if fw else None

    def missing_models(self, spec: NetworkSpec, yaml_path: Optional[Path] = None) -> List[str]:
        """Models of ``spec`` whose compiled artifacts are missing from ``build_root``.

        Accepts both legacy SDK 1.6–1.9 (``manifest.json``) and SDK 1.10+ AxModel 6.0
        (``execution_plan.json`` or ``*.axm``).
        """
        if spec.name == "yolov5m-v7-coco-tracker" or getattr(spec, "pose_model", "") == "yolov5m-v7-coco-tracker":
            return []
        build_root = self.resolved_build_root()
        if build_root is None:
            return []
        net_dir = build_root / spec.name
        yaml_path = yaml_path or (self.networks_dir / f"{spec.name}.yaml")
        try:
            import yaml as _yaml

            models = (_yaml.safe_load(Path(yaml_path).read_text()) or {}).get("models", {}) or {}
        except Exception:
            return [] if net_dir.exists() else [spec.name]
        missing = []
        for name, mdef in models.items():
            if str(mdef.get("model_type", "")).upper() == "CLASSICAL_CV":
                continue
            extra = mdef.get("extra_kwargs", {}) or {}
            cores = int(extra.get("aipu_cores", self.aipu_cores))
            max_comp = int(extra.get("max_compiler_cores", 1))
            deploy_cores = 1 if self.low_latency else min(cores, max_comp)
            core_dir = net_dir / name / str(deploy_cores)
            flat_dir = net_dir / name
            if not (_has_compiled_model_artifacts(core_dir) or _has_compiled_model_artifacts(flat_dir)):
                missing.append(f"{name}/{deploy_cores}")
        return missing

    def is_compiled(self, spec: NetworkSpec) -> bool:
        return not self.missing_models(spec)

    def network_yaml(self, spec: NetworkSpec) -> str:
        if spec.name == "yolov5m-v7-coco-tracker" or getattr(spec, "pose_model", "") == "yolov5m-v7-coco-tracker":
            return "yolov5m-v7-coco-tracker"
        path = self.networks_dir / f"{spec.name}.yaml"
        # Always write / refresh the YAML specification so changes in core allocation
        # or model layout are immediately active without manual deletion of stale YAML files.
        write_network(spec, self.networks_dir, self.build_opts)
        missing = self.missing_models(spec, path)
        if missing:
            self.on_event(None, "error", f"{spec.name}: missing compiled models {missing}")
            raise NetworkNotCompiledError([spec.name], self.resolved_build_root())
        return str(path)

    # ── lifecycle ───────────────────────────────────────────────────────────
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def apply_plan(self, plan: CapacityPlan, cameras: Dict[str, CameraSpec]) -> None:
        with self._lock:
            old_rotations = {cid: getattr(spec, "rotation", 0) for cid, spec in self.cameras.items()}
            for cid, spec in cameras.items():
                rot = int(getattr(spec, "rotation", 0) or 0)
                if hasattr(spec, "source"):
                    register_camera_transport(spec.source, getattr(spec, "transport", "auto"))
                    register_camera_rotation(spec.source, rot)
                if getattr(spec, "source_sub", None):
                    register_camera_transport(spec.source_sub, getattr(spec, "transport", "auto"))
                    register_camera_rotation(spec.source_sub, rot)
            new_rotations = {cid: int(getattr(spec, "rotation", 0) or 0) for cid, spec in cameras.items()}
            rotations_changed = (old_rotations != new_rotations)
            if self._tiling_disabled:
                self._strip_tiling(plan)
            old = self.plan
            self.cameras = dict(cameras)
            if self._stream is not None and old is not None and self.is_running \
                    and not rotations_changed \
                    and old.structural_key() == plan.structural_key():
                try:
                    self._apply_incremental(old, plan)
                    self.plan = plan
                    return
                except Exception as e:
                    self.on_event(None, "warning", f"Incremental update failed ({e}); rebuilding stream")
            self._rebuild(plan)

    def _pipeline_kwargs(self, plan: CapacityPlan) -> Dict[str, Any]:
        # For live IP/RTSP streams, specified_frame_rate must default to 0 (matching input frame rate).
        # When set to a positive integer, GStreamer's videorate duplicates frames during network jitter
        # or preroll. Because duplicated GstBuffers share metadata, re-entering libinplace_addstreamid.so
        # throws "inplace_addstreamid: meta_key already exists" and crashes the process.
        fps = int(self.vcfg.get("specified_frame_rate", 0))
        return dict(
            pipe_type="gst",
            aipu_cores=self.aipu_cores,
            specified_frame_rate=fps,
            low_latency=self.low_latency,
            rtsp_latency=self.rtsp_latency,
        )

    @staticmethod
    def _split_nvr_stagger_batch(
        cam_src_pairs: List[Tuple[str, str]],
        stagger_enabled: bool = True,
    ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        """Splits (cam_id, source_url) into an initial batch and a staggered NVR batch.

        When multiple cameras share the same RTSP host:port (e.g. a 4-channel Dahua/Hikvision NVR),
        only the first channel per host:port is included in the initial create_inference_stream()
        call. The remaining channels on that NVR are attached sequentially via stream.add_source()
        to eliminate simultaneous SDP handshake storms.
        """
        if not stagger_enabled or len(cam_src_pairs) <= 1:
            return list(cam_src_pairs), []

        initial: List[Tuple[str, str]] = []
        staggered: List[Tuple[str, str]] = []
        seen_hosts: set[Tuple[str, int]] = set()

        for cam_id, src in cam_src_pairs:
            hp = rtsp_host_port(src)
            if hp is None:
                initial.append((cam_id, src))
            elif hp not in seen_hosts:
                seen_hosts.add(hp)
                initial.append((cam_id, src))
            else:
                staggered.append((cam_id, src))

        return initial, staggered

    def _interruptible_sleep(self, seconds: float) -> bool:
        """Sleeps up to `seconds`, waking early if self._stopping becomes True.
        Returns True if completed normally, False if interrupted by stop.
        """
        deadline = time.monotonic() + max(0.0, float(seconds))
        while not self._stopping:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return True
            time.sleep(min(0.2, rem))
        return False

    def _attach_staggered_sources(
        self,
        stream: Any,
        stagger_plan: List[Tuple[str, List[Tuple[str, str]]]],
    ) -> None:
        """Attaches additional same-host NVR channels sequentially after initial preroll."""
        def _worker():
            for network, pairs in stagger_plan:
                for cam_id, src in pairs:
                    if not self._interruptible_sleep(self.nvr_stagger_delay_s):
                        return
                    with self._lock:
                        if self._stopping or self._stream is not stream:
                            return
                        pm = self._pipes.get(network)
                        if pm is None:
                            return
                        if cam_id in self._cam_to_sid:
                            continue
                        try:
                            sid = stream.add_source(src, pipeline=pm)
                            self._sid_to_cam[int(sid)] = cam_id
                            self._cam_to_sid[cam_id] = int(sid)
                            self.camera_state[cam_id] = "connecting"
                            self.on_event(cam_id, "info", f"Staggered NVR source attached (sid={sid})")
                        except Exception as e:
                            self.camera_state[cam_id] = "error"
                            self.on_event(
                                cam_id,
                                "warning",
                                f"Staggered add_source failed ({e}); scheduling background reconnect",
                            )
                            self._schedule_reconnect(cam_id)

        threading.Thread(target=_worker, name="nvr-stagger-attach", daemon=True).start()

    def _rebuild(self, plan: CapacityPlan) -> None:
        global _TRACKING_BUILD_ELEMENTS
        self._stop_stream()
        self.plan = plan
        if not plan.groups:
            return
        try:
            from axelera.app.pipe import io
            io.SinglePipeInput._global_fps_limit = plan.fps
        except Exception:
            pass

        sdk = self.sdk
        self._stopping = False
        sys_kwargs: Dict[str, Any] = dict(allow_hardware_codec=self.allow_hw_codec, timeout=0)
        if self.build_root:
            sys_kwargs["build_root"] = self.build_root
        try:
            from axelera.app import config as ax_config
            import inspect

            hc_kwargs: Dict[str, Any] = {
                "vaapi": ax_config.HardwareEnable.disable,
                "opencl": ax_config.HardwareEnable.disable,
                "opengl": ax_config.HardwareEnable.disable,
            }
            # SDK 1.9+ defaults rendering to Vulkan; disable it on headless RK3588
            # if HardwareCaps supports the flag to avoid GPU/ICD probing errors.
            try:
                sig = inspect.signature(ax_config.HardwareCaps)
                if "vulkan" in sig.parameters:
                    hc_kwargs["vulkan"] = ax_config.HardwareEnable.disable
            except Exception:
                pass
            sys_kwargs["hardware_caps"] = ax_config.HardwareCaps(**hc_kwargs)
        except Exception:
            pass
        if self.disable_tracers or getattr(sdk, "inf_tracers", None) is None:
            tracers = []
            print("[VOYAGER HW] Metis tracers disabled (zero background axtrace processes)")
        else:
            tracers = sdk.inf_tracers.create_tracers(
                "end_to_end_fps", "core_temp", "device_fps", "cpu_usage",
                _aipu_cores=self.aipu_cores, pipe_type="gst",
            )

        # ── Step 1: Pre-flight RTSP probe BEFORE allocating Metis AIPU cores ──
        # Never mutate self.plan (self.plan remains the full desired plan so
        # _schedule_reconnect can always look up offline cameras and re-attach them).
        working_groups: List[Tuple[PipelineGroup, List[Tuple[str, str]]]] = []
        offline_cams: List[str] = []

        while not self._stopping:
            working_groups = []
            offline_cams = []
            for g in plan.groups:
                pairs = list(zip(g.camera_ids, g.sources))
                if self.rtsp_preflight_probe and any(is_rtsp_source(s) for _, s in pairs):
                    reachable, unreachable = probe_rtsp_sources(
                        pairs,
                        timeout_s=self.rtsp_probe_timeout_s,
                        same_host_stagger_s=0.35,
                        transient_retries=1,
                    )
                    for cam_id, _, reason in unreachable:
                        self.camera_state[cam_id] = "error"
                        offline_cams.append(cam_id)
                        self.on_event(
                            cam_id,
                            "warning",
                            f"Camera unreachable at startup ({reason}); will reconnect in background",
                        )
                    if reachable:
                        working_groups.append((g, reachable))
                else:
                    if pairs:
                        working_groups.append((g, pairs))

            if working_groups:
                break

            # All cameras are temporarily unreachable (e.g. NVR rebooting / LAN outage).
            # Wait cleanly without crashing the worker or allocating/flashing Metis AIPU.
            self.on_event(
                None,
                "warning",
                f"All RTSP cameras currently unreachable; re-probing in {self.reconnect_s:.1f}s...",
            )
            if not self._interruptible_sleep(self.reconnect_s):
                return

        if self._stopping or not working_groups:
            return

        # Brief settle pause after RTSP pre-flight probing so NVRs close probe sockets
        # cleanly before GStreamer opens its multi-channel RTSP TCP connections.
        if self.rtsp_preflight_probe and any(is_rtsp_source(s) for _, pairs in working_groups for _, s in pairs):
            if not self._interruptible_sleep(0.5):
                return

        # ── Step 2: Split same-host NVR channels into initial + staggered batches ──
        first_group, first_reachable = working_groups[0]
        rest_groups = working_groups[1:]
        is_zoo_tracker = (
            first_group.network == "yolov5m-v7-coco-tracker"
            or getattr(first_group.spec, "pose_model", "") == "yolov5m-v7-coco-tracker"
        )
        initial_pairs, staggered_first = self._split_nvr_stagger_batch(
            first_reachable,
            stagger_enabled=self.stagger_nvr_sources and not is_zoo_tracker,
        )
        if staggered_first:
            print(
                f"[RTSP STAGGER] Multi-channel NVR detected: starting with "
                f"{[c for c, _ in initial_pairs]}, staggering {[c for c, _ in staggered_first]} "
                f"by {self.nvr_stagger_delay_s:.2f}s/channel"
            )

        # ── Step 3: Iterative, leak-free stream build loop (NO recursion inside except) ──
        device_recovery_attempted = False
        rtsp_retries = 0
        max_rtsp_retries = 2
        stream = None
        t0 = time.time()

        while not self._stopping:
            if not initial_pairs:
                if staggered_first:
                    initial_pairs = [staggered_first.pop(0)]
                else:
                    raise RuntimeError("No reachable camera sources available to start Voyager stream")

            init_cam_ids = [c for c, _ in initial_pairs]
            init_sources = [s for _, s in initial_pairs]
            shown = [mask_rtsp_url(s) for s in init_sources]
            rate_str = (
                f"fps={self.vcfg['specified_frame_rate']}"
                if self.vcfg.get("specified_frame_rate", 0)
                else f"budget_fps={plan.fps} (camera-rate)"
            )
            self.on_event(
                None,
                "info",
                f"Building Voyager stream: network={first_group.network} sources={shown} "
                f"hw_decode={self.allow_hw_codec} {rate_str} cores={self.aipu_cores}",
            )

            t0 = time.time()
            err_str: Optional[str] = None
            is_not_compiled = False
            not_compiled_exc: Optional[BaseException] = None

            with _BUILD_ELEMENTS_LOCK:
                _ACTIVE_BUILD_ELEMENTS.clear()
            _TRACKING_BUILD_ELEMENTS = True
            try:
                if is_zoo_tracker:
                    log_level = 20
                    if hasattr(sdk, "logging_utils") and sdk.logging_utils is not None:
                        log_level = getattr(sdk.logging_utils, "INFO", 20)
                    stream = sdk.create_inference_stream(
                        network="yolov5m-v7-coco-tracker",
                        sources=list(init_sources),
                        pipe_type="gst",
                        log_level=log_level,
                    )
                else:
                    stream = sdk.create_inference_stream(
                        network=self.network_yaml(first_group.spec),
                        sources=list(init_sources),
                        tracers=tracers,
                        **sys_kwargs,
                        **self._pipeline_kwargs(plan),
                    )
            except NetworkNotCompiledError as e:
                is_not_compiled = True
                not_compiled_exc = e
                err_str = str(e)
            except Exception as e:
                err_str = str(e)
            finally:
                _TRACKING_BUILD_ELEMENTS = False

            if err_str is None:
                # Build succeeded: clear build tracking list without stopping the active pipeline
                with _BUILD_ELEMENTS_LOCK:
                    _ACTIVE_BUILD_ELEMENTS.clear()
                break

            # Failure path — we are OUTSIDE the `except` block so no traceback frames
            # retain references to the failed GstStream / axinferencenet C++ objects.
            cleaned = _cleanup_failed_pipeline_elements()
            if cleaned > 0:
                print(f"[VOYAGER HW] Cleaned up {cleaned} failed GStreamer pipeline(s) & released AIPU handles.")

            if is_not_compiled and not_compiled_exc is not None:
                self.last_error = err_str
                raise not_compiled_exc

            # Case 1: Metis PCIe device not accessible -> recover once
            if ("No devices found" in err_str or "device count mismatch" in err_str) and not device_recovery_attempted:
                device_recovery_attempted = True
                self.on_event(None, "warning", f"Metis device not accessible ({err_str}). Performing automated PCIe bus recovery...")
                try:
                    from src.utils.hw_diag import get_watchdog
                    get_watchdog().ensure_device_ready(force=True)
                    if not self._interruptible_sleep(1.0):
                        return
                    self.on_event(None, "info", "Retrying Voyager stream creation after PCIe recovery...")
                    continue
                except Exception as rec_err:
                    self.on_event(None, "error", f"PCIe recovery failed: {rec_err}")

            # Case 2: Tiling failure -> strip tiling and retry
            if any(s.startswith("tile[") for s in init_sources):
                self.on_event(None, "warning", f"Tiled pipeline failed to build ({err_str}); retrying without tiling")
                self._tiling_disabled = True
                self._strip_tiling(plan)
                initial_pairs = [(c, s.split("]:", 1)[1] if s.startswith("tile[") else s) for c, s in initial_pairs]
                staggered_first = [(c, s.split("]:", 1)[1] if s.startswith("tile[") else s) for c, s in staggered_first]
                if not self._interruptible_sleep(0.5):
                    return
                continue

            # Case 3: Transient RTSP preroll error -> retry all channels once, then isolate failing channel
            if any(k in err_str for k in ("Could not open resource", "gst_rtspsrc_retrieve_sdp", "Failed to connect", "unlinked source")):
                if rtsp_retries < 1:
                    rtsp_retries += 1
                    self.on_event(
                        None,
                        "warning",
                        f"RTSP preroll busy ({err_str[:90]}...). Retrying all {len(initial_pairs)} channel(s) cleanly in 2.0s...",
                    )
                    if not self._interruptible_sleep(2.0):
                        return
                    continue

                failed_idx = None
                m = _re.search(r"rtspsrc(\d+)", err_str)
                if m:
                    failed_idx = int(m.group(1))
                elif "location:" in err_str:
                    for idx, s in enumerate(init_sources):
                        s_clean = _re.sub(r"://[^@]+@", "://", s)
                        if s_clean in err_str:
                            failed_idx = idx
                            break

                # If the same channel still fails after a clean retry, isolate ONLY that channel
                # so all remaining healthy channels run together in the multi-camera pipeline.
                if failed_idx is not None and failed_idx < len(initial_pairs) and (len(initial_pairs) > 1 or staggered_first):
                    failed_cam, _ = initial_pairs.pop(failed_idx)
                    self.camera_state[failed_cam] = "error"
                    if failed_cam not in offline_cams:
                        offline_cams.append(failed_cam)
                    self.on_event(
                        failed_cam,
                        "warning",
                        f"Camera failed GStreamer preroll after retry; isolating to background reconnect: {err_str[:90]}",
                    )
                    if not initial_pairs and staggered_first:
                        initial_pairs.append(staggered_first.pop(0))
                    if not self._interruptible_sleep(1.0):
                        return
                    continue

                if rtsp_retries < max_rtsp_retries:
                    rtsp_retries += 1
                    self.on_event(
                        None,
                        "warning",
                        f"RTSP preroll busy ({err_str[:90]}...). Retrying cleanly in 2.0s (attempt {rtsp_retries}/{max_rtsp_retries})...",
                    )
                    if not self._interruptible_sleep(2.0):
                        return
                    continue

            self.last_error = err_str
            raise RuntimeError(err_str)

        if stream is None or self._stopping:
            return

        self._stream = stream
        self._pipes = {}
        pipes = stream.pipelines
        self._register_group(
            PipelineGroup(first_group.spec, [c for c, _ in initial_pairs], [s for _, s in initial_pairs]),
            pipes[0],
        )

        stagger_plan: List[Tuple[str, List[Tuple[str, str]]]] = []
        if staggered_first:
            stagger_plan.append((first_group.network, staggered_first))

        for g, reachable_pairs in rest_groups:
            g_init, g_stag = self._split_nvr_stagger_batch(
                reachable_pairs,
                stagger_enabled=self.stagger_nvr_sources,
            )
            pm = stream.add_pipeline(network=self.network_yaml(g.spec), sources=[s for _, s in g_init])
            self._register_group(
                PipelineGroup(g.spec, [c for c, _ in g_init], [s for _, s in g_init]),
                pm,
            )
            if g_stag:
                stagger_plan.append((g.network, g_stag))

        self._thread = threading.Thread(target=self._consume, args=(stream,), name="voyager-consumer", daemon=True)
        self._thread.start()
        self.on_event(
            None,
            "info",
            f"Voyager stream started in {time.time() - t0:.1f}s: tier={plan.tier.name} "
            f"fps={plan.fps} pipelines={[g.network for g in plan.groups]}",
        )

        # Attach staggered NVR channels sequentially after pipeline is live
        if stagger_plan:
            self._attach_staggered_sources(stream, stagger_plan)

        # Schedule background reconnection for any cameras isolated as offline at startup
        for cam_id in offline_cams:
            self._schedule_reconnect(cam_id)

    def _register_group(self, group: PipelineGroup, pm: Any) -> None:
        self._pipes[group.network] = pm
        sids = sorted(int(s) for s in pm.sources.keys())
        known = set(self._sid_to_cam)
        new_sids = [s for s in sids if s not in known]
        mapping = {}
        for cam_id, sid in zip(group.camera_ids, new_sids):
            self._sid_to_cam[sid] = cam_id
            self._cam_to_sid[cam_id] = sid
            self.camera_state[cam_id] = "connecting"
            mapping[sid] = cam_id
        print(f"[VOYAGER MAP] Registered {len(mapping)} stream(s) for {group.network}: {mapping}")

    def _apply_incremental(self, old: CapacityPlan, new: CapacityPlan) -> None:
        stream = self._stream
        old_cams = {c for g in old.groups for c in g.camera_ids}
        new_loc = {c: g for g in new.groups for c in g.camera_ids}
        old_loc = {c: g.network for g in old.groups for c in g.camera_ids}
        # 1. remove cameras that left or changed group/source
        for cam in sorted(old_cams):
            g = new_loc.get(cam)
            old_src = next(s for og in old.groups if cam in og.camera_ids
                           for c, s in zip(og.camera_ids, og.sources) if c == cam)
            new_src = None if g is None else g.sources[g.camera_ids.index(cam)]
            if g is None or old_loc[cam] != g.network or old_src != new_src:
                self._remove_cam(cam)
        # 2. add new pipelines / sources (before removing empty pipelines so the stream never empties)
        for g in new.groups:
            pm = self._pipes.get(g.network)
            missing = [(c, s) for c, s in zip(g.camera_ids, g.sources) if c not in self._cam_to_sid]
            if not missing:
                continue
            if pm is None:
                pm = stream.add_pipeline(network=self.network_yaml(g.spec), sources=[s for _, s in missing])
                self._register_group(PipelineGroup(g.spec, [c for c, _ in missing], [s for _, s in missing]), pm)
            else:
                # Voyager SDK 1.6.0 stream.add_source() raises "'Environment' object has no attribute
                # 'low_latency'" after pausing the live GStreamer pipeline, leaving it permanently frozen.
                # Fall back to a clean full stream rebuild in apply_plan().
                raise RuntimeError("Voyager SDK 1.6.0 add_source unsupported; triggering clean rebuild")
        # 3. drop pipelines that no longer serve any camera
        for name in [n for n in self._pipes if n not in {g.network for g in new.groups}]:
            stream.remove_pipeline(self._pipes.pop(name))

    def _remove_cam(self, cam: str) -> None:
        sid = self._cam_to_sid.pop(cam, None)
        if sid is None:
            return
        self._sid_to_cam.pop(sid, None)
        self.camera_state.pop(cam, None)
        self.camera_fps.pop(cam, None)
        try:
            self._stream.remove_source(sid)
        except Exception as e:
            self.on_event(cam, "warning", f"remove_source({sid}) failed: {e}")

    def _consume(self, stream: Any) -> None:
        FrameEventType = self.sdk.FrameEventType
        self.watchdog.set_stream_active(True)
        t_last = time.time()
        try:
            for event in stream.with_events():
                if self._stopping:
                    break
                result = getattr(event, "result", None)
                if result is not None:
                    cam = self._sid_to_cam.get(int(result.stream_id))
                    if cam is None:
                        continue
                    now = time.time()
                    lat_ms = (now - t_last) * 1000.0 if t_last > 0 else 0.0
                    t_last = now
                    self.watchdog.record_frame(cam, lat_ms)
                    self._tick_fps(cam, now)
                    self.camera_state[cam] = "live"
                    try:
                        analysis = parse_frame_result(result, now)
                        img = getattr(result, "image", None)
                        frame_bgr = None
                        if img is not None:
                            try:
                                arr = None
                                if hasattr(img, "asarray"):
                                    try:
                                        from axelera import types as _ax_types
                                        arr = img.asarray(_ax_types.ColorFormat.BGR)
                                    except Exception:
                                        try:
                                            arr = img.asarray("BGR")
                                        except Exception:
                                            try:
                                                arr = img.asarray()
                                            except Exception:
                                                pass
                                if arr is None and hasattr(img, "aspil"):
                                    try:
                                        pil_img = img.aspil()
                                        if pil_img is not None:
                                            arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                                    except Exception:
                                        pass
                                if arr is None and hasattr(img, "to_numpy"):
                                    arr = img.to_numpy()
                                if arr is None and isinstance(img, np.ndarray):
                                    arr = img
                                if arr is not None:
                                    if hasattr(arr, "copy"):
                                        arr = arr.copy()
                                    # Ensure uint8 depth
                                    if arr.dtype != np.uint8:
                                        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.05:
                                            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                                        else:
                                            arr = np.clip(arr, 0, 255).astype(np.uint8)
                                    # Channel handling
                                    if arr.ndim == 2:
                                        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                                    elif arr.ndim == 3:
                                        if arr.shape[2] == 1:
                                            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                                        elif arr.shape[2] == 4:
                                            cf = getattr(img, "color_format", None)
                                            cf_name = str(getattr(cf, "name", cf)).upper()
                                            if "RGBA" in cf_name:
                                                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                                            else:
                                                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                                    if not getattr(self, "_first_frame_preview_logged", False):
                                        self._first_frame_preview_logged = True
                                        print(f"[VOYAGER PREVIEW] First frame: shape={arr.shape}, dtype={arr.dtype}, "
                                              f"min={int(arr.min())}, max={int(arr.max())}, mean={float(arr.mean()):.1f}, "
                                              f"color_fmt={getattr(img, 'color_format', 'unknown')}")
                                    frame_bgr = arr
                            except Exception as e:
                                print(f"[PREVIEW ERROR] Failed to extract image from frame: {e}")

                        # Decouple immediately from C++ Axelera result and image references
                        # so that GStreamer / Level-Zero completion buffers are instantly recycled
                        # by the Metis driver runtime, preventing wait kernel timeouts (-1301).
                        img = None
                        result = None

                        def get_image(_fb=frame_bgr):
                            return _fb.copy() if _fb is not None else None

                        self.on_result(cam, analysis, get_image)
                    except Exception:
                        traceback.print_exc()
                elif event.type in (FrameEventType.source_error, FrameEventType.end_of_source):
                    cam = self._sid_to_cam.get(int(event.source_id))
                    self.on_event(cam, "source_error", event.message or event.type.name)
                    if cam:
                        self.camera_state[cam] = "error"
                        self._schedule_reconnect(cam)
        except Exception as e:
            if not self._stopping:
                self.last_error = str(e)
                self.on_event(None, "error", f"Voyager stream terminated: {e}")
                traceback.print_exc()
        finally:
            self.watchdog.set_stream_active(False)

    def _schedule_reconnect(self, cam: str) -> None:
        if cam in self._reconnecting:
            return
        self._reconnecting.add(cam)

        def _reconnect():
            try:
                while not self._stopping:
                    if not self._interruptible_sleep(self.reconnect_s):
                        return
                    with self._lock:
                        plan = self.plan
                        g = plan.group_for(cam) if plan else None
                        if g is None or self._stream is None:
                            return
                        if cam in self._cam_to_sid and self.camera_state.get(cam) == "live":
                            return
                        src = g.sources[g.camera_ids.index(cam)]

                    # Probe outside the lock so offline cameras never block or poke GStreamer
                    if self.rtsp_preflight_probe and is_rtsp_source(src):
                        ok, detail, _ = probe_rtsp_url(src, timeout_s=self.rtsp_probe_timeout_s)
                        if not ok:
                            self.on_event(cam, "warning", f"reconnect probe failed ({detail}); retrying in {self.reconnect_s:.0f}s")
                            continue

                    with self._lock:
                        plan = self.plan
                        g = plan.group_for(cam) if plan else None
                        if self._stopping or g is None or self._stream is None:
                            return
                        try:
                            # Voyager SDK 1.6.0 stream.add_source() throws "'Environment' object has no
                            # attribute 'low_latency'" after pausing the live GStreamer pipeline, wedging
                            # all active cameras. Perform a clean full rebuild once the camera is back online.
                            self.on_event(cam, "info", "camera back online; rebuilding stream to attach")
                            self._rebuild(plan)
                            return
                        except Exception as e:
                            self.camera_state[cam] = "error"
                            self.on_event(cam, "warning", f"reconnect rebuild failed: {e}")
            finally:
                self._reconnecting.discard(cam)

        threading.Thread(target=_reconnect, name=f"reconnect-{cam}", daemon=True).start()

    def _stop_stream(self) -> None:
        stream, thread = self._stream, self._thread
        self._stopping = True
        if stream is not None:
            try:
                stream.stop()
            except Exception as e:
                self.on_event(None, "warning", f"stream.stop() raised {e}")
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10)
        self._stream = None
        self._thread = None
        self._pipes.clear()
        self._sid_to_cam.clear()
        self._cam_to_sid.clear()
        self.camera_state.clear()
        self.camera_fps.clear()
        try:
            import subprocess
            subprocess.run(["pkill", "-9", "axtrace"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            self._stop_stream()

    # ── telemetry ───────────────────────────────────────────────────────────
    def metrics(self) -> Dict[str, Any]:
        stream = self._stream
        res: Dict[str, Any] = {}
        if stream is not None:
            try:
                raw = stream.get_all_metrics()
                res = {k: {"value": float(getattr(m, "value", 0.0)), "unit": getattr(m, "unit", ""),
                            "title": getattr(m, "title", k)} for k, m in raw.items()}
            except Exception:
                pass
        res["watchdog"] = self.watchdog.get_metrics()
        return res

    # ── enrollment ──────────────────────────────────────────────────────────
    def embed_face_image(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Extracts 512-d FaceNet embedding for identity enrollment.

        Uses host CPU FaceNet (PyTorch) as the primary engine. This ensures:
          - Zero interruption / suspension of live camera streams on the Metis AIPU.
          - Zero PCIe driver conflicts or GStreamer pipeline recreation crashes.
          - Instant (~40ms) enrollment execution.
        """
        if image_bgr is None or image_bgr.size == 0:
            return None

        # 1. Primary: Host CPU FaceNet embedding (PyTorch)
        try:
            from src.utils.face_embedder_cpu import get_cpu_face_embedder
            embedder = get_cpu_face_embedder(self.networks_dir)
            if embedder is not None:
                emb = embedder.embed(image_bgr)
                if emb is not None:
                    self.on_event(None, "info", "Extracted face embedding via host CPU FaceNet (live stream uninterrupted).")
                    return emb
        except Exception as e:
            self.on_event(None, "warning", f"CPU face embedder fallback: {e}")

        # 2. Fallback: Standalone AIPU Voyager GStreamer pipeline
        import cv2

        path = self.networks_dir / "upside-face-enroll.yaml"
        if not path.exists():
            write_face_enroll_network(self.networks_dir, self.build_opts)
        name = face_enroll_spec_yaml()["name"]
        build_root = self.resolved_build_root()
        if build_root is not None and not (build_root / name).exists():
            raise RuntimeError(f"Enrollment network not compiled. Run: python tools/deploy_networks.py --network {name}")

        was_running = self.is_running
        saved_plan = self.plan
        saved_cameras = dict(self.cameras)

        try:
            if was_running:
                self.on_event(None, "info", "Temporarily suspending live camera stream for face image enrollment...")
                with self._lock:
                    self._stop_stream()
                time.sleep(1.0)
                import gc
                gc.collect()

            with tempfile.TemporaryDirectory() as td:
                img_path = os.path.join(td, "enroll.jpg")
                cv2.imwrite(img_path, image_bgr)
                kwargs: Dict[str, Any] = dict(network=str(path), sources=[img_path], pipe_type="gst",
                                              aipu_cores=self.aipu_cores, frames=1, timeout=30)
                if self.build_root:
                    kwargs["build_root"] = self.build_root
                try:
                    from axelera.app import config as ax_config
                    kwargs["hardware_caps"] = ax_config.HardwareCaps(
                        opencl=ax_config.HardwareEnable.disable,
                        opengl=ax_config.HardwareEnable.disable,
                        vaapi=ax_config.HardwareEnable.disable,
                    )
                except Exception:
                    pass
                stream = self.sdk.create_inference_stream(**kwargs)
                try:
                    for fr in stream:
                        fa = parse_frame_result(fr, time.time())
                        faces = [f for f in fa.faces if f["embedding"] is not None]
                        if not faces:
                            return None
                        best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
                        return best["embedding"]
                finally:
                    stream.stop()
            return None
        except Exception as e:
            self.on_event(None, "error", f"Voyager AIPU face enrollment failed: {e}")
            return None
        finally:
            if was_running and saved_plan and saved_cameras:
                self.on_event(None, "info", "Resuming live camera stream after face enrollment...")
                try:
                    self._stopping = False
                    self.apply_plan(saved_plan, saved_cameras)
                except Exception as e:
                    self.on_event(None, "error", f"Failed to resume stream after enrollment: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# Simulation runtime (no hardware)
# ═════════════════════════════════════════════════════════════════════════════

def _stable_embedding(key: str, dim: int = 512) -> np.ndarray:
    seed = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class SimulatedRuntime(BaseRuntime):
    """Synthetic frames/results with the production callback contract (no model inference)."""

    backend = "simulation"
    _KPT_LAYOUT = np.array([  # rough COCO-17 layout in a unit person box (x, y)
        [0.50, 0.08], [0.46, 0.06], [0.54, 0.06], [0.42, 0.08], [0.58, 0.08],
        [0.35, 0.22], [0.65, 0.22], [0.28, 0.38], [0.72, 0.38], [0.25, 0.52], [0.75, 0.52],
        [0.40, 0.55], [0.60, 0.55], [0.40, 0.76], [0.60, 0.76], [0.40, 0.96], [0.60, 0.96],
    ], dtype=np.float32)

    def __init__(self, on_result: ResultCallback, on_event: Optional[EventCallback] = None,
                 persons_per_camera: int = 3, frame_size: Tuple[int, int] = (960, 540)):
        super().__init__(on_result, on_event)
        self.persons_per_camera = persons_per_camera
        self.frame_size = frame_size
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._lock = threading.RLock()
        self._t0 = time.time()
        self._frame_idx: Dict[str, int] = {}

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def apply_plan(self, plan: CapacityPlan, cameras: Dict[str, CameraSpec]) -> None:
        with self._lock:
            self.plan = plan
            self.cameras = dict(cameras)
            for cid in list(self.camera_state):
                if plan.group_for(cid) is None:
                    self.camera_state.pop(cid, None)
                    self.camera_fps.pop(cid, None)
            for g in plan.groups:
                for cid in g.camera_ids:
                    self.camera_state[cid] = "live"
        if not self.is_running:
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, name="sim-runtime", daemon=True)
            self._thread.start()
        self.on_event(None, "info", f"Simulated stream: tier={plan.tier.name} fps={plan.fps}")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None

    def _person_boxes(self, cam_id: str, t: float) -> np.ndarray:
        w, h = self.frame_size
        boxes = []
        rnd = random.Random(cam_id)
        for i in range(self.persons_per_camera):
            speed = 0.05 + 0.05 * rnd.random()
            phase = rnd.random() * math.tau
            ph = h * (0.45 + 0.25 * rnd.random())
            pw = ph * 0.4
            cx = w * (0.5 + 0.4 * math.sin(t * speed * math.tau + phase))
            cy = h * 0.55 + 0.1 * h * math.sin(t * 0.3 + i)
            boxes.append([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2])
        return np.clip(np.asarray(boxes, dtype=np.float32), 0, [w - 1, h - 1, w - 1, h - 1])

    def _render(self, cam_id: str, boxes: np.ndarray, t: float) -> np.ndarray:
        import cv2

        w, h = self.frame_size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (28, 24, 22)
        cv2.rectangle(img, (0, int(h * 0.75)), (w, h), (45, 42, 40), -1)
        for b in boxes.astype(int):
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (90, 110, 130), -1)
        cv2.putText(img, f"SIMULATION {cam_id}  t={t:6.1f}s", (16, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 200, 255), 1, cv2.LINE_AA)
        spec = self.cameras.get(cam_id)
        rot = int(getattr(spec, "rotation", 0) or 0) % 360 if spec else 0
        if rot == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif rot == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return img

    def _loop(self) -> None:
        next_due: Dict[str, float] = {}
        while not self._stop_evt.is_set():
            with self._lock:
                plan = self.plan
                cams = [c for g in (plan.groups if plan else []) for c in g.camera_ids]
                feats = {c: g.spec for g in (plan.groups if plan else []) for c in g.camera_ids}
            if not cams:
                time.sleep(0.1)
                continue
            period = 1.0 / max(1, plan.fps)
            now = time.time()
            for cam in cams:
                if next_due.get(cam, 0) > now:
                    continue
                next_due[cam] = now + period
                t = now - self._t0
                boxes = self._person_boxes(cam, t)
                fa = self._analysis(cam, boxes, feats[cam], now)
                self._tick_fps(cam, now)
                try:
                    self.on_result(cam, fa, lambda c=cam, b=boxes, tt=t: self._render(c, b, tt))
                except Exception:
                    traceback.print_exc()
            sleep = min(next_due.values()) - time.time()
            self._stop_evt.wait(max(0.002, sleep))

    def _analysis(self, cam: str, boxes: np.ndarray, spec: NetworkSpec, now: float) -> FrameAnalysis:
        fa = FrameAnalysis(stream_id=0, timestamp=now, frame_size=self.frame_size)
        for i, b in enumerate(boxes):
            bw, bh = b[2] - b[0], b[3] - b[1]
            k = np.empty((17, 3), dtype=np.float32)
            k[:, 0] = b[0] + self._KPT_LAYOUT[:, 0] * bw
            k[:, 1] = b[1] + self._KPT_LAYOUT[:, 1] * bh
            k[:, 2] = 0.9
            fa.persons.append({"bbox": b.tolist(), "confidence": 0.9, "keypoints": k, "track_id": i + 1})
            if spec.face:
                fw = bw * 0.35
                fx = b[0] + bw * 0.5 - fw / 2
                fa.faces.append({
                    "bbox": [fx, b[1], fx + fw, b[1] + fw * 1.2],
                    "confidence": 0.95,
                    "embedding": _stable_embedding(f"{cam}-person-{i}"),
                    "person_index": i,
                })
        if spec.lpr:
            w, h = self.frame_size
            fa.plates.append({"bbox": [w * 0.1, h * 0.8, w * 0.22, h * 0.86], "confidence": 0.9,
                              "plate_text": f"SIM{abs(hash(cam)) % 1000:03d}"})
        return fa

    def metrics(self) -> Dict[str, Any]:
        total = sum(self.camera_fps.values())
        util = min(1.0, self.plan.aipu_utilization) if self.plan else 0.0
        return {
            "end_to_end_fps": {"value": total, "unit": "fps", "title": "End-to-end"},
            "simulated_aipu_utilization": {"value": util * 100.0, "unit": "%", "title": "AIPU (planned)"},
        }

    def embed_face_image(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        if image_bgr is None or image_bgr.size == 0:
            return None
        return _stable_embedding(hashlib.sha1(image_bgr.tobytes()[:65536]).hexdigest())
