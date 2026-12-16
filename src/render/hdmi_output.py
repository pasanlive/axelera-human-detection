"""
Direct HDMI Display Output for Upside AI Box (Rockchip RK3588 / Embedded Linux).

Consumes zero-JPEG raw BGR frames directly from ``PreviewHub`` (already DAR-corrected
and annotated with AI overlays) and displays them fullscreen on HDMI in parallel with
the Web Dashboard, without adding any load to the Metis AIPU inference loop.

Supported Backends:
- ``kms``:    Direct Linux DRM/KMS output via GStreamer ``kmssink`` (/dev/dri/card0).
              Works in pure headless console / systemd services with zero desktop or
              browser overhead (~2-4% CPU, ~20 MB RAM).
- ``window``: Borderless fullscreen window via OpenCV (``cv2.imshow``) for Ubuntu
              Desktop (X11/Wayland) sessions where the desktop compositor holds DRM master.
- ``auto``:   Uses ``window`` when DISPLAY/WAYLAND_DISPLAY is active, and ``kms`` in
              headless / console / --headless mode.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.render.preview import GRID, PreviewHub


def detect_hdmi_resolution(
    default: Tuple[int, int] = (1920, 1080),
    max_width: int = 1920,
    max_height: int = 1080,
) -> Tuple[int, int]:
    """Probes Linux DRM sysfs for the preferred resolution of any connected HDMI display.

    Caps high-DPI modes (e.g. 4K) at ``max_width x max_height`` (1920x1080) to keep
    CPU colorspace conversion lightweight on RK3588.
    """
    try:
        for status_path in sorted(glob.glob("/sys/class/drm/card*-HDMI-*/status")):
            try:
                if Path(status_path).read_text().strip().lower() != "connected":
                    continue
                modes_path = Path(status_path).parent / "modes"
                if not modes_path.exists():
                    continue
                for line in modes_path.read_text().splitlines():
                    m = re.match(r"^(\d+)x(\d+)", line.strip())
                    if m:
                        w, h = int(m.group(1)), int(m.group(2))
                        if w > 0 and h > 0:
                            if w > max_width or h > max_height:
                                scale = min(max_width / float(w), max_height / float(h))
                                w = max(2, int(round(w * scale)) & ~1)
                                h = max(2, int(round(h * scale)) & ~1)
                            return (w, h)
            except Exception:
                continue
    except Exception:
        pass
    return default


def fit_frame_to_canvas(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fits a BGR frame into an exact contiguous (height, width, 3) uint8 canvas preserving aspect ratio."""
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 2:
        return np.zeros((height, width, 3), dtype=np.uint8)

    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    ih, iw = frame.shape[:2]
    if iw == width and ih == height:
        return np.ascontiguousarray(frame, dtype=np.uint8)

    scale = min(width / float(iw), height / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)

    if nw == width and nh == height:
        return np.ascontiguousarray(resized, dtype=np.uint8)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    ox = (width - nw) // 2
    oy = (height - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def draw_dashboard_url_overlay(canvas: np.ndarray, dashboard_url: str) -> np.ndarray:
    """Draws a crisp semi-transparent Web Dashboard URL badge in the bottom-right of an HDMI frame."""
    if not dashboard_url or canvas is None or canvas.ndim < 2:
        return canvas
    h, w = canvas.shape[:2]
    if w < 160 or h < 80:
        return canvas

    out = canvas.copy()
    label = f"Web Dashboard: {dashboard_url}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(0.85, w / 2200.0))
    thickness = 2 if scale >= 0.7 else 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

    pad_x = 16
    pad_y = 10
    margin = 16
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    x2 = max(box_w + 4, w - margin)
    y2 = max(box_h + 4, h - margin)
    x1 = max(0, x2 - box_w)
    y1 = max(0, y2 - box_h)

    roi = out[y1:y2, x1:x2]
    if roi.size > 0:
        bg = np.full_like(roi, (18, 22, 30))
        cv2.addWeighted(bg, 0.78, roi, 0.22, 0.0, roi)
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (254, 210, 0), 1, cv2.LINE_AA)
        text_x = x1 + pad_x
        text_y = y1 + pad_y + th
        cv2.putText(out, label, (text_x, text_y), font, scale, (245, 250, 255), thickness, cv2.LINE_AA)
    return out


def find_kiosk_browser() -> Optional[Tuple[str, str]]:
    """Finds an installed browser suitable for fullscreen HDMI kiosk mode.

    Returns ``(browser_kind, executable_path)`` where ``browser_kind`` is
    ``'chromium'`` or ``'firefox'``, or ``None`` if no supported browser is found.
    """
    for exe in ("chromium-browser", "chromium", "google-chrome", "google-chrome-stable"):
        path = shutil.which(exe)
        if path:
            return ("chromium", path)
    ff = shutil.which("firefox")
    if ff:
        return ("firefox", ff)
    return None


def resolve_hdmi_backends(configured: str = "auto") -> List[str]:
    """Determines ordered HDMI backend candidates based on config and runtime environment."""
    mode = str(configured or "auto").strip().lower()
    if mode == "kms":
        return ["kms"]
    if mode == "window":
        return ["window"]
    if mode == "kiosk":
        return ["kiosk"]
    # Auto mode: if X11/Wayland desktop session is active, prefer fullscreen window
    # (because the desktop compositor owns DRM master on /dev/dri/card0);
    # otherwise prefer direct DRM/KMS (kmssink) for zero-overhead headless HDMI output.
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return ["window", "kms"]
    return ["kms"]


class _BaseSink:
    name = "base"

    def open(self, width: int, height: int, fps: float) -> Tuple[bool, str]:
        raise NotImplementedError

    def push(self, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _KmsGStreamerSink(_BaseSink):
    """Direct Linux DRM/KMS HDMI sink via GStreamer appsrc -> videoconvert -> kmssink."""

    name = "kms"

    def __init__(self, connector_id: Optional[int] = None, driver_name: Optional[str] = None):
        self.connector_id = connector_id
        self.driver_name = driver_name
        self._gst = None
        self._pipeline = None
        self._appsrc = None
        self._bus = None
        self._frame_idx = 0
        self._fps = 12.0
        self._width = 1920
        self._height = 1080

    def open(self, width: int, height: int, fps: float) -> Tuple[bool, str]:
        self._width = int(width)
        self._height = int(height)
        self._fps = max(1.0, float(fps))
        self._frame_idx = 0

        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
            Gst.init(None)
            self._gst = Gst
        except Exception as e:
            return False, f"PyGObject GStreamer unavailable: {e}"

        kms_props = ["sync=false", "can-scale=true"]
        if self.connector_id is not None:
            kms_props.append(f"connector-id={int(self.connector_id)}")
        if self.driver_name:
            kms_props.append(f"driver-name={self.driver_name}")

        fps_int = max(1, int(round(self._fps)))
        desc = (
            f"appsrc name=hdmi_src is-live=true block=false format=time "
            f"max-buffers=1 leaky-type=downstream "
            f"! video/x-raw,format=BGR,width={self._width},height={self._height},framerate={fps_int}/1 "
            f"! videoconvert n-threads=2 "
            f"! kmssink name=hdmi_kms {' '.join(kms_props)}"
        )

        try:
            pipe = Gst.parse_launch(desc)
        except Exception as e:
            return False, f"Failed to construct kmssink pipeline: {e}"

        appsrc = pipe.get_by_name("hdmi_src")
        if appsrc is None:
            pipe.set_state(Gst.State.NULL)
            return False, "appsrc element missing in kmssink pipeline"

        bus = pipe.get_bus()
        ret = pipe.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            err_msg = self._drain_bus_error(bus, Gst) or "kmssink failed to transition to PLAYING"
            pipe.set_state(Gst.State.NULL)
            return False, err_msg

        # Check briefly for asynchronous DRM open errors (e.g., no HDMI connected or X11 holds DRM master)
        msg = bus.timed_pop_filtered(int(200 * Gst.MSECOND), Gst.MessageType.ERROR)
        if msg is not None:
            err, debug = msg.parse_error()
            pipe.set_state(Gst.State.NULL)
            detail = f"{err.message} ({debug})" if debug else err.message
            return False, detail

        self._pipeline = pipe
        self._appsrc = appsrc
        self._bus = bus
        return True, f"kmssink active ({self._width}x{self._height} @ {fps_int} FPS)"

    @staticmethod
    def _drain_bus_error(bus: Any, Gst: Any) -> Optional[str]:
        if bus is None:
            return None
        msg = bus.pop_filtered(Gst.MessageType.ERROR)
        if msg is not None:
            err, debug = msg.parse_error()
            return f"{err.message} ({debug})" if debug else err.message
        return None

    def push(self, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        if self._pipeline is None or self._appsrc is None or self._gst is None:
            return False, "kmssink not initialized"
        Gst = self._gst

        err_msg = self._drain_bus_error(self._bus, Gst)
        if err_msg:
            return False, err_msg

        try:
            data = frame_bgr.tobytes()
            buf = Gst.Buffer.new_wrapped(data)
            dur_ns = int(1_000_000_000 / max(1.0, self._fps))
            buf.pts = self._frame_idx * dur_ns
            buf.duration = dur_ns
            self._frame_idx += 1
            flow = self._appsrc.emit("push-buffer", buf)
            if flow != Gst.FlowReturn.OK:
                return False, f"kmssink push-buffer returned {flow}"
            return True, ""
        except Exception as e:
            return False, f"kmssink push error: {e}"

    def close(self) -> None:
        pipe, Gst = self._pipeline, self._gst
        self._pipeline = None
        self._appsrc = None
        self._bus = None
        if pipe is not None and Gst is not None:
            try:
                pipe.set_state(Gst.State.NULL)
                pipe.get_state(2 * Gst.SECOND)
            except Exception:
                pass


class _OpenCVWindowSink(_BaseSink):
    """Borderless fullscreen desktop HDMI window via OpenCV HighGUI (X11 / Wayland)."""

    name = "window"

    def __init__(self, window_name: str = "Upside AI Box — Live Monitor", fullscreen: bool = True):
        self.window_name = window_name
        self.fullscreen = bool(fullscreen)
        self._opened = False

    def open(self, width: int, height: int, fps: float) -> Tuple[bool, str]:
        if os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False, "DISPLAY / WAYLAND_DISPLAY not set for desktop window output"
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, int(width), int(height))
            if self.fullscreen:
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self._opened = True
            return True, f"fullscreen window active ({width}x{height})"
        except Exception as e:
            return False, f"OpenCV window open failed: {e}"

    def push(self, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        if not self._opened:
            return False, "window not opened"
        try:
            cv2.imshow(self.window_name, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("f"):
                self.fullscreen = not self.fullscreen
                prop = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, prop)
            return True, ""
        except Exception as e:
            return False, f"OpenCV imshow error: {e}"

    def close(self) -> None:
        if self._opened:
            self._opened = False
            try:
                cv2.destroyWindow(self.window_name)
                cv2.waitKey(1)
            except Exception:
                pass


class _BrowserKioskSink(_BaseSink):
    """Launches the full interactive Web Dashboard fullscreen in a kiosk browser on HDMI."""

    name = "kiosk"
    pushes_frames = False

    def __init__(self, url_getter: Any, display: Optional[str] = None):
        self._url_getter = url_getter
        self._display = display
        self._proc: Optional[subprocess.Popen] = None
        self._profile_dir: Optional[str] = None

    @staticmethod
    def build_browser_cmd(kind: str, exe: str, url: str, profile_dir: str) -> List[str]:
        if kind == "firefox":
            return [exe, "--kiosk", url]
        return [
            exe,
            "--kiosk",
            f"--app={url}",
            f"--user-data-dir={profile_dir}",
            "--noerrdialogs",
            "--disable-infobars",
            "--disable-session-crashed-bubble",
            "--disable-restore-session-state",
            "--no-first-run",
            "--autoplay-policy=no-user-gesture-required",
            "--ignore-certificate-errors",
            "--check-for-update-interval=31536000",
        ]

    def open(self, width: int, height: int, fps: float) -> Tuple[bool, str]:
        disp = self._display or os.environ.get("DISPLAY") or (":0" if os.path.exists("/tmp/.X11-unix/X0") else "")
        if not disp and not os.environ.get("WAYLAND_DISPLAY"):
            return False, "No X11/Wayland display available (run tools/start_hdmi_dashboard.sh on the host OS)"

        browser = find_kiosk_browser()
        if browser is None:
            return False, "No kiosk browser (chromium/chrome/firefox) found in container/PATH; run tools/start_hdmi_dashboard.sh on the host OS"

        url = str(self._url_getter() or "http://127.0.0.1:8000").strip()
        if "?" in url:
            if "kiosk=1" not in url:
                url = f"{url}&kiosk=1"
        else:
            url = f"{url}/?kiosk=1"

        kind, exe = browser
        self._profile_dir = tempfile.mkdtemp(prefix="upside-hdmi-kiosk-")
        cmd = self.build_browser_cmd(kind, exe, url, self._profile_dir)

        env = dict(os.environ)
        if disp:
            env["DISPLAY"] = disp
            # Disable X11 screen blanking / DPMS best-effort
            try:
                subprocess.run(["xset", "s", "off", "-dpms", "s", "noblank"], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
            except Exception:
                pass

        try:
            self._proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.4)
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                self._proc = None
                return False, f"Kiosk browser ({os.path.basename(exe)}) exited immediately (code {rc})"
            return True, f"Interactive dashboard kiosk ({os.path.basename(exe)}) -> {url}"
        except Exception as e:
            self._proc = None
            return False, f"Failed to launch kiosk browser: {e}"

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def push(self, frame_bgr: np.ndarray) -> Tuple[bool, str]:
        if not self.is_alive():
            return False, "Kiosk browser closed"
        return True, ""

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._profile_dir:
            shutil.rmtree(self._profile_dir, ignore_errors=True)
            self._profile_dir = None


class HdmiDisplayOutput:
    """Manages continuous, non-blocking HDMI output fed directly by ``PreviewHub``."""

    def __init__(
        self,
        preview_hub: PreviewHub,
        config: Optional[Dict[str, Any]] = None,
        sink_factory: Optional[Any] = None,
    ):
        cfg = config or {}
        self.preview = preview_hub
        self.enabled = bool(cfg.get("enabled", False))
        self.backend_pref = str(cfg.get("backend", "auto") or "auto").strip().lower()
        self.fps = max(1.0, float(cfg.get("fps", 12.0)))
        self.view = str(cfg.get("view", GRID) or GRID)
        self.fullscreen = bool(cfg.get("fullscreen", True))
        self.window_name = str(cfg.get("window_name", "Upside AI Box — Live Monitor"))
        self.connector_id = cfg.get("connector_id")
        self.driver_name = cfg.get("driver_name")
        self.show_dashboard_url = bool(cfg.get("show_dashboard_url", True))
        self.dashboard_url: Optional[str] = cfg.get("dashboard_url") or None
        self.local_dashboard_url: Optional[str] = cfg.get("local_dashboard_url") or None
        self.retry_interval_s = max(1.0, float(cfg.get("retry_interval_s", 10.0)))
        self._sink_factory = sink_factory

        res = cfg.get("resolution")
        detected = detect_hdmi_resolution(default=(0, 0))
        if isinstance(res, (list, tuple)) and len(res) == 2 and int(res[0]) > 0 and int(res[1]) > 0:
            req_w, req_h = int(res[0]) & ~1, int(res[1]) & ~1
            # Clamp to connected HDMI EDID native mode if smaller (Rockchip VOP2 Cluster0-win0
            # rejects hardware downscaling e.g. 1920x1080 -> 1366x768 with atomic_check error).
            if detected[0] > 0 and detected[1] > 0 and (req_w > detected[0] or req_h > detected[1]):
                self.resolution: Tuple[int, int] = (detected[0] & ~1, detected[1] & ~1)
            else:
                self.resolution = (req_w, req_h)
        elif detected[0] > 0 and detected[1] > 0:
            self.resolution = (detected[0] & ~1, detected[1] & ~1)
        else:
            self.resolution = (1920, 1080)

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_sink: Optional[_BaseSink] = None
        self._active_backend: Optional[str] = None
        self._acquired_key: Optional[str] = None
        self.frames_displayed: int = 0
        self.last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _create_sink(self, backend: str) -> _BaseSink:
        if self._sink_factory is not None:
            return self._sink_factory(backend)
        if backend == "kms":
            return _KmsGStreamerSink(connector_id=self.connector_id, driver_name=self.driver_name)
        if backend == "kiosk":
            return _BrowserKioskSink(
                url_getter=lambda: self.local_dashboard_url or self.dashboard_url or "http://127.0.0.1:8000"
            )
        return _OpenCVWindowSink(window_name=self.window_name, fullscreen=self.fullscreen)

    def _acquire_view(self, view_key: str) -> None:
        with self._lock:
            if self.backend_pref == "kiosk":
                # Kiosk browser loads the web dashboard directly over HTTP — no raw BGR subscription needed
                self._release_view()
                return
            if self._acquired_key == view_key:
                return
            if self._acquired_key is not None:
                self.preview.release_raw(self._acquired_key)
            self.preview.acquire_raw(view_key, fps=self.fps, grid_size=self.resolution)
            self._acquired_key = view_key

    def _release_view(self) -> None:
        with self._lock:
            if self._acquired_key is not None:
                self.preview.release_raw(self._acquired_key)
                self._acquired_key = None

    def start(self) -> bool:
        """Starts the HDMI display worker thread (idempotent)."""
        with self._lock:
            if self.is_running:
                return True
            self.enabled = True
            self._stop_evt.clear()
            self._acquire_view(self.view)
            self._thread = threading.Thread(target=self._loop, name="hdmi-output", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        """Cleanly stops HDMI output and releases DRM/window and PreviewHub resources."""
        with self._lock:
            self.enabled = False
            self._stop_evt.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self._thread = None
            if self._active_sink is not None:
                try:
                    self._active_sink.close()
                except Exception:
                    pass
                self._active_sink = None
            self._active_backend = None
            self._release_view()

    def set_view(self, view: str) -> str:
        """Switches the live HDMI view between 'grid' and any camera ID."""
        new_view = str(view or GRID).strip() or GRID
        with self._lock:
            self.view = new_view
            if self.is_running:
                self._acquire_view(new_view)
        return new_view

    def set_dashboard_url(self, url: Optional[str], local_url: Optional[str] = None) -> None:
        """Sets the Web Dashboard LAN URL (and optional loopback URL for kiosk mode)."""
        with self._lock:
            self.dashboard_url = str(url).strip() if url else None
            if local_url:
                self.local_dashboard_url = str(local_url).strip()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "active": self._active_sink is not None,
                "backend_pref": self.backend_pref,
                "backend": self._active_backend,
                "resolution": list(self.resolution),
                "fps": self.fps,
                "view": self.view,
                "show_dashboard_url": self.show_dashboard_url,
                "dashboard_url": self.dashboard_url,
                "frames_displayed": self.frames_displayed,
                "last_error": self.last_error,
            }

    def _open_any_sink(self) -> Optional[_BaseSink]:
        candidates = resolve_hdmi_backends(self.backend_pref)
        w, h = self.resolution
        errors: List[str] = []
        for backend in candidates:
            sink = self._create_sink(backend)
            ok, detail = sink.open(w, h, self.fps)
            if ok:
                with self._lock:
                    self._active_sink = sink
                    self._active_backend = backend
                    self.last_error = None
                print(f"[HDMI] Output active via '{backend}' backend: {detail} (view={self.view})")
                return sink
            errors.append(f"{backend}: {detail}")
            try:
                sink.close()
            except Exception:
                pass

        err_summary = " | ".join(errors)
        if err_summary != self.last_error:
            print(f"[HDMI] Display unavailable ({err_summary}); will retry in {self.retry_interval_s:.0f}s.")
            if "kms" in candidates and not os.environ.get("DISPLAY") and os.path.exists("/tmp/.X11-unix/X0"):
                print("[HDMI HINT] An X11 desktop session appears active on :0 and may own /dev/dri/card0. "
                      "Run with DISPLAY=:0 (without --headless) for fullscreen window output, or stop the display manager for direct KMS.")
        with self._lock:
            self.last_error = err_summary
            self._active_sink = None
            self._active_backend = None
        return None

    def _make_splash_frame(self) -> np.ndarray:
        w, h = self.resolution
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (16, 18, 24)
        title = "Upside AI Box — Waiting for camera streams..."
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(
            canvas,
            title,
            (max(24, (w - tw) // 2), h // 2 - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 210, 255),
            2,
            cv2.LINE_AA,
        )
        url = self.dashboard_url
        if self.show_dashboard_url and url:
            sub = f"Web Dashboard: {url}"
            (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            cv2.putText(
                canvas,
                sub,
                (max(24, (w - sw) // 2), h // 2 + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (235, 242, 250),
                2,
                cv2.LINE_AA,
            )
            canvas = draw_dashboard_url_overlay(canvas, url)
        return canvas

    def _loop(self) -> None:
        last_seq = -1
        last_view = self.view
        frame_interval = 1.0 / max(1.0, self.fps)

        try:
            while not self._stop_evt.is_set():
                sink = self._open_any_sink()
                if sink is None:
                    self._stop_evt.wait(self.retry_interval_s)
                    continue

                if not getattr(sink, "pushes_frames", True):
                    # Interactive browser kiosk backend: supervise process health without pushing BGR frames
                    while not self._stop_evt.is_set():
                        if hasattr(sink, "is_alive") and not sink.is_alive():
                            print(f"[HDMI] Interactive kiosk browser exited; relaunching in {self.retry_interval_s:.0f}s...")
                            with self._lock:
                                self.last_error = "Kiosk browser closed"
                            break
                        self._stop_evt.wait(1.0)
                else:
                    # Push an immediate splash frame so HDMI shows live signal right away
                    w, h = self.resolution
                    splash = self._make_splash_frame()
                    ok, err = sink.push(splash)
                    if not ok:
                        with self._lock:
                            self.last_error = err
                            self._active_sink = None
                            self._active_backend = None
                        sink.close()
                        self._stop_evt.wait(self.retry_interval_s)
                        continue

                    while not self._stop_evt.is_set():
                        cur_view = self.view
                        if cur_view != last_view:
                            last_view = cur_view
                            last_seq = -1

                        item = self.preview.wait_next_frame(cur_view, last_seq=last_seq, timeout=max(0.2, frame_interval * 2.0))
                        if self._stop_evt.is_set():
                            break
                        if item is None:
                            # Keep HDMI plane alive with latest frame or splash while cameras connect
                            latest = self.preview.latest_frame(cur_view)
                            if latest is None:
                                ok, err = sink.push(splash)
                                if not ok:
                                    break
                            continue

                        seq, raw_frame = item
                        last_seq = seq
                        canvas = fit_frame_to_canvas(raw_frame, w, h)
                        if self.show_dashboard_url and self.dashboard_url:
                            canvas = draw_dashboard_url_overlay(canvas, self.dashboard_url)
                        ok, err = sink.push(canvas)
                        if not ok:
                            print(f"[HDMI] Output interrupted ({err}); re-initializing in {self.retry_interval_s:.0f}s...")
                            with self._lock:
                                self.last_error = err
                            break
                        self.frames_displayed += 1

                with self._lock:
                    self._active_sink = None
                    self._active_backend = None
                try:
                    sink.close()
                except Exception:
                    pass
                if not self._stop_evt.is_set():
                    self._stop_evt.wait(self.retry_interval_s)
        finally:
            self._release_view()
