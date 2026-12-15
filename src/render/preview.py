"""
On-demand preview rendering.

Inference results arrive for every camera at the planned FPS, but nobody needs a
rendered JPEG for a camera that is not on screen. ``PreviewHub`` therefore:

* tracks active viewers per camera (and for the grid) - MJPEG generators
  acquire/release them;
* asks the pipeline for a frame only when a viewer exists and the preview
  interval has elapsed (``wants_frame``), so frame download from the Voyager
  buffer, overlay drawing, resizing and JPEG encoding happen at preview FPS for
  viewed cameras only;
* renders on its own worker thread so the inference consumer never blocks.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

GRID = "grid"

# Standard anamorphic CCTV / NVR / DVR resolutions (non-square pixels encoded from 16:9 sensors):
# - Half-horizontal "Lite / N" formats (SAR 2:1, pixel ratio 8:9 = 0.889): 720N, 1080N, 4M-N
# - 5M-N / Half-D1 formats (pixel ratio ~0.61–0.67)
# - PAL & NTSC D1 / 4CIF / CIF / 960H sub-streams (pixel ratio 1.222 / 1.467)
ANAMORPHIC_CCTV_RES = frozenset({
    # Half-horizontal 16:9 ("N" / Lite DVR/NVR modes, pixel ratio 0.889:1)
    (320, 360), (480, 540), (640, 720), (640, 728),
    (960, 1080), (960, 1088), (944, 1080), (928, 1080),
    (1280, 1440), (1024, 1536),
    # 5M-N & Half-D1 (pixel ratio 0.61–0.67:1)
    (1296, 1944), (1280, 1944), (352, 576), (352, 480),
    # PAL D1 / 4CIF / CIF / 960H (pixel ratio 1.222:1 / 1.667:1)
    (704, 576), (720, 576), (352, 288), (960, 576), (928, 576),
    # NTSC D1 / 4CIF / CIF / 960H (pixel ratio 1.467:1)
    (704, 480), (720, 480), (352, 240), (960, 480), (928, 480),
})


def resolve_display_aspect_ratio(width: int, height: int, mode: Optional[str] = "auto") -> Optional[float]:
    """Resolves the target Display Aspect Ratio (DAR) for a decoded frame.

    Args:
        width: Decoded frame width in pixels.
        height: Decoded frame height in pixels.
        mode:
            - "auto" (default): Automatically corrects anamorphic NVR/DVR resolutions
              (720N 640x720, 1080N 960x1080, 4M-N 1280x1440, 5M-N, PAL/NTSC D1/CIF/960H,
              and any exact half-width 8:9 stream) to 16:9 widescreen while leaving native
              square-pixel resolutions (1920x1080, 1280x720, 640x360, 640x480) untouched.
            - "16:9", "4:3", "W:H", or numeric float: Forces that display aspect ratio.
            - "native", "1:1", "off", "none": Disables aspect ratio correction.
    Returns:
        Target width/height ratio float, or None if no correction should be applied.
    """
    if width <= 0 or height <= 0:
        return None
    if mode is None:
        mode_str = "auto"
    elif isinstance(mode, (int, float)):
        return float(mode) if float(mode) > 0.1 else None
    else:
        mode_str = str(mode).strip().lower()

    if mode_str in ("", "auto"):
        if (int(width), int(height)) in ANAMORPHIC_CCTV_RES:
            return 16.0 / 9.0
        native_ar = float(width) / float(height)
        # Catch any scaled half-horizontal 16:9 NVR stream (8/9 = 0.8889, e.g. 720N/1080N/4M-N)
        if abs(native_ar - (8.0 / 9.0)) < 0.035:
            return 16.0 / 9.0
        # Catch scaled PAL D1/CIF aspect (704/576 = 1.2222) and 5M-N (2/3 = 0.6667)
        if abs(native_ar - (704.0 / 576.0)) < 0.02 or abs(native_ar - (2.0 / 3.0)) < 0.02:
            return 16.0 / 9.0
        return None
    if mode_str in ("native", "1:1", "off", "none", "false"):
        return None
    if ":" in mode_str:
        parts = mode_str.split(":", 1)
        try:
            num, den = float(parts[0]), float(parts[1])
            if num > 0 and den > 0:
                return num / den
        except ValueError:
            return None
    try:
        val = float(mode_str)
        return val if val > 0.1 else None
    except ValueError:
        return None


def _scale_bbox_x(bbox: Any, sx: float) -> Any:
    """Scales pixel-space [x1, y1, x2, y2] horizontally by sx (leaves normalized boxes <=1.05 untouched)."""
    if bbox is None or len(bbox) != 4:
        return bbox
    try:
        if max(float(v) for v in bbox) <= 1.05:
            return list(bbox)
        return [float(bbox[0]) * sx, float(bbox[1]), float(bbox[2]) * sx, float(bbox[3])]
    except Exception:
        return bbox


def apply_dar_correction(
    frame: np.ndarray,
    packet: Dict[str, Any],
    mode: Optional[str] = "auto",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Unsquishes anamorphic NVR frames horizontally to their target DAR *before* overlay drawing.

    Scaling the video frame and pixel-space overlay coordinates before Visualizer.draw_frame()
    guarantees crisp, undistorted text labels, bounding boxes, and pose skeletons.
    """
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 2:
        return frame, packet
    h, w = frame.shape[:2]
    target_dar = resolve_display_aspect_ratio(w, h, mode)
    if target_dar is None:
        return frame, packet

    native_dar = float(w) / float(h)
    if abs(native_dar - target_dar) / target_dar < 0.03:
        return frame, packet

    target_w = int(round(h * target_dar))
    if target_w % 2 != 0:
        target_w += 1
    if target_w <= 0 or target_w == w:
        return frame, packet

    sx = float(target_w) / float(w)
    interp = cv2.INTER_LINEAR if target_w > w else cv2.INTER_AREA
    corrected_frame = cv2.resize(frame, (target_w, h), interpolation=interp)

    if not packet:
        return corrected_frame, packet

    scaled_pkt = dict(packet)

    if scaled_pkt.get("detections"):
        scaled_pkt["detections"] = [
            dict(d, bbox=_scale_bbox_x(d.get("bbox"), sx))
            for d in scaled_pkt["detections"]
        ]

    if scaled_pkt.get("faces"):
        scaled_pkt["faces"] = [
            dict(f, bbox=_scale_bbox_x(f.get("bbox"), sx))
            for f in scaled_pkt["faces"]
        ]

    if scaled_pkt.get("plates"):
        scaled_pkt["plates"] = [
            dict(p, bbox=_scale_bbox_x(p.get("bbox"), sx))
            for p in scaled_pkt["plates"]
        ]

    if scaled_pkt.get("poses"):
        new_poses = []
        for pose in scaled_pkt["poses"]:
            kpts = pose.get("keypoints") if isinstance(pose, dict) else None
            if kpts is not None:
                try:
                    arr = np.asarray(kpts, dtype=np.float32).copy()
                    if arr.ndim == 2 and arr.shape[1] >= 2 and float(np.max(arr[:, :2])) > 1.05:
                        arr[:, 0] *= sx
                    new_poses.append(dict(pose, keypoints=arr))
                    continue
                except Exception:
                    pass
            new_poses.append(pose)
        scaled_pkt["poses"] = new_poses

    if scaled_pkt.get("zones"):
        new_zones = []
        for z in scaled_pkt["zones"]:
            pts = z.get("points")
            if pts:
                new_zones.append(dict(z, points=[[int(round(pt[0] * sx)), int(pt[1])] for pt in pts]))
            else:
                new_zones.append(z)
        scaled_pkt["zones"] = new_zones

    return corrected_frame, scaled_pkt


class PreviewHub:
    def __init__(self, renderer: Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
                 preview_fps: float = 12.0, grid_fps: float = 6.0, max_width: int = 1280,
                 grid_size: Tuple[int, int] = (1280, 720), jpeg_quality: int = 75,
                 display_aspect_ratio: str = "auto"):
        self.renderer = renderer
        self.preview_fps = max(0.5, float(preview_fps))
        self.grid_fps = max(0.5, float(grid_fps))
        self.max_width = int(max_width)
        self.grid_size = grid_size
        self.jpeg_quality = int(jpeg_quality)
        self.default_aspect_ratio = display_aspect_ratio or "auto"
        self._camera_aspect_ratios: Dict[str, str] = {}
        self._dar_logged: Dict[str, Tuple[int, int, str]] = {}

        self._viewers: Counter = Counter()
        self._raw_viewers: Counter = Counter()
        self._last_capture: Dict[str, float] = {}
        self._pending: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
        self._tiles: Dict[str, np.ndarray] = {}  # latest rendered (downscaled) frame per camera
        self._jpegs: Dict[str, Tuple[int, bytes]] = {}  # key -> (seq, jpeg)
        self._raw_frames: Dict[str, Tuple[int, np.ndarray]] = {}  # key -> (seq, bgr ndarray)
        self._raw_grid_fps: float = max(self.grid_fps, 12.0)
        self._raw_grid_size: Optional[Tuple[int, int]] = None
        self._seq = 0
        self._raw_seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._order: list = []  # camera display order for the grid
        self._thread = threading.Thread(target=self._loop, name="preview-render", daemon=True)
        self._thread.start()

    # ── viewer bookkeeping ──────────────────────────────────────────────────
    def acquire(self, key: str) -> None:
        with self._cond:
            self._viewers[key] += 1

    def release(self, key: str) -> None:
        with self._cond:
            self._viewers[key] -= 1
            if self._viewers[key] <= 0:
                del self._viewers[key]

    def viewer_count(self, key: Optional[str] = None) -> int:
        with self._cond:
            if key is None:
                return sum(self._viewers.values()) + sum(self._raw_viewers.values())
            return self._viewers.get(key, 0) + self._raw_viewers.get(key, 0)

    def acquire_raw(
        self,
        key: str,
        fps: Optional[float] = None,
        grid_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Registers a zero-JPEG raw BGR frame consumer (e.g. HDMI display output)."""
        with self._cond:
            self._raw_viewers[key] += 1
            if fps is not None and fps > 0:
                self._raw_grid_fps = max(1.0, float(fps))
            if grid_size is not None and len(grid_size) == 2:
                self._raw_grid_size = (int(grid_size[0]), int(grid_size[1]))
            self._cond.notify_all()

    def release_raw(self, key: str) -> None:
        """Unregisters a raw BGR frame consumer."""
        with self._cond:
            self._raw_viewers[key] -= 1
            if self._raw_viewers[key] <= 0:
                self._raw_viewers.pop(key, None)
            if not self._raw_viewers:
                self._raw_grid_size = None

    def set_camera_order(self, cam_ids) -> None:
        with self._cond:
            self._order = list(cam_ids)
            for k in [k for k in self._tiles if k not in self._order]:
                self._tiles.pop(k, None)
                self._jpegs.pop(k, None)

    def set_camera_aspect_ratios(self, mapping: Dict[str, str]) -> None:
        with self._cond:
            self._camera_aspect_ratios = {str(k): str(v) for k, v in (mapping or {}).items() if v}

    def set_default_aspect_ratio(self, mode: str) -> str:
        val = str(mode or "auto").strip().lower()
        if val not in ("auto", "16:9", "4:3", "native"):
            val = "auto"
        with self._cond:
            self.default_aspect_ratio = val
            self._dar_logged.clear()
        return val

    # ── producer side (inference consumer thread) ───────────────────────────
    def wants_frame(self, cam_id: str, now: Optional[float] = None) -> bool:
        now = now or time.time()
        with self._cond:
            direct = (self._viewers.get(cam_id, 0) + self._raw_viewers.get(cam_id, 0)) > 0
            grid_http = self._viewers.get(GRID, 0) > 0
            grid_raw = self._raw_viewers.get(GRID, 0) > 0
            if not (direct or grid_http or grid_raw):
                return False
            if direct:
                target_fps = max(self.preview_fps, self._raw_grid_fps if self._raw_viewers.get(cam_id, 0) > 0 else 0.0)
            else:
                target_fps = max(self.grid_fps if grid_http else 0.0, self._raw_grid_fps if grid_raw else 0.0)
            interval = 1.0 / max(0.5, target_fps)
            if now - self._last_capture.get(cam_id, 0.0) < interval:
                return False
            self._last_capture[cam_id] = now
            return True

    def submit(self, cam_id: str, frame: np.ndarray, packet: Dict[str, Any]) -> None:
        with self._cond:
            self._pending[cam_id] = (frame, packet)  # newest wins
            self._cond.notify_all()

    # ── consumer side (HTTP handlers) ───────────────────────────────────────
    def latest(self, key: str) -> Optional[Tuple[int, bytes]]:
        with self._cond:
            return self._jpegs.get(key)

    def wait_next(self, key: str, last_seq: int, timeout: float = 1.0) -> Optional[Tuple[int, bytes]]:
        deadline = time.time() + timeout
        with self._cond:
            while not self._stop.is_set():
                item = self._jpegs.get(key)
                if item is not None and item[0] != last_seq:
                    return item
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    def latest_frame(self, key: str = GRID) -> Optional[Tuple[int, np.ndarray]]:
        """Returns the latest raw BGR ndarray (seq, frame) without JPEG encoding."""
        with self._cond:
            return self._raw_frames.get(key)

    def wait_next_frame(self, key: str = GRID, last_seq: int = -1, timeout: float = 0.5) -> Optional[Tuple[int, np.ndarray]]:
        """Waits for the next raw BGR ndarray for a local display consumer (e.g. HDMI)."""
        deadline = time.time() + timeout
        with self._cond:
            while not self._stop.is_set():
                item = self._raw_frames.get(key)
                if item is not None and item[0] != last_seq:
                    return item
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    def snapshot(self, key: str = GRID, timeout: float = 2.0) -> Optional[bytes]:
        """Returns a fresh JPEG even if nobody is currently watching."""
        item = self.latest(key)
        if item is not None:
            return item[1]
        self.acquire(key)
        try:
            item = self.wait_next(key, -1, timeout)
            return item[1] if item else None
        finally:
            self.release(key)

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    # ── worker ──────────────────────────────────────────────────────────────
    def _encode(self, img: np.ndarray) -> Optional[bytes]:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if ok else None

    def _publish(self, key: str, jpeg: Optional[bytes]) -> None:
        if jpeg is None:
            return
        with self._cond:
            self._seq += 1
            self._jpegs[key] = (self._seq, jpeg)
            self._cond.notify_all()

    def _publish_raw(self, key: str, frame: Optional[np.ndarray]) -> None:
        if frame is None:
            return
        with self._cond:
            self._raw_seq += 1
            self._raw_frames[key] = (self._raw_seq, frame)
            self._cond.notify_all()

    def _loop(self) -> None:
        last_grid_http = 0.0
        last_grid_raw = 0.0
        while not self._stop.is_set():
            with self._cond:
                wait_fps = max(self.grid_fps, self._raw_grid_fps if self._raw_viewers else 0.0)
                if not self._pending:
                    self._cond.wait(timeout=1.0 / max(1.0, wait_fps))
                pending, self._pending = self._pending, {}
                direct = {k for k, v in self._viewers.items() if v > 0}
                raw_direct = {k for k, v in self._raw_viewers.items() if v > 0}
                raw_grid_size = self._raw_grid_size
                raw_grid_fps = self._raw_grid_fps
            for cam_id, (frame, packet) in pending.items():
                try:
                    dar_mode = self._camera_aspect_ratios.get(cam_id, self.default_aspect_ratio)
                    orig_h, orig_w = frame.shape[:2] if (frame is not None and hasattr(frame, "shape") and frame.ndim >= 2) else (0, 0)
                    dar_frame, dar_packet = apply_dar_correction(frame, packet, mode=dar_mode)
                    new_h, new_w = dar_frame.shape[:2] if (dar_frame is not None and hasattr(dar_frame, "shape") and dar_frame.ndim >= 2) else (0, 0)
                    sig = (orig_w, orig_h, str(dar_mode))
                    if orig_w > 0 and self._dar_logged.get(cam_id) != sig:
                        self._dar_logged[cam_id] = sig
                        if (new_w, new_h) != (orig_w, orig_h):
                            print(f"[PREVIEW DAR] {cam_id}: corrected {orig_w}x{orig_h} ({orig_w/orig_h:.2f}:1) -> {new_w}x{new_h} ({new_w/new_h:.2f}:1, mode={dar_mode})")
                    rendered = self.renderer(dar_frame, dar_packet)
                    h, w = rendered.shape[:2]
                    max_w = max(self.max_width, raw_grid_size[0] if raw_grid_size else 0)
                    if w > max_w:
                        rendered = cv2.resize(rendered, (max_w, int(h * max_w / w)),
                                              interpolation=cv2.INTER_AREA)
                    with self._cond:
                        self._tiles[cam_id] = rendered
                    if cam_id in raw_direct:
                        self._publish_raw(cam_id, rendered)
                    if cam_id in direct:
                        self._publish(cam_id, self._encode(rendered))
                except Exception as e:  # never kill the render thread
                    print(f"[PREVIEW] render error for {cam_id}: {e}")
            now = time.time()
            want_http_grid = GRID in direct and (now - last_grid_http >= 1.0 / self.grid_fps)
            want_raw_grid = GRID in raw_direct and (now - last_grid_raw >= 1.0 / max(1.0, raw_grid_fps))
            if want_http_grid or want_raw_grid:
                try:
                    # Compose once if sizes match; otherwise compose at each target resolution
                    if want_raw_grid:
                        last_grid_raw = now
                        raw_grid = self.compose_grid(target_size=raw_grid_size)
                        self._publish_raw(GRID, raw_grid)
                        if want_http_grid:
                            last_grid_http = now
                            if raw_grid_size is None or raw_grid_size == self.grid_size:
                                self._publish(GRID, self._encode(raw_grid))
                            else:
                                # Preserve raw_grid's aspect ratio (e.g. 3x2 grid 1920x720 -> 1280x480,
                                # NOT stretched to 1280x720) so alternating ticks with compose_grid()
                                # keep identical web dashboard MJPEG dimensions without size jitter.
                                rh, rw = raw_grid.shape[:2]
                                if rw > 0 and rh > 0:
                                    tw = int(self.grid_size[0])
                                    th = max(2, int(round(rh * (tw / float(rw)))))
                                    http_grid = cv2.resize(raw_grid, (tw, th), interpolation=cv2.INTER_AREA)
                                else:
                                    http_grid = cv2.resize(raw_grid, self.grid_size, interpolation=cv2.INTER_AREA)
                                self._publish(GRID, self._encode(http_grid))
                    elif want_http_grid:
                        last_grid_http = now
                        self._publish(GRID, self._encode(self.compose_grid()))
                except Exception as e:
                    print(f"[PREVIEW] compose_grid error: {e}")

    def compose_grid(self, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        gw, gh = target_size if (target_size and target_size[0] > 0 and target_size[1] > 0) else self.grid_size
        with self._cond:
            # Show all configured cameras in Multi-Grid (including placeholders for cameras
            # still connecting/reconnecting) so a 4-camera setup renders as a 2x2 grid instead
            # of collapsing to a single 1x1 view if some channels are still initializing.
            order = list(self._order) if self._order else list(self._tiles)
            tiles = [(c, self._tiles.get(c)) for c in order]
        if not tiles or all(t is None for _, t in tiles) and not self._order:
            blank = np.zeros((gh, gw, 3), dtype=np.uint8)
            cv2.putText(blank, "Waiting for camera streams...", (gw // 2 - 220, gh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 255), 2, cv2.LINE_AA)
            return blank
        # Determine reference aspect ratio from active tiles (defaulting to standard 16:9)
        aspect_ratio = 16.0 / 9.0
        for _, t in tiles:
            if t is not None and hasattr(t, "shape") and t.shape[0] > 0 and t.shape[1] > 0:
                aspect_ratio = float(t.shape[1]) / float(t.shape[0])
                break

        n = len(tiles)
        cols = 1 if n == 1 else 2 if n <= 4 else 3 if n <= 9 else 4
        rows = int(np.ceil(n / cols))

        tw = gw // cols
        th = max(1, int(round(tw / aspect_ratio)))
        grid = np.zeros((th * rows, tw * cols, 3), dtype=np.uint8)

        for i, (cam_id, t) in enumerate(tiles):
            r, c = divmod(i, cols)
            if t is None or not hasattr(t, "shape") or t.shape[0] == 0 or t.shape[1] == 0:
                # Render clean dark placeholder cell with camera ID and connecting status
                x0, y0 = c * tw, r * th
                grid[y0:y0 + th, x0:x0 + tw] = (24, 24, 28)
                cv2.rectangle(grid, (x0 + 1, y0 + 1), (x0 + tw - 2, y0 + th - 2), (55, 58, 66), 1)
                cv2.putText(
                    grid,
                    str(cam_id),
                    (x0 + 16, y0 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (220, 225, 235),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    grid,
                    "Connecting / Waiting for stream...",
                    (x0 + 16, y0 + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 180, 255),
                    1,
                    cv2.LINE_AA,
                )
                continue
            if t.ndim == 2:
                t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
            elif t.ndim == 3 and t.shape[2] == 1:
                t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)

            ih, iw = t.shape[:2]
            scale = min(tw / iw, th / ih)
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            resized = cv2.resize(t, (nw, nh), interpolation=cv2.INTER_AREA)

            ox = c * tw + (tw - nw) // 2
            oy = r * th + (th - nh) // 2
            grid[oy:oy + nh, ox:ox + nw] = resized

        return grid
