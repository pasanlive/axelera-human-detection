"""
Non-Blocking Async ANPR Worker Pool with Quality Gate & Best-Shot Limiter.

Bridges the Axelera Metis AIPU license plate detector (LPD) thread and the host
CPU ONNX OCR pool so CPU recognition never blocks the Metis inference loop.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from anpr.plate_ocr_engine import PlateOCREngine
from anpr.sl_plate_postprocess import PlateTrackVoter, prepare_plate_crops

logger = logging.getLogger(__name__)


def compute_blur_variance(crop_bgr: np.ndarray) -> float:
    """Computes sharpness via variance of the Laplacian."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class _OCRJob:
    track_id: Hashable
    crop: np.ndarray
    quality_score: float
    blur_var: float
    det_conf: float
    meta: Optional[Dict[str, Any]] = None


class ANPRWorker:
    """Bounded async CPU OCR worker with quality gating, best-shot limiting, and track voting."""

    def __init__(
        self,
        engine: Optional[PlateOCREngine] = None,
        *,
        ocr_model_path: Optional[str] = None,
        ocr_dict_path: Optional[str] = None,
        ocr_workers: int = 2,
        ocr_min_conf: float = 0.5,
        plate_min_width_px: int = 80,
        plate_blur_threshold: float = 60.0,
        plate_max_shots_per_track: int = 5,
        max_queue_size: int = 32,
        min_aspect_ratio: float = 0.7,
        max_aspect_ratio: float = 8.0,
        edge_margin_px: int = 2,
        debug_save_crops: bool = False,
        debug_crops_dir: str = "./debug_crops",
        on_plate_update: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.engine = engine if engine is not None else PlateOCREngine(
            ocr_model_path=ocr_model_path,
            ocr_dict_path=ocr_dict_path,
        )
        self.voter = PlateTrackVoter(min_conf=ocr_min_conf)
        self.ocr_workers = max(1, int(ocr_workers))
        self.plate_min_width_px = int(plate_min_width_px)
        self.plate_blur_threshold = float(plate_blur_threshold)
        self.plate_max_shots_per_track = max(1, int(plate_max_shots_per_track))
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.edge_margin_px = max(0, int(edge_margin_px))
        self.debug_save_crops = bool(debug_save_crops)
        self.debug_crops_dir = Path(debug_crops_dir)
        self.on_plate_update = on_plate_update

        if self.debug_save_crops:
            self.debug_crops_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        # track_id -> sorted list of top quality scores evaluated/queued so far
        self._track_shots: Dict[Hashable, List[float]] = {}
        self._queue: queue.Queue[_OCRJob] = queue.Queue(maxsize=max(2, int(max_queue_size)))
        self._stop_evt = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=self.ocr_workers, thread_name_prefix="anpr-ocr")
        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="anpr-dispatcher", daemon=True)
        self._dispatcher.start()

        # Telemetry counters
        self.submitted_count = 0
        self.dropped_quality_count = 0
        self.dropped_queue_full_count = 0
        self.processed_count = 0

    def _passes_quality_gate(
        self,
        frame_shape: Tuple[int, ...],
        bbox: Sequence[float],
    ) -> Tuple[bool, Optional[Tuple[int, int, int, int]], float]:
        """Checks bbox geometry, edge clipping, minimum width, and aspect ratio."""
        if len(frame_shape) < 2 or len(bbox) < 4:
            return False, None, 0.0
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        if fh <= 0 or fw <= 0:
            return False, None, 0.0

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        # Support normalized bboxes if passed
        if max(x1, y1, x2, y2) <= 1.05:
            x1, x2 = x1 * fw, x2 * fw
            y1, y2 = y1 * fh, y2 * fh

        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        # Discard clipped edge boxes
        m = self.edge_margin_px
        if ix1 <= m or iy1 <= m or ix2 >= (fw - m) or iy2 >= (fh - m):
            return False, None, 0.0

        bw = ix2 - ix1
        bh = iy2 - iy1
        if bw < self.plate_min_width_px or bh < 12:
            return False, None, 0.0

        aspect = float(bw) / float(bh)
        if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
            return False, None, 0.0

        return True, (ix1, iy1, ix2, iy2), float(bw * bh)

    def submit(
        self,
        track_id: Hashable,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
        det_conf: float = 1.0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Non-blocking submission of a detected plate ROI to the async CPU OCR pool.

        Returns ``True`` if the crop passed quality gating and best-shot limiting and was queued.
        """
        if self._stop_evt.is_set() or frame_bgr is None or frame_bgr.size == 0:
            return False

        ok_geom, box, area = self._passes_quality_gate(frame_bgr.shape, bbox)
        if not ok_geom or box is None:
            self.dropped_quality_count += 1
            return False

        x1, y1, x2, y2 = box
        crop = frame_bgr[y1:y2, x1:x2].copy()
        blur_var = compute_blur_variance(crop)
        if blur_var < self.plate_blur_threshold:
            self.dropped_quality_count += 1
            return False

        quality_score = blur_var * area

        # Best-shot limiter: evaluate at most plate_max_shots_per_track crops per track_id,
        # allowing replacement only if a significantly sharper/larger crop arrives before the cap.
        with self._lock:
            shots = self._track_shots.setdefault(track_id, [])
            if len(shots) >= self.plate_max_shots_per_track:
                return False
            shots.append(quality_score)

        # Active-learning crop dumper
        if self.debug_save_crops:
            try:
                safe_tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(track_id))
                out_file = self.debug_crops_dir / f"{safe_tid}_{blur_var:.0f}.jpg"
                cv2.imwrite(str(out_file), crop)
            except Exception as e:
                logger.debug("Failed to save debug plate crop: %s", e)

        job = _OCRJob(
            track_id=track_id,
            crop=crop,
            quality_score=quality_score,
            blur_var=blur_var,
            det_conf=float(det_conf),
            meta=meta,
        )

        # Bounded non-blocking enqueue: drop oldest job if queue is full
        while True:
            try:
                self._queue.put_nowait(job)
                self.submitted_count += 1
                return True
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self.dropped_queue_full_count += 1
                except queue.Empty:
                    return False

    def _dispatch_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._executor.submit(self._process_job, job)
            except RuntimeError:
                self._queue.task_done()
                break

    def _process_job(self, job: _OCRJob) -> None:
        try:
            strips = prepare_plate_crops(job.crop)
            if not strips:
                return

            if len(strips) == 2:
                top_text, top_conf = self.engine.recognize(strips[0])
                bot_text, bot_conf = self.engine.recognize(strips[1])
                raw_text = f"{top_text}{bot_text}"
                avg_conf = 0.5 * (top_conf + bot_conf)
            else:
                raw_text, avg_conf = self.engine.recognize(strips[0])

            if raw_text:
                self.voter.update(job.track_id, raw_text, avg_conf)
                if self.on_plate_update is not None:
                    best = self.voter.get_best(job.track_id)
                    if best.get("plate"):
                        if job.meta:
                            best["meta"] = job.meta
                        try:
                            self.on_plate_update(best)
                        except Exception as e:
                            logger.debug("on_plate_update callback error: %s", e)
            self.processed_count += 1
        except Exception as e:
            logger.debug("ANPRWorker job failed for track %s: %s", job.track_id, e)
        finally:
            try:
                self._queue.task_done()
            except ValueError:
                pass

    def get_best(self, track_id: Hashable) -> Dict[str, Any]:
        """Returns the current leading voted plate for ``track_id`` without clearing state."""
        return self.voter.get_best(track_id)

    def finalize_track(self, track_id: Hashable) -> Dict[str, Any]:
        """Finalizes and clears state for an expired ``track_id``, returning the winning plate."""
        with self._lock:
            self._track_shots.pop(track_id, None)
        return self.voter.finalize(track_id)

    def wait_idle(self, timeout: float = 5.0) -> None:
        """Waits for queued OCR jobs to finish (useful in tests and graceful shutdown)."""
        import time as _time
        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return
            _time.sleep(0.02)

    def stop(self) -> None:
        """Cleanly shuts down the dispatcher thread and OCR worker pool."""
        self._stop_evt.set()
        if self._dispatcher.is_alive():
            self._dispatcher.join(timeout=2.0)
        self._executor.shutdown(wait=True, cancel_futures=True)
