"""
Recognition-Only ONNX CPU OCR Engine (PP-OCRv4 / PP-OCRv6_tiny compatible, Apache 2.0).

Runs strictly on the host CPU via `onnxruntime` (`CPUExecutionProvider`), with zero
dependency on `paddlepaddle` and no CPU text detector stage.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


class PlateOCREngine:
    """Recognition-only ONNXRuntime CPU OCR engine for license plate crops."""

    def __init__(
        self,
        ocr_model_path: Optional[str] = None,
        ocr_dict_path: Optional[str] = None,
        input_height: int = 48,
        min_width: int = 32,
        max_width: int = 320,
        intra_op_num_threads: int = 2,
    ) -> None:
        self.model_path = Path(ocr_model_path).expanduser() if ocr_model_path else None
        self.dict_path = Path(ocr_dict_path).expanduser() if ocr_dict_path else None
        self.input_height = int(input_height)
        self.min_width = int(min_width)
        self.max_width = int(max_width)
        self.intra_op_num_threads = max(1, int(intra_op_num_threads))

        self._session = None
        self._input_name: Optional[str] = None
        self._static_width: Optional[int] = None
        # Index 0 is reserved for CTC blank token
        self._chars: List[str] = [""]

        self._load()

    @property
    def is_ready(self) -> bool:
        return self._session is not None and len(self._chars) > 1

    def _load(self) -> None:
        if self.dict_path is not None and self.dict_path.is_file():
            raw_lines = self.dict_path.read_text(encoding="utf-8").splitlines()
            self._chars = [""] + [ln for ln in raw_lines if ln != ""]
            # Append space if not already present (matches PaddleOCR use_space_char=True)
            if " " not in self._chars:
                self._chars.append(" ")
        else:
            logger.warning(
                "ANPR OCR dictionary not found at '%s'; CPU plate OCR disabled until configured.",
                self.dict_path,
            )
            return

        if self.model_path is None or not self.model_path.is_file():
            logger.warning(
                "ANPR OCR ONNX model not found at '%s'; CPU plate OCR disabled until weights are deployed.",
                self.model_path,
            )
            return

        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime is not installed; CPU plate OCR disabled.")
            return

        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = self.intra_op_num_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4:
                if isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                    self.input_height = int(inp.shape[2])
                if isinstance(inp.shape[3], int) and inp.shape[3] > 0:
                    self._static_width = int(inp.shape[3])

            logger.info(
                "Loaded CPU plate OCR model '%s' (%d dict chars, H=%d, W=%s)",
                self.model_path.name,
                len(self._chars) - 1,
                self.input_height,
                self._static_width or "dynamic",
            )
        except Exception as e:
            self._session = None
            logger.warning("Failed to initialize ONNXRuntime CPU OCR session (%s): %s", self.model_path, e)

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Resizes crop to H=48 preserving aspect ratio and normalizes per PP-OCR convention.

        PP-OCR recognition input: RGB or BGR normalized to ``[-1.0, 1.0]`` via ``(x / 255.0 - 0.5) / 0.5``,
        shape ``(1, 3, H, W)`` float32.
        """
        if crop_bgr.ndim == 2:
            img = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
        elif crop_bgr.ndim == 3 and crop_bgr.shape[2] == 4:
            img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGRA2BGR)
        else:
            img = crop_bgr

        h, w = img.shape[:2]
        target_h = self.input_height
        ratio = float(w) / float(max(1, h))

        if self._static_width is not None:
            target_w = self._static_width
            resized_w = min(target_w, max(1, int(round(target_h * ratio))))
            resized = cv2.resize(img, (resized_w, target_h), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
            canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
            canvas[:, :resized_w, :] = norm
            chw = np.transpose(canvas, (2, 0, 1))
        else:
            target_w = int(round(target_h * ratio))
            target_w = max(self.min_width, min(self.max_width, target_w))
            # Pad width up to multiple of 4 for clean stride alignment
            target_w = int(np.ceil(target_w / 4.0) * 4)
            resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
            chw = np.transpose(norm, (2, 0, 1))

        return np.expand_dims(chw, axis=0).astype(np.float32, copy=False)

    def ctc_greedy_decode(self, preds: np.ndarray) -> Tuple[str, float]:
        """Performs CTC greedy decoding on ``(T, C)`` or ``(1, T, C)`` logits/probabilities.

        Returns ``(raw_text, avg_confidence)``.
        """
        arr = np.asarray(preds, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] == 0:
            return "", 0.0

        # Convert raw logits to probabilities if not already normalized in [0, 1]
        if float(arr.min()) < -1e-4 or float(arr.max()) > 1.0001:
            probs = _softmax(arr, axis=-1)
        else:
            row_sums = arr.sum(axis=-1)
            if not np.allclose(row_sums, 1.0, atol=1e-2):
                probs = _softmax(arr, axis=-1)
            else:
                probs = arr

        indices = np.argmax(probs, axis=-1)
        scores = np.max(probs, axis=-1)

        out_chars: List[str] = []
        out_confs: List[float] = []
        prev_idx = 0
        num_chars = len(self._chars)

        for idx_raw, sc in zip(indices.tolist(), scores.tolist()):
            idx = int(idx_raw)
            if idx != 0 and idx != prev_idx and idx < num_chars:
                out_chars.append(self._chars[idx])
                out_confs.append(float(sc))
            prev_idx = idx

        if not out_chars:
            return "", 0.0
        return "".join(out_chars), float(sum(out_confs) / len(out_confs))

    def recognize(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """Runs recognition-only ONNX CPU inference on a single plate crop/strip."""
        if not self.is_ready or crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0

        t0 = time.perf_counter()
        tensor = self.preprocess(crop_bgr)
        outputs = self._session.run(None, {self._input_name: tensor})
        raw_text, avg_conf = self.ctc_greedy_decode(outputs[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "CPU plate OCR: '%s' (conf=%.3f, crop=%dx%d, %.2fms)",
            raw_text,
            avg_conf,
            crop_bgr.shape[1],
            crop_bgr.shape[0],
            elapsed_ms,
        )
        return raw_text, avg_conf
