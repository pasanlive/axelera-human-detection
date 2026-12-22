"""
Sri Lankan License Plate Post-Processing & Multi-Frame Track Voting.

Pure Python + OpenCV/NumPy module for:
1. Crop preparation (`prepare_plate_crops`): optional lightweight perspective deskew
   via `cv2.minAreaRect` + `cv2.warpPerspective`, and two-line splitting (`w/h < 2.2`)
   into overlapping top/bottom strips.
2. Sri Lankan DMT normalization (`normalize_sl_plate`): optional 2-letter province
   code stripping, position-aware OCR character swaps, and validation against modern
   3-letter (`AAA-1234`), modern 2-letter (`AA-1234`), and older numeric (`XX-1234`,
   `XXX-1234`) formats.
3. Confidence-weighted multi-frame track voting (`PlateTrackVoter`).
"""

from __future__ import annotations

import re
import threading
from collections import defaultdict
from typing import Any, Dict, Hashable, List, Optional, Tuple

import cv2
import numpy as np

# Official 9 Sri Lankan province codes
SRI_LANKA_PROVINCES = frozenset({"WP", "CP", "SP", "NW", "NC", "UP", "SG", "EP", "NP"})

# Position-aware OCR character confusion tables
DIGIT_TO_LETTER: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

LETTER_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

_RE_MODERN_3 = re.compile(r"^[A-Z]{3}\d{4}$")
_RE_MODERN_2 = re.compile(r"^[A-Z]{2}\d{4}$")
_RE_OLDER_NUM = re.compile(r"^\d{2,3}\d{4}$")
_RE_NON_ALNUM = re.compile(r"[^A-Z0-9]+")


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Orders 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[int(np.argmin(s))],     # top-left
            pts[int(np.argmin(diff))],  # top-right
            pts[int(np.argmax(s))],     # bottom-right
            pts[int(np.argmax(diff))],  # bottom-left
        ],
        dtype=np.float32,
    )


def _deskew_plate_crop(plate_img: np.ndarray) -> np.ndarray:
    """Lightweight perspective deskew via cv2.minAreaRect + cv2.warpPerspective.

    Only rectifies when a clear plate-sized rotated contour with a mild tilt
    (between 2.5 and 22 degrees) is found; otherwise returns the original crop untouched.
    """
    h, w = plate_img.shape[:2]
    if h < 16 or w < 24:
        return plate_img

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) if plate_img.ndim == 3 else plate_img
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_img

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    (_, _), (rw, rh), angle = rect
    if rw <= 0 or rh <= 0:
        return plate_img

    # Require the detected contour rect to cover a substantial fraction of the crop
    if (rw * rh) < 0.35 * float(w * h):
        return plate_img

    # Normalize angle to [-45, 45]
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0

    if abs(angle) < 2.5 or abs(angle) > 22.0:
        return plate_img

    box = cv2.boxPoints(rect)
    ordered = _order_quad_points(box)
    out_w = max(24, int(round(max(
        float(np.linalg.norm(ordered[1] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[3])),
    ))))
    out_h = max(16, int(round(max(
        float(np.linalg.norm(ordered[3] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[1])),
    ))))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    try:
        M = cv2.getPerspectiveTransform(ordered, dst)
        return cv2.warpPerspective(plate_img, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
    except cv2.error:
        return plate_img


def prepare_plate_crops(
    plate_img: np.ndarray,
    *,
    deskew: bool = True,
    two_line_aspect_threshold: float = 2.2,
    overlap_ratio: float = 0.06,
) -> List[np.ndarray]:
    """Prepares 1 (single-line) or 2 (two-line) crops from a detected plate ROI.

    - Applies optional lightweight deskew/perspective rectification on tilted plates.
    - If ``width / height < 2.2`` (motorcycles, three-wheelers, square rear plates),
      splits horizontally into ``[top_strip, bottom_strip]`` with ~6% vertical overlap
      so midline characters are never clipped.
    """
    if plate_img is None or not isinstance(plate_img, np.ndarray) or plate_img.size == 0:
        return []

    img = _deskew_plate_crop(plate_img) if deskew else plate_img
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return []

    aspect = float(w) / float(h)
    if aspect < two_line_aspect_threshold:
        mid = h // 2
        pad = max(1, int(round(h * overlap_ratio)))
        top_strip = img[: min(h, mid + pad), :]
        bottom_strip = img[max(0, mid - pad) :, :]
        if top_strip.size > 0 and bottom_strip.size > 0:
            return [top_strip, bottom_strip]

    return [img]


def _swap_to_letters(text: str) -> str:
    return "".join(DIGIT_TO_LETTER.get(ch, ch) for ch in text)


def _swap_to_digits(text: str) -> str:
    return "".join(LETTER_TO_DIGIT.get(ch, ch) for ch in text)


def normalize_sl_plate(raw_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Normalizes and validates raw OCR text against Sri Lankan number plate formats.

    Returns ``(formatted_plate, province)`` such as:
      - ``("CAA-1234", "WP")``
      - ``("KA-1234", None)``
      - ``("250-1234", None)``
      - ``("65-4321", "CP")``
      - ``(None, None)`` if the input cannot be validated as a Sri Lankan plate.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None, None

    cleaned = _RE_NON_ALNUM.sub("", raw_text.upper())
    if len(cleaned) < 6 or len(cleaned) > 10:
        return None, None

    province: Optional[str] = None
    body = cleaned

    # Strip leading 2-letter Sri Lankan province code ONLY when the remaining body
    # still has a valid Sri Lankan plate length (6 or 7 chars), so 2-letter plates
    # like "WP-1234" without a province are never mistakenly stripped to "1234".
    if len(cleaned) in (8, 9):
        cand_prov = cleaned[:2]
        if cand_prov in SRI_LANKA_PROVINCES:
            province = cand_prov
            body = cleaned[2:]
        else:
            # Handle minor OCR digit->letter swap in province prefix (e.g., 5P -> SP, N0 -> NC not mapped)
            swapped_prov = _swap_to_letters(cand_prov)
            if swapped_prov in SRI_LANKA_PROVINCES:
                province = swapped_prov
                body = cleaned[2:]

    if len(body) not in (6, 7):
        return None, None

    raw_prefix = body[:-4]
    raw_digits = body[-4:]

    # Last 4 characters are always digits
    digits = _swap_to_digits(raw_digits)
    if not (len(digits) == 4 and digits.isdigit()):
        return None, None

    # Determine older numeric (XX-1234 / XXX-1234) vs modern letter prefix (AA-1234 / AAA-1234):
    # If every character in raw_prefix is already a digit, treat as older numeric plate.
    if raw_prefix.isdigit():
        candidate = f"{raw_prefix}{digits}"
        if _RE_OLDER_NUM.match(candidate):
            return f"{raw_prefix}-{digits}", province
        return None, None

    # Otherwise treat as modern 2-letter or 3-letter prefix with position-aware digit->letter swaps
    prefix_letters = _swap_to_letters(raw_prefix)
    candidate = f"{prefix_letters}{digits}"
    if _RE_MODERN_3.match(candidate) or _RE_MODERN_2.match(candidate):
        return f"{prefix_letters}-{digits}", province

    return None, None


class PlateTrackVoter:
    """Aggregates confidence-weighted plate votes per vehicle track_id across frames."""

    def __init__(self, min_conf: float = 0.5) -> None:
        self.min_conf = float(min_conf)
        self._lock = threading.RLock()
        # track_id -> {
        #   "plate_weights": {plate: float},
        #   "plate_counts": {plate: int},
        #   "province_weights": {prov: float},
        #   "valid_frames": int,
        # }
        self._tracks: Dict[Hashable, Dict[str, Any]] = {}

    def update(
        self,
        track_id: Hashable,
        raw_text: str,
        conf: float,
    ) -> Tuple[Optional[str], Optional[str], float]:
        """Records an OCR read for ``track_id`` and returns current best ``(plate, province, conf_sum)``."""
        conf_val = float(conf)
        if conf_val < self.min_conf:
            return self._best_tuple(track_id)

        plate, province = normalize_sl_plate(raw_text)
        if plate is None:
            return self._best_tuple(track_id)

        with self._lock:
            state = self._tracks.get(track_id)
            if state is None:
                state = {
                    "plate_weights": defaultdict(float),
                    "plate_counts": defaultdict(int),
                    "province_weights": defaultdict(float),
                    "valid_frames": 0,
                }
                self._tracks[track_id] = state

            state["plate_weights"][plate] += conf_val
            state["plate_counts"][plate] += 1
            state["valid_frames"] += 1
            if province:
                state["province_weights"][province] += conf_val

            return self._best_tuple_unlocked(state)

    def _best_tuple(self, track_id: Hashable) -> Tuple[Optional[str], Optional[str], float]:
        with self._lock:
            state = self._tracks.get(track_id)
            if state is None:
                return None, None, 0.0
            return self._best_tuple_unlocked(state)

    @staticmethod
    def _best_tuple_unlocked(state: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], float]:
        weights: Dict[str, float] = state["plate_weights"]
        if not weights:
            return None, None, 0.0
        best_plate = max(weights.items(), key=lambda kv: (kv[1], state["plate_counts"][kv[0]]))[0]
        prov_weights: Dict[str, float] = state["province_weights"]
        best_prov = max(prov_weights.items(), key=lambda kv: kv[1])[0] if prov_weights else None
        return best_plate, best_prov, float(weights[best_plate])

    def get_best(self, track_id: Hashable) -> Dict[str, Any]:
        """Returns the current leading consensus for ``track_id`` without clearing state."""
        with self._lock:
            state = self._tracks.get(track_id)
            if state is None:
                return {
                    "track_id": track_id,
                    "plate": None,
                    "province": None,
                    "confidence_sum": 0.0,
                    "valid_frames": 0,
                }
            plate, prov, conf_sum = self._best_tuple_unlocked(state)
            return {
                "track_id": track_id,
                "plate": plate,
                "province": prov,
                "confidence_sum": round(conf_sum, 4),
                "valid_frames": int(state["valid_frames"]),
            }

    def finalize(self, track_id: Hashable) -> Dict[str, Any]:
        """Finalizes and clears voting state for ``track_id``, returning the winning consensus."""
        with self._lock:
            state = self._tracks.pop(track_id, None)
            if state is None:
                return {
                    "track_id": track_id,
                    "plate": None,
                    "province": None,
                    "confidence_sum": 0.0,
                    "valid_frames": 0,
                }
            plate, prov, conf_sum = self._best_tuple_unlocked(state)
            return {
                "track_id": track_id,
                "plate": plate,
                "province": prov,
                "confidence_sum": round(conf_sum, 4),
                "valid_frames": int(state["valid_frames"]),
            }

    def active_tracks(self) -> List[Hashable]:
        with self._lock:
            return list(self._tracks.keys())
