"""
Unit tests for commercial-safe hybrid CPU Sri Lankan ANPR modules:
- anpr/sl_plate_postprocess.py (prepare_plate_crops, normalize_sl_plate, PlateTrackVoter)
- anpr/plate_ocr_engine.py (PlateOCREngine graceful missing weights, preprocess, CTC greedy decode)
- anpr/anpr_worker.py (ANPRWorker quality gate, best-shot limiter, 2-line strip merging, debug crop dumper)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from anpr.anpr_worker import ANPRWorker
from anpr.plate_ocr_engine import PlateOCREngine
from anpr.sl_plate_postprocess import (
    SRI_LANKA_PROVINCES,
    PlateTrackVoter,
    normalize_sl_plate,
    prepare_plate_crops,
)


class _StubOCREngine:
    """Deterministic in-memory OCR stub for testing ANPRWorker without ONNX weights."""

    is_ready = True

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def recognize(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        idx = self.calls % len(self._responses)
        self.calls += 1
        return self._responses[idx]


class TestSLPlatePostprocess(unittest.TestCase):

    def test_valid_modern_and_older_numeric_formats(self):
        # Modern 3-letter
        self.assertEqual(normalize_sl_plate("CAA-1234"), ("CAA-1234", None))
        self.assertEqual(normalize_sl_plate("cbi 9821"), ("CBI-9821", None))
        # Modern 2-letter
        self.assertEqual(normalize_sl_plate("KA-1234"), ("KA-1234", None))
        self.assertEqual(normalize_sl_plate("GA5678"), ("GA-5678", None))
        # Older numeric (2-digit and 3-digit prefixes)
        self.assertEqual(normalize_sl_plate("250-1234"), ("250-1234", None))
        self.assertEqual(normalize_sl_plate("65-4321"), ("65-4321", None))
        self.assertEqual(normalize_sl_plate("3010098"), ("301-0098", None))

    def test_province_stripping_preserves_plate_prefix(self):
        for prov in sorted(SRI_LANKA_PROVINCES):
            plate, parsed_prov = normalize_sl_plate(f"{prov} CAA-1234")
            self.assertEqual(plate, "CAA-1234")
            self.assertEqual(parsed_prov, prov)

            plate2, parsed_prov2 = normalize_sl_plate(f"{prov} KA 5678")
            self.assertEqual(plate2, "KA-5678")
            self.assertEqual(parsed_prov2, prov)

            plate_num, parsed_prov3 = normalize_sl_plate(f"{prov} 250-1234")
            self.assertEqual(plate_num, "250-1234")
            self.assertEqual(parsed_prov3, prov)

        # A 2-letter plate whose prefix happens to match a province (no province prefix) must NOT be corrupted
        self.assertEqual(normalize_sl_plate("WP-1234"), ("WP-1234", None))
        self.assertEqual(normalize_sl_plate("CP5678"), ("CP-5678", None))

    def test_position_aware_ocr_error_correction(self):
        # Letter positions: 0->O, 1->I, 2->Z, 4->A, 5->S, 6->G, 8->B
        # Digit positions: O/Q/D->0, I/L->1, Z->2, S->5, G->6, B->8
        self.assertEqual(normalize_sl_plate("C8I-O1Z5"), ("CBI-0125", None))
        self.assertEqual(normalize_sl_plate("WP K4-B6SQ"), ("KA-8650", "WP"))
        self.assertEqual(normalize_sl_plate("5G C0A-1LGD"), ("COA-1160", "SG"))
        self.assertEqual(normalize_sl_plate("6A-I2B4"), ("GA-1284", None))
        self.assertEqual(normalize_sl_plate("1A-0000"), ("IA-0000", None))

        # Invalid garbage strings rejected
        self.assertEqual(normalize_sl_plate(""), (None, None))
        self.assertEqual(normalize_sl_plate("ABC"), (None, None))
        self.assertEqual(normalize_sl_plate("123456789012"), (None, None))
        self.assertEqual(normalize_sl_plate("CAA-123X"), (None, None))

    def test_two_line_splitting_and_single_line_passthrough(self):
        # Wide single-line plate (w/h = 320/80 = 4.0 >= 2.2) -> 1 strip
        wide = np.full((80, 320, 3), 240, dtype=np.uint8)
        crops_wide = prepare_plate_crops(wide, deskew=False)
        self.assertEqual(len(crops_wide), 1)
        self.assertEqual(crops_wide[0].shape, (80, 320, 3))

        # Square two-line plate (w/h = 200/120 = 1.67 < 2.2) -> 2 overlapping strips (~6% overlap)
        square = np.full((120, 200, 3), 240, dtype=np.uint8)
        crops_sq = prepare_plate_crops(square, deskew=False)
        self.assertEqual(len(crops_sq), 2)
        top, bot = crops_sq
        self.assertEqual(top.shape[1], 200)
        self.assertEqual(bot.shape[1], 200)
        # Overlap means top_h + bot_h > original_h (120)
        self.assertGreater(top.shape[0] + bot.shape[0], 120)

    def test_plate_track_voter_confidence_weighted_majority(self):
        voter = PlateTrackVoter(min_conf=0.5)

        # Low-confidence read (< 0.5) must be ignored
        voter.update("veh-1", "XXX-9999", 0.35)
        self.assertIsNone(voter.get_best("veh-1")["plate"])

        # One noisy high-ish read vs two solid reads of the true plate
        voter.update("veh-1", "WP CAB-1234", 0.70)
        voter.update("veh-1", "WP CAA-1234", 0.85)
        voter.update("veh-1", "WP CAA-1234", 0.90)
        voter.update("veh-1", "GARBAGE", 0.99)  # invalid format ignored

        best = voter.get_best("veh-1")
        self.assertEqual(best["plate"], "CAA-1234")
        self.assertEqual(best["province"], "WP")
        self.assertAlmostEqual(best["confidence_sum"], 1.75, places=3)
        self.assertEqual(best["valid_frames"], 3)

        final = voter.finalize("veh-1")
        self.assertEqual(final["track_id"], "veh-1")
        self.assertEqual(final["plate"], "CAA-1234")
        self.assertEqual(final["province"], "WP")
        self.assertEqual(final["valid_frames"], 3)

        # Finalize clears track state
        self.assertIsNone(voter.get_best("veh-1")["plate"])

    def test_ocr_engine_graceful_missing_weights_and_ctc_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_file = Path(tmp) / "dict.txt"
            dict_file.write_text("0\n1\n2\n3\n4\nA\nC\n-\n", encoding="utf-8")

            # Missing ONNX model must not raise; engine reports is_ready=False
            engine = PlateOCREngine(
                ocr_model_path=str(Path(tmp) / "nonexistent.onnx"),
                ocr_dict_path=str(dict_file),
            )
            self.assertFalse(engine.is_ready)
            self.assertEqual(engine.recognize(np.zeros((48, 160, 3), dtype=np.uint8)), ("", 0.0))

            # Verify PP-OCR preprocess shape (1, 3, 48, W) and [-1, 1] range
            crop = np.full((60, 200, 3), 255, dtype=np.uint8)
            tensor = engine.preprocess(crop)
            self.assertEqual(tensor.ndim, 4)
            self.assertEqual(tensor.shape[0], 1)
            self.assertEqual(tensor.shape[1], 3)
            self.assertEqual(tensor.shape[2], 48)
            self.assertAlmostEqual(float(tensor.max()), 1.0, places=4)

            # Verify CTC greedy decode collapses duplicates & drops blank (index 0)
            # Dict: 0=blank, 1='0', 2='1', 3='2', 4='3', 5='4', 6='A', 7='C', 8='-'
            # Sequence: C, C, blank, A, A, blank, A, -, 1, 2, 3, 4 -> "CAA-1234"
            seq = [7, 7, 0, 6, 6, 0, 6, 8, 2, 3, 4, 5]
            logits = np.full((1, len(seq), 10), -5.0, dtype=np.float32)
            for t, tok in enumerate(seq):
                logits[0, t, tok] = 5.0
            text, conf = engine.ctc_greedy_decode(logits)
            self.assertEqual(text, "CAA-1234")
            self.assertGreater(conf, 0.95)

    def test_anpr_worker_quality_gate_best_shot_two_line_merge_and_debug_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            debug_dir = Path(tmp) / "debug_crops"
            # Two-line crop will trigger 2 recognize() calls: top="WP CAA", bot="1234"
            stub = _StubOCREngine([("WP CAA", 0.90), ("1234", 0.80)])
            worker = ANPRWorker(
                engine=stub,
                ocr_workers=1,
                ocr_min_conf=0.5,
                plate_min_width_px=80,
                plate_blur_threshold=50.0,
                plate_max_shots_per_track=2,
                debug_save_crops=True,
                debug_crops_dir=str(debug_dir),
            )
            try:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                # Paint sharp high-contrast checkerboard in [100:200, 150:290] (140x100, aspect=1.4 < 2.2)
                for y in range(100, 200, 4):
                    for x in range(150, 290, 4):
                        if ((x // 4) + (y // 4)) % 2 == 0:
                            frame[y : y + 4, x : x + 4] = 255

                # 1. Too narrow (width=50 < 80) -> rejected
                self.assertFalse(worker.submit("t1", frame, [150, 100, 200, 140]))
                # 2. Clipped edge box (x1=0) -> rejected
                self.assertFalse(worker.submit("t1", frame, [0, 100, 140, 200]))
                # 3. Blurry flat region -> rejected
                self.assertFalse(worker.submit("t1", frame, [320, 100, 460, 200]))

                # 4. Sharp 2-line box -> accepted, split into 2 strips, merged to "WP CAA1234" -> "CAA-1234"
                self.assertTrue(worker.submit("t1", frame, [150, 100, 290, 200]))
                self.assertTrue(worker.submit("t1", frame, [150, 100, 290, 200]))
                # 5. Exceeds plate_max_shots_per_track=2 -> rejected
                self.assertFalse(worker.submit("t1", frame, [150, 100, 290, 200]))

                worker.wait_idle(timeout=3.0)
                final = worker.finalize_track("t1")
                self.assertEqual(final["plate"], "CAA-1234")
                self.assertEqual(final["province"], "WP")
                self.assertEqual(final["valid_frames"], 2)

                # Active-learning crop dumper saved passing crops
                saved = list(debug_dir.glob("t1_*.jpg"))
                self.assertGreaterEqual(len(saved), 1)
            finally:
                worker.stop()


if __name__ == "__main__":
    unittest.main()
