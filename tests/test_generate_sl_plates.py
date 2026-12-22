"""
Unit tests for tools/generate_sl_plates.py (Commercial-Safe Synthetic Sri Lankan Number Plate Generator).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2

from tools.generate_sl_plates import (
    PROVINCES,
    generate_dataset,
    main,
    split_two_line_strips,
)


class TestGenerateSLPlates(unittest.TestCase):

    def _verify_paddle_dataset(self, root: Path, expected_plates: int, expect_strips: bool) -> dict:
        train_gt = root / "rec_gt_train.txt"
        val_gt = root / "rec_gt_val.txt"
        dict_path = root / "sl_plate_dict.txt"
        stats_path = root / "dataset_stats.json"

        self.assertTrue(train_gt.is_file(), "rec_gt_train.txt missing")
        self.assertTrue(val_gt.is_file(), "rec_gt_val.txt missing")
        self.assertTrue(dict_path.is_file(), "sl_plate_dict.txt missing")
        self.assertTrue(stats_path.is_file(), "dataset_stats.json missing")

        # Load dictionary (preserve space if present on its own line)
        dict_chars = set(dict_path.read_text(encoding="utf-8").splitlines())
        self.assertGreaterEqual(len(dict_chars), 36)

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["total_plates"], expected_plates)

        # Every category breakdown must sum to total_plates
        for key in ("splits", "by_format", "by_layout", "by_color", "by_lighting", "by_province"):
            self.assertEqual(
                sum(stats[key].values()),
                expected_plates,
                f"stats['{key}'] sum mismatch: {stats[key]}",
            )

        total_gt_count = 0
        strip_count = 0
        for split_name, gt_file in (("train", train_gt), ("val", val_gt)):
            lines = [ln for ln in gt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), stats["gt_entries"][split_name])
            total_gt_count += len(lines)

            for line in lines:
                parts = line.split("\t")
                self.assertEqual(len(parts), 2, f"Expected tab-separated pair, got: {line!r}")
                rel_img, label = parts
                self.assertTrue(rel_img.startswith(f"{split_name}/"), f"Unexpected path prefix: {rel_img}")
                self.assertTrue(len(label) > 0, f"Empty label for {rel_img}")

                # Verify every label character exists in sl_plate_dict.txt
                invalid_chars = [ch for ch in label if ch not in dict_chars]
                self.assertEqual(
                    invalid_chars,
                    [],
                    f"Label {label!r} contains chars not in sl_plate_dict.txt: {invalid_chars}",
                )

                # Verify image exists and is readable by OpenCV
                img_path = root / "images" / rel_img
                self.assertTrue(img_path.is_file(), f"Referenced image missing: {img_path}")
                img = cv2.imread(str(img_path))
                self.assertIsNotNone(img, f"OpenCV failed to read: {img_path}")
                self.assertGreater(img.shape[0], 0)
                self.assertGreater(img.shape[1], 0)

                if rel_img.endswith("_top.jpg") or rel_img.endswith("_bot.jpg"):
                    strip_count += 1

        self.assertEqual(total_gt_count, stats["gt_entries"]["total"])
        self.assertEqual(strip_count, stats["split_strips_exported"]["total"])
        self.assertEqual(
            stats["gt_entries"]["total"],
            stats["total_plates"] + stats["split_strips_exported"]["total"],
        )
        if expect_strips:
            self.assertGreater(strip_count, 0)
            self.assertEqual(strip_count, stats["by_layout"]["two_line"] * 2)
        else:
            self.assertEqual(strip_count, 0)

        return stats

    def test_generate_50_plates_default_and_preview(self):
        """Generates 50 plates with default settings + preview_grid.jpg and validates all outputs."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sl_plates_50"
            rc = main([
                "--num-samples", "50",
                "--out-dir", str(out_dir),
                "--val-ratio", "0.1",
                "--ir-ratio", "0.3",
                "--two-line-ratio", "0.35",
                "--yellow-ratio", "0.35",
                "--seed", "42",
                "--save-preview",
            ])
            self.assertEqual(rc, 0)
            stats = self._verify_paddle_dataset(out_dir, expected_plates=50, expect_strips=True)

            # Confirm preview_grid.jpg exists and is readable
            preview_path = out_dir / "preview_grid.jpg"
            self.assertTrue(preview_path.is_file())
            grid = cv2.imread(str(preview_path))
            self.assertIsNotNone(grid)
            self.assertGreater(grid.shape[0], 100)
            self.assertGreater(grid.shape[1], 100)

            # Confirm all 3 formats, both layouts, both colors, and both day/IR modes appear
            self.assertGreater(stats["by_format"]["modern_3letter"], 0)
            self.assertGreater(stats["by_format"]["modern_2letter"], 0)
            self.assertGreater(stats["by_format"]["older_numeric"], 0)
            self.assertGreater(stats["by_layout"]["single_line"], 0)
            self.assertGreater(stats["by_layout"]["two_line"], 0)
            self.assertGreater(stats["by_color"]["white"], 0)
            self.assertGreater(stats["by_color"]["yellow"], 0)
            self.assertGreater(stats["by_lighting"]["day"], 0)
            self.assertGreater(stats["by_lighting"]["ir_night"], 0)

    def test_strip_hyphens_and_include_province_flags(self):
        """Verifies --strip-hyphens, --include-province-in-label, and --no-export-split-strips."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sl_plates_prov"
            generate_dataset(
                num_samples=20,
                out_dir=out_dir,
                val_ratio=0.2,
                seed=123,
                export_split_strips=False,
                strip_hyphens=True,
                include_province_in_label=True,
            )
            self._verify_paddle_dataset(out_dir, expected_plates=20, expect_strips=False)

            dict_chars = set((out_dir / "sl_plate_dict.txt").read_text(encoding="utf-8").splitlines())
            self.assertNotIn("-", dict_chars)
            self.assertIn(" ", dict_chars)

            all_labels = []
            for name in ("rec_gt_train.txt", "rec_gt_val.txt"):
                for line in (out_dir / name).read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        all_labels.append(line.split("\t")[1])
            self.assertTrue(all("-" not in lbl for lbl in all_labels))
            self.assertTrue(any(lbl.split(" ")[0] in PROVINCES for lbl in all_labels if " " in lbl))

    def test_deterministic_with_seed(self):
        """Verifies two runs with the same --seed produce identical GT files and stats."""
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "run1"
            d2 = Path(tmp) / "run2"
            generate_dataset(num_samples=15, out_dir=d1, seed=77)
            generate_dataset(num_samples=15, out_dir=d2, seed=77)

            self.assertEqual((d1 / "rec_gt_train.txt").read_text(), (d2 / "rec_gt_train.txt").read_text())
            self.assertEqual((d1 / "rec_gt_val.txt").read_text(), (d2 / "rec_gt_val.txt").read_text())
            self.assertEqual((d1 / "dataset_stats.json").read_text(), (d2 / "dataset_stats.json").read_text())

    def test_split_two_line_strips_aspect_threshold(self):
        """Verifies split_two_line_strips splits aspect < 2.2 and leaves wide single-line crops untouched."""
        wide = cv2.UMat(80, 360, cv2.CV_8UC3).get()  # aspect 4.5 >= 2.2
        self.assertIsNone(split_two_line_strips(wide))

        square = cv2.UMat(140, 240, cv2.CV_8UC3).get()  # aspect 1.71 < 2.2
        strips = split_two_line_strips(square)
        self.assertIsNotNone(strips)
        top, bot = strips
        self.assertEqual(top.shape[1], 240)
        self.assertEqual(bot.shape[1], 240)
        self.assertGreater(top.shape[0], 60)
        self.assertGreater(bot.shape[0], 60)


if __name__ == "__main__":
    unittest.main()
