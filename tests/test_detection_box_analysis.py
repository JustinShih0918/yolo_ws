from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as error:  # Host checks may not have the container's image stack.
    raise unittest.SkipTest(f"Detection box tests require the Docker image: {error}")


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPOSITORY_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from analyze_detection_boxes import (  # noqa: E402
    _plot_center_offsets,
    _plot_confidence_vs_error,
    _plot_metric_distributions,
    analyze_experiment,
)
from box_comparison import (  # noqa: E402
    Box,
    compare_boxes,
    extract_green_cv_box,
    match_detection_images,
    parse_filename_metadata,
    read_detection_csv,
)
from draw_detection_boxes import draw_experiment  # noqa: E402


CSV_FIELDS = (
    "pin_name",
    "detected",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
)
DETECTED_NAME = (
    "20260810_000000_000001_cx150_cy140_"
    "w100.0_h80.0_needle1_hole2"
)
MISSED_NAME = (
    "20260810_000001_000002_cx160_cy150_"
    "w98.5_h81.5_needle2_hole3"
)


class DetectionBoxAnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = REPOSITORY_ROOT / "tests" / f".box-analysis-{uuid.uuid4().hex}"
        self.experiment = self.workspace / "experiment"
        self.images = self.experiment / "source_images"
        self.images.mkdir(parents=True)
        self.csv_path = self.experiment / "detect_results.csv"
        self.rows = [
            {
                "pin_name": DETECTED_NAME,
                "detected": "True",
                "confidence": "0.75",
                "bbox_x1": "40",
                "bbox_y1": "50",
                "bbox_x2": "140",
                "bbox_y2": "130",
            },
            {
                "pin_name": MISSED_NAME,
                "detected": "False",
                "confidence": "nan",
                "bbox_x1": "nan",
                "bbox_y1": "nan",
                "bbox_x2": "nan",
                "bbox_y2": "nan",
            },
        ]
        self._write_csv(self.rows)
        self._write_image(DETECTED_NAME, ".jpg")
        self._write_image(MISSED_NAME, ".jpg")

    def tearDown(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)

    def _write_csv(self, rows: list[dict[str, str]]) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def _write_image(self, stem: str, suffix: str, directory: Path | None = None) -> Path:
        output_dir = directory or self.images
        output_dir.mkdir(parents=True, exist_ok=True)
        image = np.zeros((320, 340, 3), dtype=np.uint8)
        image[:, :, 1] = 40
        cv2.rectangle(image, (100, 100), (200, 180), (255, 0, 0), 2)
        cv2.rectangle(image, (100, 100), (200, 180), (0, 255, 0), 3)
        cv2.drawMarker(
            image,
            (150, 140),
            (0, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=21,
            thickness=3,
        )
        path = output_dir / f"{stem}{suffix}"
        self.assertTrue(cv2.imwrite(str(path), image))
        return path

    def test_parses_decimal_cv_dimensions_and_exact_crop_center(self) -> None:
        metadata = parse_filename_metadata(MISSED_NAME)
        self.assertEqual((metadata.center_x, metadata.center_y), (160, 150))
        self.assertEqual((metadata.crop_left, metadata.crop_top), (70, 60))
        self.assertEqual(metadata.width, 98.5)
        self.assertEqual(metadata.height, 81.5)

        detected = read_detection_csv(self.csv_path)[0]
        self.assertEqual(detected.model_box_global, Box(100.0, 100.0, 200.0, 180.0))

    def test_extracts_green_cv_rectangle_at_stroke_centerlines(self) -> None:
        image_path = self.images / f"{DETECTED_NAME}.jpg"
        self.assertEqual(extract_green_cv_box(image_path), Box(100.0, 100.0, 200.0, 180.0))

    def test_comparison_metrics_cover_identical_partial_and_disjoint_boxes(self) -> None:
        identical = compare_boxes(Box(0, 0, 10, 10), Box(0, 0, 10, 10))
        self.assertEqual(identical["center_distance"], 0.0)
        self.assertEqual(identical["iou"], 1.0)
        self.assertEqual(identical["symmetric_difference_area"], 0.0)
        self.assertEqual(identical["normalized_region_difference"], 0.0)

        partial = compare_boxes(Box(0, 0, 10, 10), Box(5, 0, 15, 10))
        self.assertEqual(partial["intersection_area"], 50.0)
        self.assertEqual(partial["union_area"], 150.0)
        self.assertAlmostEqual(partial["iou"], 1.0 / 3.0)
        self.assertEqual(partial["symmetric_difference_area"], 100.0)
        self.assertAlmostEqual(partial["normalized_region_difference"], 2.0 / 3.0)

        disjoint = compare_boxes(Box(0, 0, 10, 10), Box(20, 20, 30, 30))
        self.assertEqual(disjoint["intersection_area"], 0.0)
        self.assertEqual(disjoint["iou"], 0.0)
        self.assertEqual(disjoint["normalized_region_difference"], 1.0)

    def test_matching_rejects_duplicate_and_missing_image_stems(self) -> None:
        records = read_detection_csv(self.csv_path)
        duplicate_dir = self.experiment / "duplicate"
        self._write_image(DETECTED_NAME, ".png", duplicate_dir)
        with self.assertRaisesRegex(ValueError, "Duplicate source image stems"):
            match_detection_images(records, self.experiment)

        shutil.rmtree(duplicate_dir)
        (self.images / f"{MISSED_NAME}.jpg").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "No source image matched"):
            match_detection_images(records, self.experiment)

    def test_csv_validation_rejects_invalid_detected_rows(self) -> None:
        invalid_cases = (
            ("Maybe", "40", "140", "detected must be True or False"),
            ("True", "nan", "140", "finite bbox_x1"),
            ("True", "150", "140", "x1 < x2"),
            ("True", "40", "181", r"within \[0, 180\]"),
        )
        for detected, x1, x2, message in invalid_cases:
            with self.subTest(message=message):
                row = dict(self.rows[0])
                row.update({"detected": detected, "bbox_x1": x1, "bbox_x2": x2})
                self._write_csv([row])
                with self.assertRaisesRegex(ValueError, message):
                    read_detection_csv(self.csv_path)

    def test_visualization_writes_full_and_enlarged_crop_without_source_changes(self) -> None:
        source_path = self.images / f"{DETECTED_NAME}.jpg"
        before_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        output, total, detected = draw_experiment(self.experiment)
        self.assertEqual((total, detected), (2, 1))
        self.assertEqual(len(list((output / "full").glob("*.jpg"))), 2)
        self.assertEqual(len(list((output / "crop").glob("*.png"))), 2)

        crop = cv2.imread(str(output / "crop" / f"{DETECTED_NAME}.png"))
        full = cv2.imread(str(output / "full" / f"{DETECTED_NAME}.jpg"))
        self.assertEqual(crop.shape[:2], (720, 720))
        self.assertEqual(full.shape[:2], (320, 340))
        self.assertEqual(hashlib.sha256(source_path.read_bytes()).hexdigest(), before_digest)

        stale_path = output / "stale.txt"
        stale_path.write_text("stale", encoding="utf-8")
        draw_experiment(self.experiment)
        self.assertFalse(stale_path.exists())

    def test_analysis_writes_rows_summary_and_three_plots(self) -> None:
        output, summary = analyze_experiment(self.experiment)
        self.assertEqual(summary["total_rows"], 2)
        self.assertEqual(summary["detected_rows"], 1)
        self.assertEqual(summary["missed_rows"], 1)
        self.assertEqual(summary["detection_rate"], 0.5)
        self.assertEqual(summary["statistics"]["iou"]["mean"], 1.0)

        with (output / "metrics.csv").open(encoding="utf-8", newline="") as csv_file:
            metrics = list(csv.DictReader(csv_file))
        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[0]["center_distance"], "0.0")
        self.assertEqual(metrics[0]["iou"], "1.0")
        self.assertEqual(metrics[1]["model_x1_local"], "")
        self.assertEqual(metrics[1]["iou"], "")

        written_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(written_summary["missed_rows"], 1)
        plot_paths = list((output / "plots").glob("*.png"))
        self.assertEqual(len(plot_paths), 3)
        self.assertTrue(all(path.stat().st_size > 0 for path in plot_paths))

    def test_plot_functions_write_placeholders_when_every_detection_is_missed(self) -> None:
        plot_dir = self.workspace / "placeholder_plots"
        plot_dir.mkdir()
        rows = [{"detected": False}]
        functions = (
            (_plot_center_offsets, "center.png"),
            (_plot_metric_distributions, "metrics.png"),
            (_plot_confidence_vs_error, "confidence.png"),
        )
        for function, filename in functions:
            path = plot_dir / filename
            function(rows, path)
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
