from __future__ import annotations

import shutil
import sys
import unittest
import uuid
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as error:  # Host checks may not have the container's image stack.
    raise unittest.SkipTest(f"OpenCV preprocessing tests require the Docker image: {error}")


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for directory in (REPOSITORY_ROOT / "scripts", REPOSITORY_ROOT / "scripts" / "preprocess"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from init_project import initialize_project  # noqa: E402
from preprocess import detect_empty_holes, process_project  # noqa: E402
from workflow import project_paths  # noqa: E402


class PreprocessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = REPOSITORY_ROOT / "tests" / f".preprocess-test-{uuid.uuid4().hex}"
        self.workspace.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)

    @staticmethod
    def synthetic_frame() -> np.ndarray:
        image = np.zeros((400, 400), dtype=np.uint8)
        cv2.rectangle(image, (270, 260), (329, 319), 255, -1)
        return image

    def test_detects_and_adds_empty_hole_to_both_crop_folders(self) -> None:
        candidates = detect_empty_holes(self.synthetic_frame())
        self.assertEqual(len(candidates), 1)
        self.assertEqual((candidates[0].center_x, candidates[0].center_y), (300, 290))

        initialize_project(self.workspace, "empty_fixture", ["pin"])
        paths = project_paths(self.workspace, "empty_fixture")
        for index in range(10):
            raw_name = (
                f"20260101_000000_{index:06d}_x80_y70_"
                f"w10_h10_needle1_hole1.png"
            )
            self.assertTrue(cv2.imwrite(str(paths.raw / raw_name), self.synthetic_frame()))

        raw_count, empty_count = process_project(
            self.workspace,
            "empty_fixture",
            "global_stretch",
            True,
        )
        self.assertEqual((raw_count, empty_count), (10, 1))

        crop_names = sorted(path.name for path in paths.crop.iterdir())
        enhance_names = sorted(path.name for path in paths.crop_enhance.iterdir())
        self.assertEqual(crop_names, enhance_names)
        self.assertEqual(len(crop_names), 11)
        empty_names = [name for name in crop_names if "_empty" in name]
        self.assertEqual(len(empty_names), 1)
        self.assertIn("_empty01_x300_y290.png", empty_names[0])
        for name in crop_names:
            crop = cv2.imread(str(paths.crop / name), cv2.IMREAD_GRAYSCALE)
            enhanced = cv2.imread(str(paths.crop_enhance / name), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(crop.shape, (180, 180))
            self.assertEqual(enhanced.shape, (180, 180))
        self.assertEqual(len(list(paths.bbox.iterdir())), 10)

        raw_count, empty_count = process_project(
            self.workspace,
            "empty_fixture",
            "global_stretch",
            False,
        )
        rerun_empty_names = [path.name for path in paths.crop.iterdir() if "_empty" in path.name]
        self.assertEqual((raw_count, empty_count), (10, 1))
        self.assertEqual(rerun_empty_names, empty_names)

        raw_count, empty_count = process_project(
            self.workspace,
            "empty_fixture",
            "global_stretch",
            False,
            empty_ratio=0.0,
        )
        self.assertEqual((raw_count, empty_count), (10, 0))
        self.assertEqual(len(list(paths.crop.iterdir())), 10)
        self.assertEqual(len(list(paths.crop_enhance.iterdir())), 10)

        with self.assertRaises(ValueError):
            process_project(
                self.workspace,
                "empty_fixture",
                "global_stretch",
                False,
                empty_ratio=1.1,
            )
        self.assertEqual(len(list(paths.crop.iterdir())), 10)


if __name__ == "__main__":
    unittest.main()
