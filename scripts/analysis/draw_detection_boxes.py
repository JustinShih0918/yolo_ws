"""Draw model detections on full experiment frames and enlarged crop previews."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import create_staging_directory, install_directories  # noqa: E402

from box_comparison import (  # noqa: E402
    CROP_SIZE,
    DEFAULT_VISUAL_OUTPUT_NAME,
    Box,
    MatchedDetection,
    resolve_experiment_inputs,
    validate_output_directory,
)


# User-adjustable drawing defaults. CLI flags may override output location.
CROP_FRAME_COLOR = (0, 255, 255)
MODEL_BOX_COLOR = (255, 0, 255)
NO_DETECTION_COLOR = (0, 0, 255)
TEXT_COLOR = (255, 255, 255)
FULL_FRAME_THICKNESS = 2
CROP_THICKNESS = 1
CROP_PREVIEW_SCALE = 4
FULL_LABEL_FONT_SCALE = 0.4
CROP_LABEL_FONT_SCALE = 0.4
JPEG_QUALITY = 95
PNG_COMPRESSION = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Detection CSV override. Default: <experiment-dir>/detect_results.csv.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Recursive image search root. Default: <experiment-dir>.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Generated output override. Default: <experiment-dir>/{DEFAULT_VISUAL_OUTPUT_NAME}.",
    )
    return parser.parse_args()


def _integer_box(box: Box, image: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    height, width = image.shape[:2]
    x1 = min(max(int(round(box.x1)), 0), width - 1)
    y1 = min(max(int(round(box.y1)), 0), height - 1)
    x2 = min(max(int(round(box.x2)), 0), width - 1)
    y2 = min(max(int(round(box.y2)), 0), height - 1)
    return (x1, y1), (x2, y2)


def _draw_label(
    image: np.ndarray,
    label: str,
    anchor: tuple[int, int],
    color: tuple[int, int, int],
    *,
    font_scale: float,
    thickness: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )
    height, width = image.shape[:2]
    x = min(max(anchor[0], 0), max(0, width - text_width - 6))
    text_y = anchor[1] - 5
    if text_y - text_height - baseline < 0:
        text_y = min(height - baseline - 2, anchor[1] + text_height + baseline + 5)
    text_y = max(text_height + baseline + 2, text_y)
    background_top = max(0, text_y - text_height - baseline - 2)
    background_bottom = min(height - 1, text_y + baseline + 2)
    cv2.rectangle(
        image,
        (x, background_top),
        (min(width - 1, x + text_width + 6), background_bottom),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (x + 3, text_y),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def _draw_model_box(
    image: np.ndarray,
    box: Box,
    confidence: float,
    *,
    thickness: int,
    font_scale: float,
    label_anchor: tuple[int, int] | None = None,
) -> None:
    top_left, bottom_right = _integer_box(box, image)
    cv2.rectangle(image, top_left, bottom_right, MODEL_BOX_COLOR, thickness)
    _draw_label(
        image,
        f"YOLO {confidence:.3f}",
        label_anchor or top_left,
        MODEL_BOX_COLOR,
        font_scale=font_scale,
        thickness=max(1, thickness - 1),
    )


def _draw_no_detection(
    image: np.ndarray,
    *,
    anchor: tuple[int, int],
    font_scale: float,
    thickness: int,
) -> None:
    _draw_label(
        image,
        "YOLO: NO DETECTION",
        anchor,
        NO_DETECTION_COLOR,
        font_scale=font_scale,
        thickness=thickness,
    )


def _read_image(match: MatchedDetection) -> np.ndarray:
    image = cv2.imread(str(match.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read source image: {match.image_path}")
    metadata = match.record.metadata
    left, top = metadata.crop_left, metadata.crop_top
    right, bottom = left + CROP_SIZE, top + CROP_SIZE
    height, width = image.shape[:2]
    if left < 0 or top < 0 or right > width or bottom > height:
        raise ValueError(
            f"180x180 crop for {match.record.pin_name} exceeds image bounds "
            f"{width}x{height}: ({left}, {top}) to ({right}, {bottom})"
        )
    return image


def _write_image(path: Path, image: np.ndarray, parameters: list[int]) -> None:
    if not cv2.imwrite(str(path), image, parameters):
        raise OSError(f"OpenCV failed to write image: {path}")


def _render_match(match: MatchedDetection, full_dir: Path, crop_dir: Path) -> None:
    record = match.record
    metadata = record.metadata
    image = _read_image(match)
    left, top = metadata.crop_left, metadata.crop_top
    crop = image[top : top + CROP_SIZE, left : left + CROP_SIZE].copy()
    full = image.copy()

    cv2.rectangle(
        full,
        (left, top),
        (left + CROP_SIZE - 1, top + CROP_SIZE - 1),
        CROP_FRAME_COLOR,
        FULL_FRAME_THICKNESS,
    )
    if record.detected:
        assert record.model_box_local is not None
        assert record.model_box_global is not None
        assert record.confidence is not None
        _draw_model_box(
            full,
            record.model_box_global,
            record.confidence,
            thickness=FULL_FRAME_THICKNESS,
            font_scale=FULL_LABEL_FONT_SCALE,
            label_anchor=(left, top),
        )
    else:
        _draw_no_detection(
            full,
            anchor=(left, top),
            font_scale=FULL_LABEL_FONT_SCALE,
            thickness=1,
        )

    enlarged_crop = cv2.resize(
        crop,
        (CROP_SIZE * CROP_PREVIEW_SCALE, CROP_SIZE * CROP_PREVIEW_SCALE),
        interpolation=cv2.INTER_NEAREST,
    )
    if record.detected:
        assert record.model_box_local is not None
        assert record.confidence is not None
        scaled_model_box = Box(
            record.model_box_local.x1 * CROP_PREVIEW_SCALE,
            record.model_box_local.y1 * CROP_PREVIEW_SCALE,
            record.model_box_local.x2 * CROP_PREVIEW_SCALE,
            record.model_box_local.y2 * CROP_PREVIEW_SCALE,
        )
        _draw_model_box(
            enlarged_crop,
            scaled_model_box,
            record.confidence,
            thickness=CROP_THICKNESS,
            font_scale=CROP_LABEL_FONT_SCALE,
        )
    else:
        _draw_no_detection(
            enlarged_crop,
            anchor=(6, 6),
            font_scale=CROP_LABEL_FONT_SCALE,
            thickness=1,
        )
    _write_image(
        full_dir / f"{record.pin_name}.jpg",
        full,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )
    _write_image(
        crop_dir / f"{record.pin_name}.png",
        enlarged_crop,
        [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
    )


def draw_experiment(
    experiment_dir: Path,
    *,
    csv_path: Path | None = None,
    images_dir: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, int, int]:
    """Generate full-frame and crop visualizations for one experiment."""
    experiment = experiment_dir.expanduser().resolve()
    requested_output = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (experiment / DEFAULT_VISUAL_OUTPUT_NAME).resolve()
    )
    experiment, resolved_csv, resolved_images, matches = resolve_experiment_inputs(
        experiment,
        csv_path=csv_path,
        images_dir=images_dir,
        excluded_directories=(requested_output,),
    )
    output = validate_output_directory(
        requested_output,
        (experiment, resolved_csv, resolved_images),
    )
    stage = create_staging_directory(output.parent, output.name)
    try:
        full_dir = stage / "full"
        crop_dir = stage / "crop"
        full_dir.mkdir()
        crop_dir.mkdir()
        for match in matches:
            _render_match(match, full_dir, crop_dir)
        install_directories({output: stage})
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    detected = sum(match.record.detected for match in matches)
    return output, len(matches), detected


def main() -> None:
    args = parse_args()
    try:
        output, total, detected = draw_experiment(
            args.experiment_dir,
            csv_path=args.csv_path,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"Wrote {total} full-frame and {total} crop previews to {output} "
        f"({detected} detected, {total - detected} missed)."
    )


if __name__ == "__main__":
    main()
