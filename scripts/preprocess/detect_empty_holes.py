"""Mine empty-hole crops from raw frames for use as YOLO negatives/background.

The down-camera looks up through the hole: an occupied hole blocks the light and
reads dark, while an *empty* hole passes light and reads near-white at the hole's
physical size. So each large raw frame may contain several bright ~hole-sized
white blobs (empty holes). This script finds them, then for each kept candidate
writes three artifacts under ``data/processed/<project>/empty/``:

    box/<stem>.jpg                        annotated full frame (crop windows drawn)
    raw/<stem>_empty<NN>_x<cx>_y<cy>.png      fixed 180x180 crop, no brightening
    global_stretch/<stem>_empty<NN>_...png    the same crop + global_stretch

Usage
-----
    python detect_empty_holes.py <project> [--max N] [--threshold T]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from init_project import project_paths
from preprocess import (
    CROP_SIZE,
    crop_fixed,
    enhance,
    iter_source_images,
    load_grayscale,
)

# A blob counts as an empty hole when it is bright and roughly hole-sized.
BRIGHT_THRESHOLD = 200
MIN_HOLE_SIZE = 40
MAX_HOLE_SIZE = 160
MORPH_KERNEL_SIZE = 5

DEFAULT_MAX_PER_IMAGE = 5

BOX_COLOR = (0, 0, 255)  # red in BGR
BOX_WIDTH = 3
POINT_RADIUS = 5


def detect_empty_holes(
    gray: np.ndarray,
    threshold: int = BRIGHT_THRESHOLD,
    max_candidates: int = DEFAULT_MAX_PER_IMAGE,
) -> list[tuple[int, int, int]]:
    """Return up to ``max_candidates`` empty-hole centers, ranked by area.

    Each item is ``(center_x, center_y, area)``. Detection is a bright-pixel mask
    consolidated with a morphological close, then connected components filtered to
    a fixed hole-sized bounding-box window.
    """
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

    candidates: list[tuple[int, int, int]] = []
    for index in range(1, count):  # skip label 0 (background)
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if not (MIN_HOLE_SIZE <= width <= MAX_HOLE_SIZE):
            continue
        if not (MIN_HOLE_SIZE <= height <= MAX_HOLE_SIZE):
            continue
        cx, cy = centroids[index]
        candidates.append((int(round(cx)), int(round(cy)), area))

    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates[:max_candidates]


def crop_bounds(cx: int, cy: int, image_shape: tuple[int, int], size: int = CROP_SIZE) -> tuple[int, int, int, int]:
    """The 180x180 crop window around (cx, cy), clipped for drawing on the frame."""
    height, width = image_shape
    half = size // 2
    left = max(0, cx - half)
    top = max(0, cy - half)
    right = min(width - 1, cx - half + size - 1)
    bottom = min(height - 1, cy - half + size - 1)
    return left, top, right, bottom


def annotate_frame(gray: np.ndarray, candidates: list[tuple[int, int, int]]) -> np.ndarray:
    """Brighten the full frame and draw each kept candidate's crop window."""
    brightened = enhance(gray, method="global_stretch")
    annotated = cv2.cvtColor(brightened, cv2.COLOR_GRAY2BGR)
    for rank, (cx, cy, _area) in enumerate(candidates, start=1):
        left, top, right, bottom = crop_bounds(cx, cy, gray.shape)
        cv2.rectangle(annotated, (left, top), (right, bottom), BOX_COLOR, BOX_WIDTH)
        cv2.circle(annotated, (cx, cy), POINT_RADIUS, BOX_COLOR, -1)
        cv2.putText(
            annotated,
            str(rank),
            (left, max(24, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            BOX_COLOR,
            2,
        )
    return annotated


def process_frame(
    path: Path,
    box_dir: Path,
    raw_dir: Path,
    stretch_dir: Path,
    threshold: int,
    max_candidates: int,
) -> int:
    """Detect, box, crop and enhance one raw frame. Returns candidates kept."""
    gray = load_grayscale(path)
    candidates = detect_empty_holes(gray, threshold=threshold, max_candidates=max_candidates)
    if not candidates:
        return 0

    cv2.imwrite(str(box_dir / f"{path.stem}.jpg"), annotate_frame(gray, candidates))

    for rank, (cx, cy, _area) in enumerate(candidates, start=1):
        crop = crop_fixed(gray, cx, cy)
        name = f"{path.stem}_empty{rank:02d}_x{cx}_y{cy}.png"
        cv2.imwrite(str(raw_dir / name), crop)
        cv2.imwrite(str(stretch_dir / name), enhance(crop, method="global_stretch"))
    return len(candidates)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "project",
        help="Project name. Reads data/raw/<project>/ and writes data/processed/<project>/empty/.",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=DEFAULT_MAX_PER_IMAGE,
        help=f"Top-N empty holes to keep per raw frame. Default: {DEFAULT_MAX_PER_IMAGE}",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=BRIGHT_THRESHOLD,
        help=f"Brightness cutoff for the empty-hole mask. Default: {BRIGHT_THRESHOLD}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir, output_dir = project_paths(args.project)
    if not data_dir.is_dir():
        raise SystemExit(
            f"Project data folder does not exist: {data_dir}. "
            f"Run: python scripts/preprocess/init_project.py {args.project}"
        )

    empty_root = output_dir / "empty"
    box_dir = empty_root / "box"
    raw_dir = empty_root / "raw"
    stretch_dir = empty_root / "global_stretch"
    for directory in (box_dir, raw_dir, stretch_dir):
        directory.mkdir(parents=True, exist_ok=True)

    paths = iter_source_images(data_dir)
    if not paths:
        raise SystemExit(f"No images found in {data_dir}")

    total = 0
    for index, path in enumerate(paths, start=1):
        kept = process_frame(path, box_dir, raw_dir, stretch_dir, args.threshold, args.max)
        total += kept
        if index == 1 or index == len(paths) or index % 25 == 0:
            print(f"[empty] {index}/{len(paths)}: {path.name} -> {kept} candidate(s)", flush=True)

    print(f"Detected {total} empty-hole crop(s) across {len(paths)} frame(s) to {empty_root}")


if __name__ == "__main__":
    main()
