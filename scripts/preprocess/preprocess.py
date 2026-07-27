"""Crop and enhance every raw frame belonging to one initialized project."""

from __future__ import annotations

import argparse
import math
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    IMAGE_EXTENSIONS,
    create_staging_directory,
    default_workspace_root,
    install_directories,
    require_project,
)


# User-adjustable preprocessing defaults. CLI flags may override these values.
CROP_SIZE = 180
CENTER_OFFSET_X = 35
CENTER_OFFSET_Y = 30
DEFAULT_METHOD = "global_stretch"
DRAW_BBOX = False
DETECT_EMPTY_HOLES = True

EMPTY_BRIGHT_THRESHOLD = 200
EMPTY_MIN_HOLE_SIZE = 40
EMPTY_MAX_HOLE_SIZE = 160
EMPTY_MORPH_KERNEL_SIZE = 5
EMPTY_MAX_PER_IMAGE = 5
EMPTY_HOLE_RATIO = 0.1
EMPTY_SELECTION_SEED = 42

REGION_PATCH_FRAC = 1.0 / 3.0
REGION_LOW_PERCENTILE = 1.0
REGION_HIGH_PERCENTILE = 99.0
GAMMA = 0.6
GLOBAL_LOW_PERCENTILE = 1.0
GLOBAL_HIGH_PERCENTILE = 99.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID = (8, 8)

BBOX_COLOR = (0, 0, 255)
BBOX_EMPTY_COLOR = (0, 255, 255)
BBOX_WIDTH = 3
BBOX_POINT_RADIUS = 5

FILENAME_PATTERN = re.compile(
    r"(?P<date>\d{8})_"
    r"(?P<time>\d{6})_"
    r"(?P<micro>\d{6})_"
    r"x(?P<x>\d+)_"
    r"y(?P<y>\d+)_"
    r"w(?P<w>\d+)_"
    r"h(?P<h>\d+)_"
    r"needle(?P<needle>\d+)_"
    r"hole(?P<hole>\d+)"
)


@dataclass(frozen=True)
class EmptyHoleCandidate:
    """One bright connected component selected as an empty-hole crop center."""

    center_x: int
    center_y: int
    area: int


def detect_empty_holes(
    image_gray: np.ndarray,
    *,
    threshold: int = EMPTY_BRIGHT_THRESHOLD,
    min_size: int = EMPTY_MIN_HOLE_SIZE,
    max_size: int = EMPTY_MAX_HOLE_SIZE,
    morph_kernel_size: int = EMPTY_MORPH_KERNEL_SIZE,
    max_candidates: int = EMPTY_MAX_PER_IMAGE,
) -> list[EmptyHoleCandidate]:
    """Find bright hole-sized regions in a raw grayscale frame."""

    if image_gray.ndim != 2:
        raise ValueError("Empty-hole detection requires a grayscale image")
    if not 0 <= threshold <= 255:
        raise ValueError("Empty-hole threshold must be between 0 and 255")
    if min_size <= 0 or max_size < min_size:
        raise ValueError("Empty-hole sizes must satisfy 0 < min_size <= max_size")
    if morph_kernel_size <= 0:
        raise ValueError("Empty-hole morphology kernel size must be positive")
    if max_candidates < 0:
        raise ValueError("Maximum empty holes per image cannot be negative")
    if max_candidates == 0:
        return []

    _, bright = cv2.threshold(image_gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (morph_kernel_size, morph_kernel_size),
    )
    closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

    candidates: list[EmptyHoleCandidate] = []
    for component in range(1, component_count):
        width = int(stats[component, cv2.CC_STAT_WIDTH])
        height = int(stats[component, cv2.CC_STAT_HEIGHT])
        if not (min_size <= width <= max_size and min_size <= height <= max_size):
            continue
        center_x = int(round(float(centroids[component, 0])))
        center_y = int(round(float(centroids[component, 1])))
        candidates.append(
            EmptyHoleCandidate(
                center_x=center_x,
                center_y=center_y,
                area=int(stats[component, cv2.CC_STAT_AREA]),
            )
        )

    candidates.sort(key=lambda candidate: (-candidate.area, candidate.center_y, candidate.center_x))
    return candidates[:max_candidates]


def parse_center(filename: str) -> tuple[int, int, dict[str, int]]:
    stem = Path(filename).stem
    match = FILENAME_PATTERN.fullmatch(stem)
    if match is None:
        raise ValueError(f"Filename does not match expected metadata format: {filename}")
    metadata = {key: int(value) for key, value in match.groupdict().items()}
    return metadata["x"], metadata["y"], metadata


def resolve_crop_center(x: int, y: int) -> tuple[int, int]:
    return x + CENTER_OFFSET_X, y + CENTER_OFFSET_Y


def crop_fixed(image: np.ndarray, cx: int, cy: int, size: int = CROP_SIZE) -> np.ndarray:
    half = size // 2
    left, top = cx - half, cy - half
    right, bottom = left + size, top + size
    height, width = image.shape[:2]

    src_left, src_top = max(0, left), max(0, top)
    src_right, src_bottom = min(width, right), min(height, bottom)
    crop = image[src_top:src_bottom, src_left:src_right]
    if crop.size == 0:
        raise ValueError(f"Crop center ({cx}, {cy}) is outside image bounds {width}x{height}")

    pad_left, pad_top = src_left - left, src_top - top
    pad_right, pad_bottom = right - src_right, bottom - src_bottom
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE,
        )
    return crop


def _central_patch(crop: np.ndarray, frac: float = REGION_PATCH_FRAC) -> np.ndarray:
    height, width = crop.shape[:2]
    half_h = max(1, int(height * frac / 2.0))
    half_w = max(1, int(width * frac / 2.0))
    cy, cx = height // 2, width // 2
    return crop[cy - half_h : cy + half_h, cx - half_w : cx + half_w]


def _stretch(image: np.ndarray, low_value: float, high_value: float) -> np.ndarray:
    if high_value <= low_value:
        return image.copy()
    scaled = (image.astype(np.float32) - low_value) * (255.0 / (high_value - low_value))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def enhance_region_norm(crop: np.ndarray) -> np.ndarray:
    patch = _central_patch(crop)
    return _stretch(
        crop,
        float(np.percentile(patch, REGION_LOW_PERCENTILE)),
        float(np.percentile(patch, REGION_HIGH_PERCENTILE)),
    )


def enhance_gamma(crop: np.ndarray) -> np.ndarray:
    values = crop.astype(np.float32) / 255.0
    return np.clip(np.power(values, GAMMA) * 255.0, 0, 255).astype(np.uint8)


def enhance_global_stretch(crop: np.ndarray) -> np.ndarray:
    return _stretch(
        crop,
        float(np.percentile(crop, GLOBAL_LOW_PERCENTILE)),
        float(np.percentile(crop, GLOBAL_HIGH_PERCENTILE)),
    )


def enhance_clahe(crop: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID)
    return clahe.apply(crop)


ENHANCERS = {
    "region_norm": enhance_region_norm,
    "gamma": enhance_gamma,
    "global_stretch": enhance_global_stretch,
    "clahe": enhance_clahe,
}


def enhance(crop: np.ndarray, method: str = DEFAULT_METHOD) -> np.ndarray:
    try:
        enhancer = ENHANCERS[method]
    except KeyError:
        raise ValueError(f"Unknown enhancement method {method!r}; choose from {sorted(ENHANCERS)}") from None
    return enhancer(crop)


def preprocess(
    image_gray: np.ndarray,
    cx: int,
    cy: int,
    method: str = DEFAULT_METHOD,
    size: int = CROP_SIZE,
) -> np.ndarray:
    return enhance(crop_fixed(image_gray, cx, cy, size), method)


def load_grayscale(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def iter_source_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _draw_crop_window(
    image: np.ndarray,
    cx: int,
    cy: int,
    color: tuple[int, int, int],
) -> None:
    height, width = image.shape[:2]
    half = CROP_SIZE // 2
    left, top = max(0, cx - half), max(0, cy - half)
    right = min(width - 1, cx - half + CROP_SIZE - 1)
    bottom = min(height - 1, cy - half + CROP_SIZE - 1)
    cv2.rectangle(image, (left, top), (right, bottom), color, BBOX_WIDTH)
    cv2.circle(
        image,
        (min(max(cx, 0), width - 1), min(max(cy, 0), height - 1)),
        BBOX_POINT_RADIUS,
        color,
        -1,
    )


def annotate_crop_window(
    image_gray: np.ndarray,
    cx: int,
    cy: int,
    empty_candidates: Sequence[EmptyHoleCandidate] = (),
) -> np.ndarray:
    annotated = cv2.cvtColor(enhance_global_stretch(image_gray), cv2.COLOR_GRAY2BGR)
    _draw_crop_window(annotated, cx, cy, BBOX_COLOR)
    for candidate in empty_candidates:
        _draw_crop_window(
            annotated,
            candidate.center_x,
            candidate.center_y,
            BBOX_EMPTY_COLOR,
        )
    return annotated


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write image: {path}")


def preflight_sources(raw_dir: Path) -> list[tuple[Path, int, int]]:
    source_paths = iter_source_images(raw_dir)
    if not source_paths:
        raise FileNotFoundError(f"No raw images found in {raw_dir}")

    seen: set[str] = set()
    planned: list[tuple[Path, int, int]] = []
    for path in source_paths:
        if path.stem in seen:
            raise ValueError(f"Duplicate raw image stem: {path.stem}")
        seen.add(path.stem)
        x, y, _ = parse_center(path.name)
        cx, cy = resolve_crop_center(x, y)
        planned.append((path, cx, cy))
    return planned


def process_project(
    workspace_root: Path,
    project: str,
    method: str,
    draw_bbox: bool,
    *,
    detect_empty: bool = DETECT_EMPTY_HOLES,
    empty_threshold: int = EMPTY_BRIGHT_THRESHOLD,
    empty_min_size: int = EMPTY_MIN_HOLE_SIZE,
    empty_max_size: int = EMPTY_MAX_HOLE_SIZE,
    empty_morph_kernel: int = EMPTY_MORPH_KERNEL_SIZE,
    max_empty_per_image: int = EMPTY_MAX_PER_IMAGE,
    empty_ratio: float = EMPTY_HOLE_RATIO,
    empty_seed: int = EMPTY_SELECTION_SEED,
) -> tuple[int, int]:
    paths = require_project(workspace_root, project)
    planned = preflight_sources(paths.raw)
    if not 0.0 <= empty_ratio <= 1.0:
        raise ValueError("Empty-hole ratio must be between 0.0 and 1.0")
    stage_root = create_staging_directory(paths.data, "preprocess-stage")
    stage_crop = stage_root / "crop"
    stage_enhance = stage_root / "crop_enhance"
    stage_bbox = stage_root / "bbox"
    stage_crop.mkdir()
    stage_enhance.mkdir()
    if draw_bbox:
        stage_bbox.mkdir()

    output_names: set[str] = set()
    empty_count = 0
    detected_empty: list[tuple[Path, EmptyHoleCandidate]] = []
    try:
        for index, (source, cx, cy) in enumerate(planned, start=1):
            image = load_grayscale(source)
            crop = crop_fixed(image, cx, cy)
            output_name = f"{source.stem}.png"
            if output_name in output_names:
                raise ValueError(f"Generated output filename collision: {output_name}")
            output_names.add(output_name)
            _write_image(stage_crop / output_name, crop)
            _write_image(stage_enhance / output_name, enhance(crop, method))

            if detect_empty:
                detected_empty.extend(
                    (source, candidate)
                    for candidate in detect_empty_holes(
                        image,
                        threshold=empty_threshold,
                        min_size=empty_min_size,
                        max_size=empty_max_size,
                        morph_kernel_size=empty_morph_kernel,
                        max_candidates=max_empty_per_image,
                    )
                )
            if index == 1 or index == len(planned) or index % 25 == 0:
                print(f"[preprocess] {index}/{len(planned)}", flush=True)

        empty_quota = math.floor(len(planned) * empty_ratio) if detect_empty else 0
        selection_count = min(empty_quota, len(detected_empty))
        selected_empty = random.Random(empty_seed).sample(detected_empty, selection_count)
        selected_by_source: dict[Path, list[EmptyHoleCandidate]] = {}
        for source, candidate in selected_empty:
            selected_by_source.setdefault(source, []).append(candidate)
        for candidates in selected_by_source.values():
            candidates.sort(key=lambda candidate: (-candidate.area, candidate.center_y, candidate.center_x))

        if detect_empty:
            print(
                f"[empty] detected {len(detected_empty)} candidate(s); selected "
                f"{selection_count}/{empty_quota} allowed by ratio {empty_ratio:g}",
                flush=True,
            )

        for source, cx, cy in planned:
            empty_candidates = selected_by_source.get(source, [])
            if not empty_candidates and not draw_bbox:
                continue
            image = load_grayscale(source)
            for candidate_index, candidate in enumerate(empty_candidates, start=1):
                empty_name = (
                    f"{source.stem}_empty{candidate_index:02d}_"
                    f"x{candidate.center_x}_y{candidate.center_y}.png"
                )
                if empty_name in output_names:
                    raise ValueError(f"Generated output filename collision: {empty_name}")
                output_names.add(empty_name)
                empty_crop = crop_fixed(image, candidate.center_x, candidate.center_y)
                _write_image(stage_crop / empty_name, empty_crop)
                _write_image(stage_enhance / empty_name, enhance(empty_crop, method))
                empty_count += 1
            if draw_bbox:
                _write_image(
                    stage_bbox / f"{source.stem}.png",
                    annotate_crop_window(image, cx, cy, empty_candidates),
                )

        replacements = {paths.crop: stage_crop, paths.crop_enhance: stage_enhance}
        if draw_bbox:
            replacements[paths.bbox] = stage_bbox
        install_directories(replacements)
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    else:
        shutil.rmtree(stage_root, ignore_errors=True)
    return len(planned), empty_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Initialized project name.")
    parser.add_argument("--method", choices=sorted(ENHANCERS), default=DEFAULT_METHOD)
    parser.add_argument("--bbox", action=argparse.BooleanOptionalAction, default=DRAW_BBOX)
    parser.add_argument(
        "--empty-holes",
        action=argparse.BooleanOptionalAction,
        default=DETECT_EMPTY_HOLES,
        help="Detect bright empty holes and add their crops to both output folders (default: enabled).",
    )
    parser.add_argument("--empty-threshold", type=int, default=EMPTY_BRIGHT_THRESHOLD)
    parser.add_argument("--empty-min-size", type=int, default=EMPTY_MIN_HOLE_SIZE)
    parser.add_argument("--empty-max-size", type=int, default=EMPTY_MAX_HOLE_SIZE)
    parser.add_argument("--empty-morph-kernel", type=int, default=EMPTY_MORPH_KERNEL_SIZE)
    parser.add_argument("--max-empty-per-image", type=int, default=EMPTY_MAX_PER_IMAGE)
    parser.add_argument(
        "--empty-ratio",
        type=float,
        default=EMPTY_HOLE_RATIO,
        help="Maximum selected empty crops divided by raw image count (default: 0.1).",
    )
    parser.add_argument("--empty-seed", type=int, default=EMPTY_SELECTION_SEED)
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count, empty_count = process_project(
        args.workspace_root,
        args.project,
        args.method,
        args.bbox,
        detect_empty=args.empty_holes,
        empty_threshold=args.empty_threshold,
        empty_min_size=args.empty_min_size,
        empty_max_size=args.empty_max_size,
        empty_morph_kernel=args.empty_morph_kernel,
        max_empty_per_image=args.max_empty_per_image,
        empty_ratio=args.empty_ratio,
        empty_seed=args.empty_seed,
    )
    paths = require_project(args.workspace_root, args.project)
    print(
        f"Processed {count} raw image(s) and added {empty_count} empty-hole crop(s) "
        f"to {paths.crop} and {paths.crop_enhance}"
    )
    if args.bbox:
        print(f"Crop-window previews written to {paths.bbox}")


if __name__ == "__main__":
    main()
