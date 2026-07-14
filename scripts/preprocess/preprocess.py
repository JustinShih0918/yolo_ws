"""Unified preprocessing pipeline for the pin-into-hole vision task.

This single module is both:

- a CLI batch tool that builds the training set from ``data/*.jpg``, and
- an importable library whose :func:`preprocess` runs the exact same transform
  on the edge device at inference time.

Keeping crop + brightening in one shared function guarantees that training and
inference see bitwise-identical inputs.

Pipeline: raw grayscale frame + hole center (cx, cy)  ->  fixed 180x180 crop
centered on the hole  ->  deterministic brightening  ->  180x180 uint8 image.

Reads raw images from ``data/raw/<project>/`` and writes artifacts under
``data/processed/<project>/`` (run ``init_project.py`` first to scaffold those folders).

Usage
-----
Batch (build the training set with the default method)::

    python scripts/preprocess/preprocess.py <project>

Preview all brightening methods side by side for a few images::

    python scripts/preprocess/preprocess.py <project> --preview
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from init_project import project_paths

CROP_SIZE = 180
# The filename (x, y) marks the detected needle center; the hole sits a fixed
# offset from it. Shift the crop center by this much so the hole is centered.
# The same offset must be applied to the detected center at inference time.
CENTER_OFFSET_X = 40
CENTER_OFFSET_Y = 50

# Fraction of the crop, measured from the center, used to gather brightness
# statistics for region_norm. 1/3 of 180 -> a central ~60x60 patch around the
# hole, so the contrast stretch is driven by the hole and not the black surround.
REGION_PATCH_FRAC = 1.0 / 3.0

# region_norm percentile bounds (computed on the central patch only).
REGION_LOW_PERCENTILE = 1.0
REGION_HIGH_PERCENTILE = 99.0

# Tuned global-method parameters (reused from the experiment scripts).
GAMMA = 0.6
GLOBAL_LOW_PERCENTILE = 1.0
GLOBAL_HIGH_PERCENTILE = 99.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID = (8, 8)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PREVIEW_SAMPLE_COUNT = 8
LABEL_BAND_HEIGHT = 16
PANEL_GAP = 6

# Filename metadata pattern, shared with lookup.py / detect_empty_hole_candidates.py.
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


def parse_center(filename: str) -> tuple[int, int, dict[str, int]]:
    """Return the hole center ``(x, y)`` and full metadata from a filename.

    Only used on the training/batch path; at inference the center is supplied by
    the detector instead.
    """
    stem = Path(filename).stem
    match = FILENAME_PATTERN.fullmatch(stem)
    if match is None:
        raise ValueError(f"Filename does not match expected format: {filename}")
    meta = {key: int(value) for key, value in match.groupdict().items() if value.isdigit()}
    return meta["x"], meta["y"], meta


def resolve_crop_center(x: int, y: int) -> tuple[int, int]:
    """Apply the fixed hole offset to a detected/label center.

    Used on both the training batch path and (by callers) at inference, so the
    crop is centered on the hole rather than the raw ``(x, y)`` marker.
    """
    return x + CENTER_OFFSET_X, y + CENTER_OFFSET_Y


def crop_fixed(image: np.ndarray, cx: int, cy: int, size: int = CROP_SIZE) -> np.ndarray:
    """Crop a ``size x size`` square centered on ``(cx, cy)``.

    The result is always exactly ``size x size``: if the center sits near an
    image border the crop is edge-padded so the hole stays centered.
    """
    half = size // 2
    left = cx - half
    top = cy - half
    right = left + size
    bottom = top + size

    height, width = image.shape[:2]

    # Clamp the readable region to the image, then pad back to full size.
    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(width, right)
    src_bottom = min(height, bottom)

    crop = image[src_top:src_bottom, src_left:src_right]

    pad_left = src_left - left
    pad_top = src_top - top
    pad_right = right - src_right
    pad_bottom = bottom - src_bottom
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
    """Return the central patch of a (centered-hole) crop for statistics."""
    height, width = crop.shape[:2]
    half_h = max(1, int(height * frac / 2.0))
    half_w = max(1, int(width * frac / 2.0))
    cy, cx = height // 2, width // 2
    return crop[cy - half_h : cy + half_h, cx - half_w : cx + half_w]


def _stretch(image: np.ndarray, low_value: float, high_value: float) -> np.ndarray:
    """Linearly map [low, high] -> [0, 255] with clipping."""
    if high_value <= low_value:
        return image.copy()
    scaled = (image.astype(np.float32) - low_value) * (255.0 / (high_value - low_value))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def enhance_region_norm(crop: np.ndarray) -> np.ndarray:
    """Contrast-stretch using percentiles taken from the central hole patch only.

    This is the key fix over global methods: statistics come from the hole, not
    the ~95%-black surround, so the dynamic range lands on the hole instead of
    amplifying background noise.
    """
    patch = _central_patch(crop)
    low_value = float(np.percentile(patch, REGION_LOW_PERCENTILE))
    high_value = float(np.percentile(patch, REGION_HIGH_PERCENTILE))
    return _stretch(crop, low_value, high_value)


def enhance_gamma(crop: np.ndarray) -> np.ndarray:
    """Global gamma brightening (gamma < 1 brightens). Reuses experiment logic."""
    values = crop.astype(np.float32) / 255.0
    adjusted = np.power(values, GAMMA) * 255.0
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def enhance_global_stretch(crop: np.ndarray) -> np.ndarray:
    """Robust percentile stretch over the whole crop (the old default)."""
    low_value = float(np.percentile(crop, GLOBAL_LOW_PERCENTILE))
    high_value = float(np.percentile(crop, GLOBAL_HIGH_PERCENTILE))
    return _stretch(crop, low_value, high_value)


def enhance_clahe(crop: np.ndarray) -> np.ndarray:
    """CLAHE over the whole crop."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID)
    return clahe.apply(crop)


# Registry so the CLI --method and the preview can iterate the same set.
ENHANCERS = {
    "region_norm": enhance_region_norm,
    "gamma": enhance_gamma,
    "global_stretch": enhance_global_stretch,
    "clahe": enhance_clahe,
}
DEFAULT_METHOD = "global_stretch"


def enhance(crop: np.ndarray, method: str = DEFAULT_METHOD) -> np.ndarray:
    """Apply a named brightening method to a crop."""
    try:
        enhancer = ENHANCERS[method]
    except KeyError:
        raise ValueError(f"Unknown method '{method}'. Choose from {sorted(ENHANCERS)}") from None
    return enhancer(crop)


def preprocess(
    image_gray: np.ndarray,
    cx: int,
    cy: int,
    method: str = DEFAULT_METHOD,
    size: int = CROP_SIZE,
) -> np.ndarray:
    """The shared train/infer entry point: fixed crop + brightening.

    ``image_gray`` is a single-channel uint8 array. Returns a ``size x size``
    uint8 array. Deterministic: identical inputs yield identical outputs.
    """
    crop = crop_fixed(image_gray, cx, cy, size)
    return enhance(crop, method)


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image from disk as a single-channel uint8 array."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def _build_panel(image: np.ndarray, label: str) -> Image.Image:
    base = Image.fromarray(image, mode="L").convert("RGB")
    panel = Image.new("RGB", (base.width, base.height + LABEL_BAND_HEIGHT), "white")
    panel.paste(base, (0, 0))
    ImageDraw.Draw(panel).text((4, base.height + 2), label, fill="black")
    return panel


def build_comparison_strip(crop: np.ndarray) -> Image.Image:
    """Side-by-side strip: original crop then every enhancement method."""
    panels = [_build_panel(crop, "orig-crop")]
    panels.extend(_build_panel(fn(crop), name) for name, fn in ENHANCERS.items())

    total_width = sum(panel.width for panel in panels) + PANEL_GAP * (len(panels) - 1)
    max_height = max(panel.height for panel in panels)
    strip = Image.new("RGB", (total_width, max_height), "white")
    x_offset = 0
    for panel in panels:
        strip.paste(panel, (x_offset, 0))
        x_offset += panel.width + PANEL_GAP
    return strip


def iter_source_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def run_batch(input_dir: Path, output_dir: Path, method: str) -> int:
    """Write two datasets per image: the raw crop and the enhanced crop.

    ``output_dir/raw/<stem>.png``      -> fixed crop, no brightening
    ``output_dir/<method>/<stem>.png`` -> fixed crop + brightening
    """
    raw_dir = output_dir / "raw"
    enhanced_dir = output_dir / method
    raw_dir.mkdir(parents=True, exist_ok=True)
    enhanced_dir.mkdir(parents=True, exist_ok=True)

    paths = iter_source_images(input_dir)
    for index, path in enumerate(paths, start=1):
        x, y, _ = parse_center(path.name)
        cx, cy = resolve_crop_center(x, y)
        image = load_grayscale(path)

        crop = crop_fixed(image, cx, cy)
        Image.fromarray(crop, mode="L").save(raw_dir / f"{path.stem}.png")
        Image.fromarray(enhance(crop, method), mode="L").save(enhanced_dir / f"{path.stem}.png")

        if index == 1 or index == len(paths) or index % 20 == 0:
            print(f"[preprocess] {index}/{len(paths)}", flush=True)
    return len(paths)


def run_preview(input_dir: Path, preview_dir: Path, sample_count: int) -> int:
    preview_dir.mkdir(parents=True, exist_ok=True)
    paths = iter_source_images(input_dir)[:sample_count]
    for path in paths:
        x, y, _ = parse_center(path.name)
        cx, cy = resolve_crop_center(x, y)
        crop = crop_fixed(load_grayscale(path), cx, cy)
        build_comparison_strip(crop).save(preview_dir / f"{path.stem}.png")
    return len(paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project",
        help="Project name. Reads data/raw/<project>/ and writes data/processed/<project>/.",
    )
    parser.add_argument(
        "--method",
        choices=sorted(ENHANCERS),
        default=DEFAULT_METHOD,
        help=f"Brightening method for batch output. Default: {DEFAULT_METHOD}",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Write side-by-side method comparison strips instead of the batch output.",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=PREVIEW_SAMPLE_COUNT,
        help=f"Number of images to preview. Default: {PREVIEW_SAMPLE_COUNT}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir, output_dir = project_paths(args.project)
    if not data_dir.is_dir():
        raise NotADirectoryError(
            f"Project data folder does not exist: {data_dir}. "
            f"Run: python scripts/preprocess/init_project.py {args.project}"
        )

    if args.preview:
        preview_dir = output_dir / "preprocess_preview"
        count = run_preview(data_dir, preview_dir, args.preview_count)
        print(f"Saved {count} comparison strip(s) to {preview_dir}")
        return

    preprocessed_dir = output_dir / "preprocessed"
    count = run_batch(data_dir, preprocessed_dir, args.method)
    print(
        f"Preprocessed {count} image(s) to {preprocessed_dir}: "
        f"raw crops in 'raw/', enhanced crops in '{args.method}/'"
    )


if __name__ == "__main__":
    main()
