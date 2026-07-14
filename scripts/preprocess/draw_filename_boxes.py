from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from init_project import project_paths
from preprocess import (
    CENTER_OFFSET_X,
    CENTER_OFFSET_Y,
    CROP_SIZE,
    IMAGE_SUFFIXES,
    enhance,
    parse_center,
)

BOX_COLOR = "red"
BOX_WIDTH = 3
POINT_RADIUS = 5
DEFAULT_OFFSET_X = CENTER_OFFSET_X
DEFAULT_OFFSET_Y = CENTER_OFFSET_Y


def compute_bounds(image_size: tuple[int, int], x: int, y: int, size: int = CROP_SIZE) -> tuple[int, int, int, int]:
    image_width, image_height = image_size
    half = size // 2

    left = x - half
    top = y - half
    right = left + size
    bottom = top + size

    # Match preprocess.crop_fixed's crop window, clipped to visible image bounds.
    return (
        max(0, left),
        max(0, top),
        min(image_width - 1, right - 1),
        min(image_height - 1, bottom - 1),
    )


def draw_center_point(drawer: ImageDraw.ImageDraw, x: int, y: int, image_size: tuple[int, int]) -> None:
    image_width, image_height = image_size
    clamped_x = min(max(0, x), image_width - 1)
    clamped_y = min(max(0, y), image_height - 1)
    drawer.ellipse(
        (
            clamped_x - POINT_RADIUS,
            clamped_y - POINT_RADIUS,
            clamped_x + POINT_RADIUS,
            clamped_y + POINT_RADIUS,
        ),
        fill=BOX_COLOR,
        outline=BOX_COLOR,
    )


def iter_source_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def apply_center_offset(x: int, y: int, offset_x: int, offset_y: int) -> tuple[int, int]:
    return x + offset_x, y + offset_y


def annotate_image(path: Path, output_dir: Path, offset_x: int, offset_y: int) -> Path:
    x, y, _ = parse_center(path.name)
    shifted_x, shifted_y = apply_center_offset(x, y, offset_x, offset_y)

    with Image.open(path) as image:
        image_gray = np.array(image.convert("L"))
        brightened = enhance(image_gray, method="global_stretch")
        annotated = Image.fromarray(brightened, mode="L").convert("RGB")
        bounds = compute_bounds(annotated.size, shifted_x, shifted_y)
        drawer = ImageDraw.Draw(annotated)
        drawer.rectangle(bounds, outline=BOX_COLOR, width=BOX_WIDTH)
        draw_center_point(drawer, shifted_x, shifted_y, annotated.size)

        output_path = output_dir / path.name
        annotated.save(output_path)
        return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Brighten images and draw the preprocess region overlay.")
    parser.add_argument(
        "project",
        help="Project name. Reads data/raw/<project>/ and writes data/processed/<project>/box/.",
    )
    parser.add_argument("--offset-x", type=int, default=DEFAULT_OFFSET_X, help="Horizontal midpoint offset in pixels.")
    parser.add_argument("--offset-y", type=int, default=DEFAULT_OFFSET_Y, help="Vertical midpoint offset in pixels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir, output_dir = project_paths(args.project)
    if not data_dir.is_dir():
        raise SystemExit(
            f"Project data folder does not exist: {data_dir}. "
            f"Run: python scripts/preprocess/init_project.py {args.project}"
        )

    box_dir = output_dir / "box"
    box_dir.mkdir(parents=True, exist_ok=True)
    image_paths = iter_source_images(data_dir)

    if not image_paths:
        raise SystemExit(f"No images found in {data_dir}")

    written = 0
    for index, path in enumerate(image_paths, start=1):
        annotate_image(path, box_dir, args.offset_x, args.offset_y)
        written += 1
        if index == 1 or index == len(image_paths) or index % 25 == 0:
            print(f"Annotated {index}/{len(image_paths)}: {path.name}", flush=True)

    print(f"Applied midpoint offset: x={args.offset_x}, y={args.offset_y}", flush=True)
    print(f"Wrote {written} boxed images to {box_dir}", flush=True)


if __name__ == "__main__":
    main()
