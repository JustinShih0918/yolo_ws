"""Visualize bounding-box centers in a prepared YOLO dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_project import IMAGE_EXTENSIONS, load_dataset_layout, resolve_data_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw YOLO bounding box centers onto dataset images.")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default=None, help="Project-name folder under data-root (data/<dataset>/...).")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/inspect/bbox_centers"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--marker-radius", type=int, default=6)
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--hide-boxes", action="store_true")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    workspace_root = args.workspace_root.resolve()
    data_root = resolve_data_root(workspace_root, args.data_root, args.dataset)
    output_dir = (workspace_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    return workspace_root, data_root, output_dir


def parse_label_line(raw_line: str) -> tuple[int, float, float, float, float]:
    values = raw_line.strip().split()
    if len(values) < 5:
        raise ValueError(f"Expected at least 5 fields in label line, got: {raw_line!r}")
    class_id = int(float(values[0]))
    x_center, y_center, width, height = (float(value) for value in values[1:5])
    return class_id, x_center, y_center, width, height


def normalized_box_to_pixels(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int, int, int]:
    center_x = round(x_center * image_width)
    center_y = round(y_center * image_height)
    box_width = width * image_width
    box_height = height * image_height
    left = round(center_x - (box_width / 2))
    top = round(center_y - (box_height / 2))
    right = round(center_x + (box_width / 2))
    bottom = round(center_y + (box_height / 2))
    return left, top, right, bottom, center_x, center_y


def draw_annotations(
    image_path: Path,
    label_path: Path,
    output_path: Path,
    marker_radius: int,
    line_width: int,
    hide_boxes: bool,
) -> int:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size

    label_count = 0
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        _, x_center, y_center, width, height = parse_label_line(line)
        left, top, right, bottom, center_x, center_y = normalized_box_to_pixels(
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height,
            image_width=image_width,
            image_height=image_height,
        )

        if not hide_boxes:
            draw.rectangle((left, top, right, bottom), outline="lime", width=line_width)

        draw.ellipse(
            (
                center_x - marker_radius,
                center_y - marker_radius,
                center_x + marker_radius,
                center_y + marker_radius,
            ),
            fill="red",
            outline="yellow",
            width=max(1, line_width - 1),
        )
        draw.line((center_x - marker_radius * 2, center_y, center_x + marker_radius * 2, center_y), fill="yellow", width=2)
        draw.line((center_x, center_y - marker_radius * 2, center_x, center_y + marker_radius * 2), fill="yellow", width=2)
        label_count += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return label_count


def iter_split_images(images_dir: Path) -> list[Path]:
    return sorted(path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def main() -> None:
    args = parse_args()
    workspace_root, data_root, output_dir = resolve_paths(args)
    layout = load_dataset_layout(workspace_root=workspace_root, data_root=data_root)
    split_layout = getattr(layout, args.split)

    images = iter_split_images(split_layout.images_dir)
    if args.limit is not None:
        images = images[: args.limit]

    if not images:
        raise FileNotFoundError(f"No images found in {split_layout.images_dir}")

    processed = 0
    skipped = 0
    for image_path in images:
        label_path = split_layout.labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            skipped += 1
            continue

        output_path = output_dir / args.split / image_path.name
        label_count = draw_annotations(
            image_path=image_path,
            label_path=label_path,
            output_path=output_path,
            marker_radius=args.marker_radius,
            line_width=args.line_width,
            hide_boxes=args.hide_boxes,
        )
        processed += 1
        print(f"Annotated {image_path.name} with {label_count} label(s) -> {output_path}")

    print(f"Done. Processed {processed} images, skipped {skipped} images without labels.")


if __name__ == "__main__":
    main()
