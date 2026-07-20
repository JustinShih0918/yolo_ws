"""Import a CVAT YOLO export into a prepared workspace dataset."""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and import a CVAT YOLO export into the workspace dataset layout."
    )
    parser.add_argument("--export-root", type=Path, default=Path("tmp"))
    parser.add_argument("--images-source", type=Path, help="Directory containing the raw image files.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default=None, help="Project-name folder under data-root (data/<dataset>/...).")
    parser.add_argument("--split", default="train")
    parser.add_argument("--execute", action="store_true", help="Copy files instead of only printing a summary.")
    parser.add_argument(
        "--write-empty-labels-for-missing",
        action="store_true",
        help="Create empty label files for listed images that do not have an exported label.",
    )
    return parser.parse_args()


def read_nonempty_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_image_index(images_source: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in images_source.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index[path.stem].append(path)
    return index


def resolve_unique_matches(index: dict[str, list[Path]], basenames: list[str]) -> tuple[dict[str, Path], dict[str, list[Path]], list[str]]:
    resolved: dict[str, Path] = {}
    ambiguous: dict[str, list[Path]] = {}
    missing: list[str] = []

    for basename in basenames:
        matches = index.get(basename, [])
        if not matches:
            missing.append(basename)
            continue
        if len(matches) > 1:
            ambiguous[basename] = sorted(matches)
            continue
        resolved[basename] = matches[0]

    return resolved, ambiguous, missing


def main() -> None:
    args = parse_args()

    export_root = args.export_root.resolve()
    data_root = (args.data_root / args.dataset if args.dataset else args.data_root).resolve()
    list_path = export_root / f"{args.split}.txt"
    labels_dir = export_root / "labels" / args.split
    metadata_path = export_root / "data.yaml"

    if not list_path.exists():
        raise FileNotFoundError(f"Could not find split list: {list_path}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Could not find label directory: {labels_dir}")

    listed_paths = read_nonempty_lines(list_path)
    basenames = [Path(path_str).stem for path_str in listed_paths]

    existing_label_paths = sorted(labels_dir.glob("*.txt"))
    label_map = {path.stem: path for path in existing_label_paths}
    missing_labels = sorted(basename for basename in basenames if basename not in label_map)
    orphan_labels = sorted(path.stem for path in existing_label_paths if path.stem not in set(basenames))

    resolved_images: dict[str, Path] = {}
    ambiguous_images: dict[str, list[Path]] = {}
    missing_images: list[str] = []

    if args.images_source:
        images_source = args.images_source.resolve()
        if not images_source.exists():
            raise FileNotFoundError(f"Could not find image source directory: {images_source}")
        image_index = build_image_index(images_source)
        resolved_images, ambiguous_images, missing_images = resolve_unique_matches(image_index, basenames)

    print(f"Export root: {export_root}")
    print(f"Split: {args.split}")
    print(f"Listed images: {len(basenames)}")
    print(f"Exported labels: {len(existing_label_paths)}")
    print(f"Missing labels for listed images: {len(missing_labels)}")
    if missing_labels:
        print("Sample missing labels:")
        for basename in missing_labels[:10]:
            print(f"  - {basename}")
    if orphan_labels:
        print(f"Orphan labels not present in {list_path.name}: {len(orphan_labels)}")

    if args.images_source:
        print(f"Matched raw images: {len(resolved_images)}")
        print(f"Missing raw images: {len(missing_images)}")
        print(f"Ambiguous raw images: {len(ambiguous_images)}")
        if missing_images:
            print("Sample missing raw images:")
            for basename in missing_images[:10]:
                print(f"  - {basename}")
        if ambiguous_images:
            print("Sample ambiguous raw images:")
            for basename, matches in list(ambiguous_images.items())[:10]:
                print(f"  - {basename}")
                for match in matches:
                    print(f"      {match}")

    if not args.execute:
        return

    if not args.images_source:
        raise ValueError("--images-source is required when --execute is set")
    if missing_images:
        raise ValueError("Cannot import because some listed images were not found in --images-source")
    if ambiguous_images:
        raise ValueError("Cannot import because some listed images have multiple matches in --images-source")

    destination_images_dir = data_root / args.split / "images"
    destination_labels_dir = data_root / args.split / "labels"
    destination_images_dir.mkdir(parents=True, exist_ok=True)
    destination_labels_dir.mkdir(parents=True, exist_ok=True)

    if metadata_path.exists():
        shutil.copy2(metadata_path, data_root / "data.yaml")

    for basename in basenames:
        source_image = resolved_images[basename]
        shutil.copy2(source_image, destination_images_dir / source_image.name)

        label_path = label_map.get(basename)
        destination_label_path = destination_labels_dir / f"{basename}.txt"
        if label_path is not None:
            shutil.copy2(label_path, destination_label_path)
        elif args.write_empty_labels_for_missing:
            destination_label_path.write_text("", encoding="utf-8")

    print(f"Imported images into {destination_images_dir}")
    print(f"Imported labels into {destination_labels_dir}")
    if metadata_path.exists():
        print(f"Copied class metadata to {data_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
