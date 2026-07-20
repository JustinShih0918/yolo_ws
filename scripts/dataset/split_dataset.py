"""Split paired training images and labels into validation and test sets."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from yolo_project import IMAGE_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split paired train images and labels into validation and test folders."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default=None, help="Project-name folder under data-root (data/<dataset>/...).")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them out of train.")
    parser.add_argument(
        "--allow-nonempty-dest",
        action="store_true",
        help="Allow val/test folders that already contain files.",
    )
    parser.add_argument("--execute", action="store_true", help="Apply the split instead of printing a plan.")
    return parser.parse_args()


def collect_train_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    labels_by_stem = {path.stem: path for path in labels_dir.glob("*.txt")}
    pairs: list[tuple[Path, Path]] = []

    for image_path in sorted(path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
        label_path = labels_by_stem.get(image_path.stem)
        if label_path is None:
            raise FileNotFoundError(f"Missing label for train image: {image_path.name}")
        pairs.append((image_path, label_path))

    return pairs


def ensure_empty_or_missing(directory: Path, allow_nonempty: bool) -> None:
    if not directory.exists():
        return
    if allow_nonempty:
        return
    if any(directory.iterdir()):
        raise ValueError(f"Destination directory is not empty: {directory}")


def move_or_copy_pair(image_path: Path, label_path: Path, destination_images_dir: Path, destination_labels_dir: Path, copy_files: bool) -> None:
    image_target = destination_images_dir / image_path.name
    label_target = destination_labels_dir / label_path.name
    if copy_files:
        shutil.copy2(image_path, image_target)
        shutil.copy2(label_path, label_target)
        return

    shutil.move(str(image_path), image_target)
    shutil.move(str(label_path), label_target)


def main() -> None:
    args = parse_args()

    if args.val_ratio < 0 or args.test_ratio < 0:
        raise ValueError("Split ratios must be non-negative")
    if args.val_ratio + args.test_ratio >= 1:
        raise ValueError("val-ratio + test-ratio must be less than 1")

    data_root = (args.data_root / args.dataset if args.dataset else args.data_root).resolve()
    train_images_dir = data_root / args.train_split / "images"
    train_labels_dir = data_root / args.train_split / "labels"
    val_images_dir = data_root / args.val_split / "images"
    val_labels_dir = data_root / args.val_split / "labels"
    test_images_dir = data_root / args.test_split / "images"
    test_labels_dir = data_root / args.test_split / "labels"

    if not train_images_dir.exists() or not train_labels_dir.exists():
        raise FileNotFoundError("Train images/labels directories were not found")

    ensure_empty_or_missing(val_images_dir, args.allow_nonempty_dest)
    ensure_empty_or_missing(val_labels_dir, args.allow_nonempty_dest)
    ensure_empty_or_missing(test_images_dir, args.allow_nonempty_dest)
    ensure_empty_or_missing(test_labels_dir, args.allow_nonempty_dest)

    pairs = collect_train_pairs(train_images_dir, train_labels_dir)
    total = len(pairs)

    shuffled_pairs = pairs[:]
    random.Random(args.seed).shuffle(shuffled_pairs)

    val_count = int(total * args.val_ratio)
    test_count = int(total * args.test_ratio)
    val_pairs = shuffled_pairs[:val_count]
    test_pairs = shuffled_pairs[val_count : val_count + test_count]

    print(f"Train pairs available: {total}")
    print(f"Validation pairs to {'copy' if args.copy else 'move'}: {len(val_pairs)}")
    print(f"Test pairs to {'copy' if args.copy else 'move'}: {len(test_pairs)}")
    print(f"Train pairs remaining after split: {total - len(val_pairs) - len(test_pairs) if not args.copy else total}")

    if not args.execute:
        return

    val_images_dir.mkdir(parents=True, exist_ok=True)
    val_labels_dir.mkdir(parents=True, exist_ok=True)
    test_images_dir.mkdir(parents=True, exist_ok=True)
    test_labels_dir.mkdir(parents=True, exist_ok=True)

    for image_path, label_path in val_pairs:
        move_or_copy_pair(image_path, label_path, val_images_dir, val_labels_dir, args.copy)
    for image_path, label_path in test_pairs:
        move_or_copy_pair(image_path, label_path, test_images_dir, test_labels_dir, args.copy)

    print(f"Updated validation split at {val_images_dir.parent}")
    print(f"Updated test split at {test_images_dir.parent}")


if __name__ == "__main__":
    main()
