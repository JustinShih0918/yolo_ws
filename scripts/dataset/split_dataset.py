"""Create a deterministic random YOLO split from one project image folder."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    IMAGE_EXTENSIONS,
    SPLITS,
    create_staging_directory,
    default_workspace_root,
    index_by_stem,
    install_directories,
    parse_names,
    require_project,
    write_data_yaml,
)


# User-adjustable split defaults. CLI flags may override these values.
DEFAULT_IMAGE_TYPE = "crop_enhance"
DEFAULT_LABEL_IMAGE_TYPE = "crop_enhance"
DEFAULT_VAL_RATIO = 0.1
DEFAULT_TEST_RATIO = 0.1
DEFAULT_SEED = 42


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def validate_geometry(
    selected: dict[str, Path],
    label_basis: dict[str, Path],
    image_type: str,
    label_image_type: str,
) -> None:
    if image_type == label_image_type:
        return
    missing_basis = sorted(selected.keys() - label_basis.keys())
    if missing_basis:
        raise ValueError(
            f"Cannot validate label geometry: {len(missing_basis)} stem(s) are missing from "
            f"the declared label image type {label_image_type!r}; examples: {missing_basis[:10]}"
        )
    mismatches = [
        stem
        for stem, image_path in selected.items()
        if image_size(image_path) != image_size(label_basis[stem])
    ]
    if mismatches:
        raise ValueError(
            f"Image type {image_type!r} has different dimensions from label basis "
            f"{label_image_type!r} for {len(mismatches)} image(s); examples: {mismatches[:10]}"
        )


def build_assignments(stems: list[str], val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[str]]:
    shuffled = sorted(stems)
    random.Random(seed).shuffle(shuffled)
    test_count = int(len(shuffled) * test_ratio)
    val_count = int(len(shuffled) * val_ratio)
    return {
        "test": shuffled[:test_count],
        "val": shuffled[test_count : test_count + val_count],
        "train": shuffled[test_count + val_count :],
    }


def validate_ratios(val_ratio: float, test_ratio: float) -> None:
    if val_ratio < 0 or test_ratio < 0:
        raise ValueError("Validation and test ratios must be non-negative")
    if val_ratio + test_ratio >= 1:
        raise ValueError("Validation ratio plus test ratio must be less than one")


def split_project(
    workspace_root: Path,
    project: str,
    image_type: str = DEFAULT_IMAGE_TYPE,
    label_image_type: str = DEFAULT_LABEL_IMAGE_TYPE,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
    allow_missing_labels_as_background: bool = False,
    execute: bool = False,
) -> dict[str, list[str]]:
    validate_ratios(val_ratio, test_ratio)
    paths = require_project(workspace_root, project)
    source_dir = paths.image_folder(image_type)
    label_basis_dir = paths.image_folder(label_image_type)
    images = index_by_stem(source_dir, IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No images found in {source_dir}")
    labels = index_by_stem(paths.labels, {".txt"})
    missing_labels = sorted(images.keys() - labels.keys())
    orphan_labels = sorted(labels.keys() - images.keys())
    if orphan_labels:
        raise ValueError(
            f"Found {len(orphan_labels)} label(s) without {image_type} images; examples: {orphan_labels[:10]}"
        )
    if missing_labels and not allow_missing_labels_as_background:
        raise ValueError(
            f"Found {len(missing_labels)} image(s) without labels; examples: {missing_labels[:10]}. "
            "Use --allow-missing-labels-as-background only for confirmed negative images."
        )

    label_basis = index_by_stem(label_basis_dir, IMAGE_EXTENSIONS)
    validate_geometry(images, label_basis, image_type, label_image_type)
    assignments = build_assignments(list(images), val_ratio, test_ratio, seed)

    print(f"Project: {project}")
    print(f"Image type: {image_type}; label basis: {label_image_type}")
    print(f"Paired/labeled: {len(images) - len(missing_labels)}; backgrounds to create: {len(missing_labels)}")
    for split in SPLITS:
        print(f"{split}: {len(assignments[split])}")
    print("Mode: execute" if execute else "Mode: dry run (pass --execute to rebuild the dataset)")
    if not execute:
        return assignments

    names = parse_names(paths.data_yaml)
    stage_root = create_staging_directory(paths.data, "dataset-stage")
    try:
        write_data_yaml(stage_root / "data.yaml", paths.name, names)
        manifest_files: list[dict[str, str]] = []
        for split in SPLITS:
            images_dir = stage_root / split / "images"
            labels_dir = stage_root / split / "labels"
            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            for stem in assignments[split]:
                image_source = images[stem]
                image_target = images_dir / image_source.name
                label_target = labels_dir / f"{stem}.txt"
                shutil.copy2(image_source, image_target)
                if stem in labels:
                    shutil.copy2(labels[stem], label_target)
                else:
                    label_target.write_text("", encoding="utf-8")
                manifest_files.append(
                    {
                        "stem": stem,
                        "split": split,
                        "image": image_source.name,
                        "label": label_target.name,
                    }
                )

        manifest = {
            "version": 1,
            "project": paths.name,
            "image_type": image_type,
            "label_image_type": label_image_type,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "counts": {split: len(assignments[split]) for split in SPLITS},
            "background_labels_created": len(missing_labels),
            "files": manifest_files,
        }
        (stage_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        install_directories({paths.dataset: stage_root})
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise

    print(f"Dataset rebuilt at {paths.dataset}")
    return assignments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--image-type", default=DEFAULT_IMAGE_TYPE)
    parser.add_argument("--label-image-type", default=DEFAULT_LABEL_IMAGE_TYPE)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-missing-labels-as-background", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_project(
        workspace_root=args.workspace_root,
        project=args.project,
        image_type=args.image_type,
        label_image_type=args.label_image_type,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        allow_missing_labels_as_background=args.allow_missing_labels_as_background,
        execute=args.execute,
    )


if __name__ == "__main__":
    main()
