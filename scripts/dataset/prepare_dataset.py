"""Validate a YOLO dataset layout and regenerate its dataset YAML."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_project import (
    DatasetLayout,
    collect_files,
    load_dataset_layout,
    resolve_data_root,
    resolve_dataset_yaml_path,
    summarize_layout,
    write_dataset_yaml,
    IMAGE_EXTENSIONS,
)


def create_background_labels(layout: DatasetLayout) -> int:
    """Create empty label files for images that have none.

    In the YOLO format an image with an empty ``.txt`` label file is treated as a
    background (negative) sample with no objects. This walks every split and writes
    a blank label for each image that is missing one so training tools no longer
    fail on unpaired images.

    Returns the total number of background label files created.
    """
    created = 0
    for split in (layout.train, layout.val, layout.test):
        images = collect_files(split.images_dir, IMAGE_EXTENSIONS)
        label_stems = {path.stem for path in collect_files(split.labels_dir, {".txt"})}

        missing = [image for image in images if image.stem not in label_stems]
        if not missing:
            continue

        split.labels_dir.mkdir(parents=True, exist_ok=True)
        for image in missing:
            (split.labels_dir / f"{image.stem}.txt").write_text("", encoding="utf-8")
            created += 1

        print(f"{split.name}: created {len(missing)} background labels for unpaired images")

    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve the current train/val/test layout and write dataset.yaml.")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default=None, help="Project-name folder under data-root (data/<dataset>/...).")
    parser.add_argument("--output", type=Path, default=None, help="Where to write dataset.yaml (defaults per dataset).")
    parser.add_argument(
        "--fill-background-labels",
        action="store_true",
        help="Create empty label files for images that have none (marks them as background samples).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace_root = args.workspace_root.resolve()
    data_root = resolve_data_root(workspace_root, args.data_root, args.dataset)
    output_path = resolve_dataset_yaml_path(workspace_root, data_root, args.output, args.dataset)

    layout = load_dataset_layout(workspace_root=workspace_root, data_root=data_root)

    if args.fill_background_labels:
        created = create_background_labels(layout)
        print(f"Created {created} background label file(s)")
        # Reload so the summary reflects the newly created labels.
        layout = load_dataset_layout(workspace_root=workspace_root, data_root=data_root)

    write_dataset_yaml(workspace_root=workspace_root, layout=layout, output_path=output_path)

    print(f"Wrote dataset config to {output_path}")
    for line in summarize_layout(layout):
        print(line)


if __name__ == "__main__":
    main()
