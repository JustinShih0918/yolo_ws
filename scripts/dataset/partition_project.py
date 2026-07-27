"""Partition one initialized project into numbered initialized projects.

Unique image stems across ``raw/``, ``crop/``, and ``crop_enhance/`` are
sorted by filename and divided into parts containing at most
``images_per_part`` stems. Files with matching stems are copied into the same
part, including crop-only empty/background samples. The source project is
never modified.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from init_project import initialize_project  # noqa: E402
from workflow import (  # noqa: E402
    DATA_FOLDERS,
    IMAGE_EXTENSIONS,
    create_staging_directory,
    default_workspace_root,
    index_by_stem,
    install_directories,
    parse_names,
    project_paths,
    require_project,
)


PART_NAME_SUFFIX = "_part"
IMAGE_DATA_FOLDERS = tuple(folder for folder in DATA_FOLDERS if folder != "labels")


def _folder_extensions(folder: str) -> set[str]:
    return {".txt"} if folder == "labels" else IMAGE_EXTENSIONS


def build_partitions(project: str, stems: list[str], images_per_part: int) -> dict[str, list[str]]:
    if images_per_part <= 0:
        raise ValueError("Images per part must be greater than zero")

    ordered = sorted(stems)
    return {
        f"{project}{PART_NAME_SUFFIX}{part_number}": ordered[start : start + images_per_part]
        for part_number, start in enumerate(range(0, len(ordered), images_per_part), start=1)
    }


def _require_new_destinations(workspace_root: Path, destinations: list[str]) -> None:
    existing: list[Path] = []
    for destination in destinations:
        paths = project_paths(workspace_root, destination)
        existing.extend(path for path in (paths.data, paths.runs) if path.exists())
    if existing:
        raise FileExistsError(
            f"Partition destination already exists: {existing[0]}. "
            "Move or rename existing part projects before executing again."
        )


def partition_project(
    workspace_root: Path,
    project: str,
    images_per_part: int,
    execute: bool = False,
) -> dict[str, list[str]]:
    source_paths = require_project(workspace_root, project)
    source_indexes = {
        folder: index_by_stem(getattr(source_paths, folder), _folder_extensions(folder))
        for folder in DATA_FOLDERS
    }
    image_stems = set().union(
        *(source_indexes[folder].keys() for folder in IMAGE_DATA_FOLDERS)
    )
    if not image_stems:
        raise FileNotFoundError(f"No images found in {source_paths.data}")

    orphan_labels = sorted(source_indexes["labels"].keys() - image_stems)
    if orphan_labels:
        raise ValueError(
            f"Found {len(orphan_labels)} label file(s) without images; "
            f"examples: {orphan_labels[:10]}"
        )

    partitions = build_partitions(project, list(image_stems), images_per_part)
    _require_new_destinations(source_paths.workspace, list(partitions))

    print(f"Source project: {project}")
    print(f"Unique image stems: {len(image_stems)}; maximum per part: {images_per_part}")
    for destination, stems in partitions.items():
        folder_counts = {
            folder: sum(stem in source_indexes[folder] for stem in stems)
            for folder in DATA_FOLDERS
        }
        details = ", ".join(f"{folder}={folder_counts[folder]}" for folder in DATA_FOLDERS)
        print(f"{destination}: {len(stems)} image stem(s) ({details})")
    print("Mode: execute" if execute else "Mode: dry run (pass --execute to create part projects)")
    if not execute:
        return partitions

    names = parse_names(source_paths.data_yaml)
    stage_workspace = create_staging_directory(source_paths.workspace, "partition-stage")
    replacements: dict[Path, Path] = {}
    try:
        for destination, stems in partitions.items():
            initialize_project(stage_workspace, destination, names)
            stage_paths = project_paths(stage_workspace, destination)
            for folder in DATA_FOLDERS:
                source_index = source_indexes[folder]
                target_folder = getattr(stage_paths, folder)
                for stem in stems:
                    source = source_index.get(stem)
                    if source is not None:
                        shutil.copy2(source, target_folder / source.name)

            destination_paths = project_paths(source_paths.workspace, destination)
            replacements[destination_paths.data] = stage_paths.data
            replacements[destination_paths.runs] = stage_paths.runs

        _require_new_destinations(source_paths.workspace, list(partitions))
        install_directories(replacements)
    finally:
        shutil.rmtree(stage_workspace, ignore_errors=True)

    print(
        f"Created {len(partitions)} part project(s); "
        "run preprocessing and split_dataset.py on each part as needed"
    )
    return partitions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Initialized source project to partition.")
    parser.add_argument(
        "images_per_part",
        type=int,
        help="Maximum number of unique image stems in each numbered part project.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    partition_project(
        workspace_root=args.workspace_root,
        project=args.project,
        images_per_part=args.images_per_part,
        execute=args.execute,
    )


if __name__ == "__main__":
    main()
