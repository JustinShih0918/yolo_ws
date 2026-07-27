"""Initialize the data and run folders for one YOLO project."""

from __future__ import annotations

import argparse
from pathlib import Path

from workflow import RUN_FOLDERS, SPLITS, default_workspace_root, project_paths, write_data_yaml


DEFAULT_CLASS_NAMES = ["pin"]


def initialize_project(workspace_root: Path, project: str, names: list[str], force: bool = False) -> tuple[int, bool]:
    paths = project_paths(workspace_root, project)
    directories = [paths.raw, paths.crop, paths.crop_enhance, paths.labels, paths.dataset]
    directories.extend(paths.dataset / split / child for split in SPLITS for child in ("images", "labels"))
    directories.extend(paths.runs / folder for folder in RUN_FOLDERS)

    created = 0
    for directory in directories:
        if not directory.exists():
            created += 1
        directory.mkdir(parents=True, exist_ok=True)

    wrote_yaml = force or not paths.data_yaml.exists()
    if wrote_yaml:
        write_data_yaml(paths.data_yaml, paths.name, names)
    return created, wrote_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Project name; creates data/<project> and runs/<project>.")
    parser.add_argument("--names", nargs="+", default=DEFAULT_CLASS_NAMES, help="Class names in id order.")
    parser.add_argument("--force", action="store_true", help="Replace an existing dataset/data.yaml.")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    created, wrote_yaml = initialize_project(args.workspace_root, args.project, args.names, args.force)
    paths = project_paths(args.workspace_root, args.project)
    action = "Wrote" if wrote_yaml else "Kept existing"
    print(f"Initialized project {paths.name!r} at {paths.data}")
    print(f"Created {created} folder(s); {action} {paths.data_yaml}")
    print(f"Place raw frames in: {paths.raw}")


if __name__ == "__main__":
    main()
