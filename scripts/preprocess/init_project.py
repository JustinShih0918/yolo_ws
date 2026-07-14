"""Scaffold the folder structure for a new preprocessing project.

Each project keeps its raw images and generated artifacts side by side:

    data/raw/<project>/         <- you place the raw images here manually
    data/processed/<project>/   <- preprocess.py / draw_filename_boxes.py write here

Usage
-----
    python scripts/preprocess/init_project.py <project_name>
"""

from __future__ import annotations

import argparse
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = WORKSPACE_ROOT / "data" / "raw"
OUTPUT_ROOT = WORKSPACE_ROOT / "data" / "processed"


def project_paths(project: str) -> tuple[Path, Path]:
    """Return the ``(data_dir, output_dir)`` for a project name."""
    return DATA_ROOT / project, OUTPUT_ROOT / project


def init_project(project: str) -> tuple[Path, Path]:
    """Create ``data/raw/<project>/`` and ``data/processed/<project>/`` if missing."""
    data_dir, output_dir = project_paths(project)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", help="Project name; creates data/raw/<project>/ and data/processed/<project>/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir, output_dir = init_project(args.project)
    print(f"Initialized project '{args.project}':")
    print(f"  raw data folder (place your images here): {data_dir}")
    print(f"  output folder:                            {output_dir}")


if __name__ == "__main__":
    main()
