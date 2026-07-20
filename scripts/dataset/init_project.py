"""Create the standard folder layout for a YOLO dataset project."""

from __future__ import annotations

import argparse
from pathlib import Path

from yolo_project import resolve_data_root


SPLITS = ("train", "val", "test")
SUBDIRS = ("images", "labels")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the data/<project>/{train,val,test}/{images,labels} folder structure for a new dataset."
    )
    parser.add_argument("dataset", help="Project name. Creates data/<dataset>/...")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--names",
        nargs="+",
        default=["class_0"],
        help="Class names in id order, e.g. --names pin. Written to data.yaml.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing data.yaml (folders are always left as-is).",
    )
    return parser.parse_args()


def build_data_yaml(names: list[str]) -> str:
    lines = [
        "# Class metadata for this project.",
        "# Edit names as needed, add your images/labels, then run:",
        "#   python3 scripts/dataset/prepare_dataset.py --dataset <project>",
        "path: .",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(names)}",
        "names:",
    ]
    for index, name in enumerate(names):
        lines.append(f"  {index}: {name}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    workspace_root = args.workspace_root.resolve()
    project_root = resolve_data_root(workspace_root, args.data_root, args.dataset)

    created = 0
    for split in SPLITS:
        for subdir in SUBDIRS:
            directory = project_root / split / subdir
            if not directory.exists():
                created += 1
            directory.mkdir(parents=True, exist_ok=True)

    data_yaml_path = project_root / "data.yaml"
    if data_yaml_path.exists() and not args.force:
        print(f"Kept existing {data_yaml_path} (use --force to overwrite)")
    else:
        data_yaml_path.write_text(build_data_yaml(args.names), encoding="utf-8")
        print(f"Wrote class metadata to {data_yaml_path}")

    print(f"Project ready at {project_root}")
    print(f"Created {created} new folder(s); classes: {', '.join(args.names)}")
    print("Next steps:")
    print(f"  1. Put images/labels under data/{args.dataset}/train/{{images,labels}} (and val/test).")
    print(f"  2. python3 scripts/dataset/prepare_dataset.py --dataset {args.dataset}")
    print(
        f"  3. python3 scripts/training/train_yolo.py --dataset {args.dataset} "
        "--model models/pretrained/yolo26n.pt"
    )


if __name__ == "__main__":
    main()
