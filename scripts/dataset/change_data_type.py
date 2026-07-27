"""Replace dataset split images with another project-local image type."""

from __future__ import annotations

import argparse
import json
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
    require_project,
)


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest is missing; run split_dataset.py first: {path}")
    # ``utf-8-sig`` accepts both normal UTF-8 and manifests produced by
    # Windows PowerShell, which may include a UTF-8 byte-order mark.
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest.get("files"), list):
        raise ValueError(f"Invalid dataset manifest: {path}")
    return manifest


def change_data_type(
    workspace_root: Path,
    project: str,
    image_type: str,
    allow_size_change: bool = False,
    execute: bool = False,
) -> int:
    paths = require_project(workspace_root, project)
    manifest = load_manifest(paths.manifest)
    source_dir = paths.image_folder(image_type)
    sources = index_by_stem(source_dir, IMAGE_EXTENSIONS)
    entries = manifest["files"]
    stems = [entry["stem"] for entry in entries]
    missing = sorted(set(stems) - sources.keys())
    if missing:
        raise ValueError(f"Image type {image_type!r} is missing {len(missing)} dataset stem(s): {missing[:10]}")

    label_image_type = str(manifest.get("label_image_type", "crop"))
    if image_type != label_image_type and not allow_size_change:
        basis = index_by_stem(paths.image_folder(label_image_type), IMAGE_EXTENSIONS)
        missing_basis = sorted(set(stems) - basis.keys())
        if missing_basis:
            raise ValueError(f"Label image type {label_image_type!r} is missing stems: {missing_basis[:10]}")
        mismatches = [stem for stem in stems if image_size(sources[stem]) != image_size(basis[stem])]
        if mismatches:
            raise ValueError(
                f"Image dimensions differ from label basis {label_image_type!r} for "
                f"{len(mismatches)} image(s): {mismatches[:10]}. Use --allow-size-change only when labels are valid."
            )

    print(f"Project: {project}; current type: {manifest.get('image_type')}; replacement: {image_type}")
    print(f"Images to replace: {len(entries)}")
    print("Mode: execute" if execute else "Mode: dry run (pass --execute to replace images)")
    if not execute:
        return len(entries)

    stage_root = create_staging_directory(paths.data, "data-type-stage")
    shutil.rmtree(stage_root)
    try:
        shutil.copytree(paths.dataset, stage_root)
        for split in SPLITS:
            images_dir = stage_root / split / "images"
            shutil.rmtree(images_dir)
            images_dir.mkdir()
        for entry in entries:
            source = sources[entry["stem"]]
            target = stage_root / entry["split"] / "images" / source.name
            shutil.copy2(source, target)
            entry["image"] = source.name
        manifest["image_type"] = image_type
        (stage_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        install_directories({paths.dataset: stage_root})
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    print(f"Dataset images replaced with {image_type!r}")
    return len(entries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("image_type")
    parser.add_argument("--allow-size-change", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    change_data_type(args.workspace_root, args.project, args.image_type, args.allow_size_change, args.execute)


if __name__ == "__main__":
    main()
